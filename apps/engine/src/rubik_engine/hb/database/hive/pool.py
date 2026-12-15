"""问答专用 Hive handle 池（``connectors.hive`` 的 ``borrow``）；物理连接仍交给现有 SQLAlchemy QueuePool。

每个借出的 handle 只有一个物理连接，同源 handle 总数受来源并发数限制。
跨题在同一传输上重新打开 HS2 session，恢复原配置和默认数据库；不重放查询。
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from typing import Any

from sqlalchemy import event

from ..config import DatabaseOpenError
from ..query_pool import QueryLease


@dataclass(eq=False)
class _Entry:
    signature: str
    handle: Any = None
    busy: bool = True
    retired: bool = False
    bad: bool = False
    used: bool = False
    timer: Any = None
    error_listener: Any = None


class HiveQueryPool:
    def __init__(self):
        self._entries: dict[str, list[_Entry]] = {}
        self._condition = threading.Condition(threading.RLock())

    def _remove(self, source_id, entry):
        items = self._entries.get(source_id, [])
        if entry not in items:
            return
        items.remove(entry)
        if not items:
            self._entries.pop(source_id, None)
        if entry.timer is not None:
            entry.timer.cancel()
        if entry.handle is not None:
            if entry.error_listener is not None:
                event.remove(entry.handle.engine, "handle_error", entry.error_listener)
            entry.handle.dispose()
        self._condition.notify_all()

    def borrow(self, source_id, connection, *, timeout_s, link=None, max_connections=4, idle_s=300.0, cancelled=None,
               deadline=None):
        deadline = min(time.monotonic() + timeout_s, deadline) if deadline is not None else time.monotonic() + timeout_s
        return self._borrow(source_id, connection, timeout_s=timeout_s, link=link,
                            max_connections=max_connections, idle_s=idle_s, cancelled=cancelled,
                            deadline=deadline)

    def _borrow(self, source_id, connection, *, timeout_s, link, max_connections, idle_s, cancelled,
                deadline, fresh=False):
        from ..handle import open_database

        limit = max(1, int(max_connections))
        # 只存不可逆摘要，不把凭据放入日志或公开键；配置、凭据、超时改变都不命中旧连接。
        signature = hashlib.sha256(json.dumps([dict(connection), timeout_s], sort_keys=True, default=str).encode()).hexdigest()
        with self._condition:
            while True:
                if cancelled is not None and cancelled.is_set():
                    raise DatabaseOpenError("提问已取消")
                if time.monotonic() >= deadline:
                    raise DatabaseOpenError("等待该数据源的空闲连接超时")
                items = self._entries.setdefault(source_id, [])
                for old in list(items):
                    if old.signature != signature:
                        old.retired = True
                    if not old.busy and (old.retired or old.bad or len(items) > limit):
                        self._remove(source_id, old)
                entry = next((item for item in items if not item.busy and not item.retired and not item.bad), None)
                if fresh and entry is not None:
                    # 失效恢复只尝试新连接；其他线程占去刚释放名额时可回收一个idle名额。
                    if len(items) >= limit:
                        self._remove(source_id, entry)
                    entry = None
                if entry is not None:
                    entry.busy = True
                    if entry.timer is not None:
                        entry.timer.cancel()
                        entry.timer = None
                    break
                if len(items) < limit:
                    entry = _Entry(signature)
                    self._entries.setdefault(source_id, []).append(entry)
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise DatabaseOpenError("等待该数据源的空闲连接超时")
                self._condition.wait(min(0.1, remaining))
        reused = entry.used
        try:
            if entry.handle is None:
                entry.handle = open_database("hive", connection, timeout_s=timeout_s, source_key=source_id, link=link, max_connections=1)
                def failed(context):
                    entry.bad = True
                entry.error_listener = failed
                event.listen(entry.handle.engine, "handle_error", failed)
            handle = entry.handle
            handle.runtime.connection_deadline = deadline
            try:
                raw = handle.engine.raw_connection()
            finally:
                handle.runtime.connection_deadline = None
            try:
                if entry.used:
                    raw.driver_connection.renew_session(handle.runtime, deadline=deadline)
                entry.used = True
            except BaseException:
                raw.invalidate()
                raise
            finally:
                raw.close()
            if cancelled is not None and cancelled.is_set():
                raise DatabaseOpenError("提问已取消")
            handle._link = link
            handle._connected = True
            handle._link_reported = True
            if link is not None:
                try:
                    link(True, stage=None, error=None, node=handle.node)
                except Exception:
                    pass
            return QueryLease(handle, lambda: self._return(source_id, entry, idle_s),
                              lambda: setattr(entry, "bad", True))
        except BaseException as exc:
            with self._condition:
                self._remove(source_id, entry)
            # 此处尚未交给调用方，更没有发用户SQL。旧idle连接失效可在本次借用重连一次；
            # fresh连接失败、取消或deadline耗尽都直接返回，不重试任何已发送的查询。
            if (reused and not fresh and isinstance(exc, Exception)
                    and (cancelled is None or not cancelled.is_set()) and time.monotonic() < deadline):
                return self._borrow(source_id, connection, timeout_s=timeout_s, link=link,
                                    max_connections=max_connections, idle_s=idle_s, cancelled=cancelled,
                                    deadline=deadline, fresh=True)
            raise

    def _return(self, source_id, entry, idle_s):
        with self._condition:
            entry.busy = False
            if entry.retired or entry.bad:
                self._remove(source_id, entry)
            else:
                def expire():
                    with self._condition:
                        if not entry.busy:
                            self._remove(source_id, entry)
                entry.timer = threading.Timer(idle_s, expire)
                entry.timer.daemon = True
                entry.timer.start()
            self._condition.notify_all()

    def close(self):
        with self._condition:
            for source_id, items in list(self._entries.items()):
                for entry in list(items):
                    if entry.busy:
                        entry.retired = True
                    else:
                        self._remove(source_id, entry)


QUERY_POOL = HiveQueryPool()
