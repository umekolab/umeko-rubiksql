"""只读与超时落在 SQLAlchemy 引擎事件上的机制。用哪一套由连接器的 ``install_guard`` 决定：SQLite ``do_connect``
改写 ``file:…?mode=ro``、``connect`` 装 CPU 时间进度钩子；有 ``call_timeout`` 的驱动在 ``checkout`` 设它；Hive 的截止时间
传输在 ``checkout`` 重置。其余驱动的超时走连接参数（PG / MySQL 语句超时、Trino ``query_max_run_time``、ClickHouse
``max_execution_time``）。

不给 HB 对象挂私有属性：超时预算放在本模块按引擎记的弱引用表里。
"""

from __future__ import annotations

import math
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import event
from sqlalchemy.engine import Engine

#: SQLite 进度钩子的调用间隔（VM opcode 数）：足够大不影响正常扫描，足够小让越界查询在毫秒级被中止。
_SQLITE_PROGRESS_OPS = 100_000


@dataclass(slots=True)
class EngineGuard:
    """挂在一个共享引擎上的超时守卫。

    HB 按 spec 共享引擎（同一文件 / 同一路由的多个 handle 共用一个 Engine），而事件监听只能注册一次，所以监听器按引擎
    记；每次执行的预算由 handle 在执行线程上写进 ``local``，进度钩子 / checkout 钩子在同一线程读，不同 handle 互不影响。
    """

    default_budget_s: float
    local: threading.local = field(default_factory=threading.local)

    def begin(self, budget_s: float) -> None:
        self.local.fired = False
        self.local.budget_s = budget_s

    def end(self) -> None:
        self.local.budget_s = None

    def budget_s(self) -> float:
        value = getattr(self.local, "budget_s", None)
        return self.default_budget_s if value is None else float(value)

    def fired(self) -> bool:
        return bool(getattr(self.local, "fired", False))


_GUARDS: weakref.WeakKeyDictionary[Engine, EngineGuard] = weakref.WeakKeyDictionary()
_GUARD_LOCK = threading.Lock()



def _sqlite_readonly_connect(_dialect: Any, _record: Any, args: Any, kwargs: dict[str, Any]) -> None:
    """在 DBAPI 边界把文件名改写为只读 URI。HB 先归一化 URI 再建引擎，只在 URL 里写 mode=ro 不生效。"""
    filename = str(args[0])
    if filename.startswith("file:"):
        from heavenbase.utils.files import file_uri_to_path

        filename = str(file_uri_to_path(filename.partition("?")[0]))
    args[0] = Path(filename).resolve(strict=True).as_uri() + "?mode=ro"
    kwargs["uri"] = True


def _make_sqlite_progress_installer(guard: EngineGuard) -> Callable[[Any, Any], None]:
    def install(dbapi_connection: Any, record: Any) -> None:
        # 按线程 CPU 时间计预算：锁等待、GIL 饥饿、换出都不计入；只有真正跑飞的查询才会被中止。
        state = {"start": time.thread_time()}

        def progress() -> int:
            budget = guard.budget_s()
            if budget > 0 and time.thread_time() - state["start"] > budget:
                guard.local.fired = True
                return 1
            return 0

        dbapi_connection.set_progress_handler(progress, _SQLITE_PROGRESS_OPS)
        record.info["rubik_cpu_state"] = state

    return install


def _sqlite_checkout(_dbapi_connection: Any, record: Any, _proxy: Any) -> None:
    state = record.info.get("rubik_cpu_state")
    if state is not None:
        state["start"] = time.thread_time()


def _make_oracle_checkout(guard: EngineGuard) -> Callable[[Any, Any, Any], None]:
    def apply(dbapi_connection: Any, _record: Any, _proxy: Any) -> None:
        dbapi_connection.call_timeout = max(1, math.ceil(guard.budget_s() * 1000))

    return apply


def _make_hive_checkout(guard: EngineGuard) -> Callable[[Any, Any, Any], None]:
    def apply(dbapi_connection: Any, _record: Any, _proxy: Any) -> None:
        transport = getattr(dbapi_connection, "bounded_transport", None)
        if transport is not None:
            transport.timeout = guard.budget_s()
            transport.begin()

    return apply


def install_guard(engine: Engine, timeout_s: float, attach: Callable[[Engine, EngineGuard], None]) -> EngineGuard:
    """按引擎注册一次事件监听；重复打开同一来源只复用已有守卫。挂哪些监听由连接器给（``attach``）。"""
    with _GUARD_LOCK:
        guard = _GUARDS.get(engine)
        if guard is not None:
            return guard
        guard = EngineGuard(default_budget_s=timeout_s)
        _GUARDS[engine] = guard
        attach(engine, guard)
        return guard


def attach_sqlite(engine: Engine, guard: EngineGuard) -> None:
    """SQLite：只读 URI + 按线程 CPU 时间的进度钩子。"""
    if not event.contains(engine, "do_connect", _sqlite_readonly_connect):
        event.listen(engine, "do_connect", _sqlite_readonly_connect)
    event.listen(engine, "connect", _make_sqlite_progress_installer(guard))
    if not event.contains(engine, "checkout", _sqlite_checkout):
        event.listen(engine, "checkout", _sqlite_checkout)
    # 淘汰挂钩之前可能已建立的空闲连接；autocreate=False 的新引擎此时还没连过，通常是空操作。
    engine.dispose()


def attach_call_timeout(engine: Engine, guard: EngineGuard) -> None:
    """DB-API 连接有 ``call_timeout``（python-oracledb）：每次借出按预算设。"""
    event.listen(engine, "checkout", _make_oracle_checkout(guard))


def attach_bounded_transport(engine: Engine, guard: EngineGuard) -> None:
    """DB-API 连接带 ``bounded_transport``（Hive 的截止时间传输）：每次借出按预算重置截止时间。"""
    event.listen(engine, "checkout", _make_hive_checkout(guard))
