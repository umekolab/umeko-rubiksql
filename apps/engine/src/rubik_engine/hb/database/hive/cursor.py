"""只读游标与会话：只用 PyHive 的公开异步执行 / 轮询 / 取消接口；会话打开由连接流程负责。"""

from __future__ import annotations

import threading
import time
from typing import Any

from pyhive import hive
from TCLIService import ttypes

from .transport import DeadlineTransport

__all__ = ["Connection", "Cursor"]

_FETCH_ROWS = 256
_METADATA_ROWS = 10_000
_METADATA_BYTES = 4 * 1024 * 1024
_RUNNING = {ttypes.TOperationState.INITIALIZED_STATE, ttypes.TOperationState.RUNNING_STATE, ttypes.TOperationState.PENDING_STATE}


class Cursor:
    def __init__(self, raw: Any, transport: DeadlineTransport, is_allowed: Any):
        self.raw = raw
        self.transport = transport
        self._is_allowed = is_allowed
        self.arraysize = _FETCH_ROWS
        self._cancel_requested = threading.Event()

    @property
    def arraysize(self) -> int:
        return self.raw.arraysize

    @arraysize.setter
    def arraysize(self, value: int) -> None:
        # PyHive asks HiveServer2 for this many rows per FetchResults, and the
        # server builds each batch in memory: callers reading wide rows lower it.
        self.raw.arraysize = value

    def cancel(self) -> None:
        """Request CancelOperation on the query thread; Thrift sockets are not thread safe."""
        self._cancel_requested.set()

    def _check_cancel(self) -> None:
        if self._cancel_requested.is_set():
            self._discard()
            raise hive.OperationalError("Hive 查询已因暂停请求取消")

    def _call(self, action: Any, *args: Any, **kwargs: Any) -> Any:
        self._check_cancel()
        try:
            self.transport.check()
            result = action(*args, **kwargs)
            self.transport.check()
            return result
        except Exception as error:
            self._discard()
            if isinstance(error, hive.Error):
                raise
            raise hive.OperationalError(f"Hive 传输或结果操作失败：{type(error).__name__}: {error}") from error

    def _discard(self) -> None:
        try:
            self.transport.begin(cleanup=True)
            self.raw.cancel()
        except Exception:  # noqa: BLE001
            pass
        finally:
            try:
                self.transport.close()
            except Exception:  # noqa: BLE001
                pass

    def execute(self, operation: str, parameters: Any = None) -> Cursor:
        if parameters is not None:
            operation = operation % hive.HiveParamEscaper().escape_args(parameters)
        if not self._is_allowed(operation):
            raise hive.ProgrammingError("Hive 适配器只执行 SELECT 与受限的元数据语句")
        self.transport.begin()
        self._call(self.raw.execute, operation, async_=True)
        interval = 0.05
        while True:
            response = self._call(self.raw.poll, get_progress_update=False)
            state = response.operationState
            if state == ttypes.TOperationState.FINISHED_STATE:
                return self
            if state not in _RUNNING:
                message = (response.errorMessage or "").strip()
                self._discard()
                if state == ttypes.TOperationState.TIMEDOUT_STATE:
                    # hive.query.timeout.seconds: the build treats it like any other timeout.
                    raise hive.OperationalError(message or "Hive 查询超过服务端查询超时") from TimeoutError(message)
                raise hive.OperationalError(message or f"Hive 查询未成功完成（operationState={state}）")
            time.sleep(min(interval, max(0.0, self.transport.deadline - time.monotonic())))
            interval = min(1.0, interval * 1.5)

    @property
    def description(self) -> Any:
        return self._call(lambda: self.raw.description)

    @property
    def rowcount(self) -> int:
        return self.raw.rowcount

    def fetchone(self) -> Any:
        return self._call(self.raw.fetchone)

    def fetchmany(self, size: int | None = None) -> list[Any]:
        # One guarded call per batch: per-row checks cost seconds on million-row reads.
        return self._call(self.raw.fetchmany, self.arraysize if size is None else size)

    def fetchall(self) -> list[Any]:
        rows: list[Any] = []
        size = 0
        while (row := self.fetchone()) is not None:
            rows.append(row)
            size += sum(len(str(value).encode("utf-8")) for value in row if value is not None)
            if len(rows) > _METADATA_ROWS or size > _METADATA_BYTES:
                self.close()
                raise hive.DataError("元数据结果超过行数 / 字节上限")
        return rows

    def close(self) -> None:
        if not self.transport.failed:
            self.transport.begin(cleanup=True)
            self._call(self.raw.close)


class Connection(hive.Connection):
    """会话已由连接流程打开；这里只持有 transport / client / sessionHandle。"""

    def __init__(self, *, transport: DeadlineTransport, client: Any, session_handle: Any, is_allowed: Any):
        # 不调 super().__init__：它会自己 open 传输并 OpenSession
        self.bounded_transport = transport
        self._transport = transport
        self._client = client
        self._sessionHandle = session_handle
        self._is_allowed = is_allowed

    def cursor(self, *args: Any, **kwargs: Any) -> Cursor:
        return Cursor(super().cursor(*args, **kwargs), self.bounded_transport, self._is_allowed)

    def renew_session(self, runtime, *, deadline: float | None = None) -> None:
        """复用已建传输，重新建 HS2 session，保证上一题 SET/USE 等会话状态不残留。"""
        from . import _check_status, _q

        transport = self.bounded_transport
        original_timeout = transport.timeout
        def limit_timeout():
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Hive借用续会话超时")
                transport.timeout = min(original_timeout, remaining)
        try:
            limit_timeout()
            transport.begin()
            _check_status(self._client.CloseSession(ttypes.TCloseSessionReq(sessionHandle=self._sessionHandle)))
            request = ttypes.TOpenSessionReq(client_protocol=ttypes.TProtocolVersion.HIVE_CLI_SERVICE_PROTOCOL_V6,
                configuration=runtime.session_conf(), username=runtime._session_user(runtime.kerberos_config()))
            limit_timeout()
            response = runtime._open_session(self._client, request)
            _check_status(response)
            self._sessionHandle = response.sessionHandle
            cursor = self.cursor()
            try:
                limit_timeout()
                cursor.execute("USE " + _q(runtime.database))
            finally:
                limit_timeout()
                cursor.close()
        except BaseException:
            transport.close()
            raise
        finally:
            transport.timeout = original_timeout

    def close(self) -> None:
        if self.bounded_transport.failed:
            return
        self.bounded_transport.begin(cleanup=True)
        try:
            super().close()
        except Exception:  # noqa: BLE001
            pass
        finally:
            self.bounded_transport.close()
