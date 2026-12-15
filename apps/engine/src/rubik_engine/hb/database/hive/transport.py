"""Hive 的 Thrift 传输：截止时间包装 + Thrift over HTTP。TCP / TLS 在 ``net.tls``，HTTP 认证头在 ``net.http_auth``。

所有传输都包在 :class:`DeadlineTransport` 里：每次 read / write 前检查剩余时间并把 socket 超时压到剩余值；
一次操作失败后连接标记为不可复用。
"""

from __future__ import annotations

import http.client
import math
import socket
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from thrift.transport import TSocket, TTransport

from ..net.tls import TlsOptions, open_socket, wrap_tls

if TYPE_CHECKING:
    from ..net.http_auth import HttpAuth

__all__ = ["DeadlineTransport", "HttpAuthError", "HttpError", "HttpTransport", "thrift_socket"]

_USER_AGENT = "RubikSQL-Hive/1"


#: Budget for CancelOperation / CloseOperation after a failure or timeout.
_CLEANUP_S = 10.0


class HttpError(RuntimeError):
    def __init__(self, status: int, reason: str):
        super().__init__(f"HTTP {status} {reason}".strip())
        self.status = status


class HttpAuthError(HttpError):
    """401 / 403：服务端拒绝了 Authorization 头。"""


class DeadlineTransport(TTransport.TTransportBase):
    """给每次协议调用一个截止时间；超时后的连接不再复用。"""

    def __init__(self, transport: Any, set_timeout: Callable[[float], None], timeout: float):
        self.transport = transport
        self.set_timeout = set_timeout
        self.timeout = timeout
        self.deadline = time.monotonic() + timeout
        self.failed = False
        self.execution_deadline: float | None = None

    def begin(self, *, cleanup: bool = False) -> None:
        if self.failed and not cleanup:
            raise TTransport.TTransportException(message="Hive 连接在一次失败的操作后已关闭")
        # A cancel is what frees the cluster: a busy HiveServer2 may need several
        # seconds to acknowledge it, and an unacknowledged query keeps running.
        self.deadline = time.monotonic() + (min(self.timeout, _CLEANUP_S) if cleanup else self.timeout)
        if not cleanup and self.execution_deadline is not None:
            self.deadline = min(self.deadline, self.execution_deadline)

    def check(self) -> None:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Hive 操作超过查询超时")
        self.set_timeout(max(1, math.ceil(remaining * 1000)))

    def isOpen(self) -> bool:
        return not self.failed and self.transport.isOpen()

    def open(self) -> None:
        self.check()
        if not self.transport.isOpen():
            self.transport.open()

    def close(self) -> None:
        if self.failed:
            return
        self.failed = True
        try:
            self.transport.close()
        except Exception:  # noqa: BLE001
            pass

    def read(self, size: int) -> bytes:
        self.check()
        value = self.transport.read(size)
        self.check()
        return value

    def write(self, value: bytes) -> None:
        self.check()
        self.transport.write(value)

    def flush(self) -> None:
        self.check()
        self.transport.flush()


# --------------------------------------------------------------------------- binary


def thrift_socket(host: str, port: int, sock: socket.socket) -> TSocket.TSocket:
    """把已建好的 socket 交给 thrift 的 TSocket（它只认 ``handle``）。"""
    trans = TSocket.TSocket(host, port)
    trans.handle = sock
    return trans


# --------------------------------------------------------------------------- http


class HttpTransport(TTransport.TTransportBase):
    """Thrift over HTTP：每次 flush 一个 POST；管 Cookie 与 401 重放。认证头每个请求向 ``HttpAuth`` 取一次（Negotiate 每次新 token）。"""

    def __init__(
        self,
        host: str,
        port: int,
        path: str,
        *,
        tls: TlsOptions,
        timeout_s: float,
        auth: HttpAuth | None = None,
    ):
        self.host = host
        self.port = port
        self.path = "/" + path.strip("/") + "/"
        self.tls_options = tls
        self.tls = tls.enabled
        self.timeout_s = max(1.0, timeout_s)
        self._auth = auth
        self._conn: http.client.HTTPConnection | None = None
        self._wbuf = bytearray()
        self._rbuf = b""
        self._rpos = 0
        self._cookie: str | None = None
        self.last_status: int | None = None

    # ---- 建连（由连接流程分步调用）----

    def connect_tcp(self) -> socket.socket:
        sock = open_socket(self.host, self.port, self.timeout_s)
        self._conn = (http.client.HTTPSConnection if self.tls else http.client.HTTPConnection)(self.host, self.port, timeout=self.timeout_s)
        self._conn.sock = sock
        return sock

    def connect_tls(self) -> None:
        assert self._conn is not None and self._conn.sock is not None
        self._conn.sock = wrap_tls(self._conn.sock, self.host, self.tls_options)

    # ---- TTransport ----

    def isOpen(self) -> bool:
        return self._conn is not None

    def open(self) -> None:
        if self._conn is None:
            self.connect_tcp()
            if self.tls:
                self.connect_tls()

    def close(self) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def set_timeout(self, ms: float) -> None:
        seconds = max(0.001, ms / 1000.0)
        if self._conn is not None:
            self._conn.timeout = seconds
            if self._conn.sock is not None:
                self._conn.sock.settimeout(seconds)

    def read(self, size: int) -> bytes:
        # Advance a position instead of re-slicing the rest of the response (see SaslTransport.read).
        chunk = self._rbuf[self._rpos:self._rpos + size]
        self._rpos += len(chunk)
        return chunk

    def write(self, data: bytes) -> None:
        self._wbuf += data

    def flush(self) -> None:
        body = bytes(self._wbuf)
        self._wbuf = bytearray()
        self._rbuf, self._rpos = self._post(body, retry_auth=True), 0

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/x-thrift", "User-Agent": _USER_AGENT, "Accept": "application/x-thrift"}
        if self._cookie:
            headers["Cookie"] = self._cookie
        elif self._auth is not None:
            headers.update(self._auth.header())
        return headers

    def _post(self, body: bytes, *, retry_auth: bool) -> bytes:
        if self._conn is None:
            self.open()
        assert self._conn is not None
        headers = self._headers()
        try:
            self._conn.request("POST", self.path, body=body, headers=headers)
            response = self._conn.getresponse()
            data = response.read()
        except (http.client.HTTPException, OSError):
            self.close()
            raise
        self.last_status = response.status
        for header, value in response.getheaders():
            if header.lower() == "set-cookie" and value:
                self._cookie = value.split(";", 1)[0].strip() or None
        if response.status == 401:
            if self._cookie and retry_auth:
                # Cookie 失效：丢掉重新认证一次
                self._cookie = None
                return self._post(body, retry_auth=False)
            raise HttpAuthError(401, response.reason or "Unauthorized")
        if response.status == 403:
            raise HttpAuthError(403, response.reason or "Forbidden")
        if response.status != 200:
            raise HttpError(response.status, response.reason or "")
        return data
