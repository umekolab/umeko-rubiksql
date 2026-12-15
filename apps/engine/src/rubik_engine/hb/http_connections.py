"""httpx客户端生命周期；仅连接尚未建立的失败可重试一次，不重发读写失败的请求。"""
from __future__ import annotations

import asyncio
import os
import threading
import weakref
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import httpx

_ASYNC_POOLS: weakref.WeakSet = weakref.WeakSet()
_SYNC_POOLS: weakref.WeakSet = weakref.WeakSet()


def _options_key(options):
    # httpx在创建client时读取环境；路由改变后不能继续使用旧代理连接。
    names = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR")
    return tuple(sorted(options.items())), tuple(os.environ.get(name) for name in names)


class _ResponseFailure(Exception):
    """Pass HTTP status to admission feedback without changing the public error."""

    def __init__(self, response):
        self.response = response
        self.status_code = response.status_code


class ResponseHeaderTimeout(TimeoutError):
    """The dashboard HTTP attempt did not receive response headers."""


def _observe_response(lease, response):
    from ..llm.adaptive import measured_footprint_bytes
    body = None
    content = None
    if response.is_stream_consumed:
        try:
            body = response.json()
        except (ValueError, UnicodeError, httpx.ResponseNotRead):
            pass
    size = response.num_bytes_downloaded
    if response.is_stream_consumed:
        try:
            content = response.content
            size = max(size, len(content))
        except httpx.ResponseNotRead:
            pass
    lease.observe_response(size, headers=response.headers, body=body,
                           footprint_bytes=lease.request_bytes + measured_footprint_bytes(content, body))


@asynccontextmanager
async def stream_async(client, request, *, observation=None, limiter=None, request_body=None):
    from ..llm.adaptive import request_timeout_scope
    from ..llm.waits import current_progress, remaining_s, request_deadline
    if current_progress() is not None:
        # ChatClient/ChatTransport own the content watchdog. Do not reinstall
        # the legacy physical wall total around a productive stream.
        async with _stream_async(client, request, observation=observation, limiter=limiter,
                                 request_body=request_body) as response:
            yield response
        return
    with request_deadline(request.extensions.get("rubik_total_s")):
        async with request_timeout_scope(remaining_s()):
            async with _stream_async(client, request, observation=observation, limiter=limiter,
                                     request_body=request_body) as response:
                yield response


@asynccontextmanager
async def _stream_async(client, request, *, observation=None, limiter=None, request_body=None):
    """One lease per physical attempt, retained until the response stream closes."""
    from ..llm.adaptive import request_timeout_scope
    from ..llm.waits import chat_first_header_s

    chat = request.extensions.get("rubik_chat", False)
    header_timeout = chat_first_header_s() if chat else None
    for attempt in range(2):
        connected = False
        try:
            from ..llm.adaptive import measured_footprint_bytes
            context = (limiter.request(footprint_bytes=measured_footprint_bytes(request.content, request_body))
                       if limiter is not None else _unlimited_async())
            if observation is not None:
                observation.waiting(request)
            async with context as lease:
                try:
                    if chat:
                        request.headers["X-Request-ID"] = uuid4().hex
                    if observation is not None:
                        observation.admitted()
                        observation.sent(request)
                    try:
                        async with request_timeout_scope(header_timeout) if header_timeout is not None else nullcontext():
                            response = await client.send(request, stream=True)
                    except TimeoutError as exc:
                        if header_timeout is None:
                            raise
                        raise ResponseHeaderTimeout(f"等待模型响应头超过 {header_timeout:g} 秒") from exc
                    connected = True
                    if lease is not None:
                        response.extensions["rubik_adaptive_lease"] = lease
                except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                    if header_timeout is None and attempt == 0 and observation is not None:
                        observation.connection_retry(exc)
                    raise
                try:
                    yield response
                finally:
                    try:
                        await response.aclose()
                    finally:
                        if lease is not None:
                            _observe_response(lease, response)
                            response.extensions.pop("rubik_adaptive_lease", None)
                if not 200 <= response.status_code < 300:
                    raise _ResponseFailure(response)
            return
        except _ResponseFailure:
            return
        except (httpx.ConnectError, httpx.ConnectTimeout):
            if connected or attempt or header_timeout is not None:
                raise


@asynccontextmanager
async def _unlimited_async():
    yield None


async def send_async(client, request, *, stream=False, observation=None, limiter=None, request_body=None):
    if limiter is not None:
        if stream:
            raise ValueError("limited streaming requests must use stream_async")
        async with stream_async(client, request, observation=observation, limiter=limiter, request_body=request_body) as response:
            await response.aread()
            return response
    from ..llm.adaptive import request_timeout_scope
    from ..llm.waits import remaining_s, request_deadline
    with request_deadline(request.extensions.get("rubik_total_s")):
        async with request_timeout_scope(remaining_s()):
            return await _send_unlimited_async(client, request, stream=stream, observation=observation)


async def _send_unlimited_async(client, request, *, stream=False, observation=None):
    for attempt in range(2):
        try:
            if observation is not None:
                observation.sent(request)
            return await client.send(request, stream=stream)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            if attempt:
                raise
            if observation is not None:
                observation.connection_retry(exc)


def send_sync(client, request, *, limiter=None, request_body=None, observation=None):
    from ..llm.waits import request_deadline
    with request_deadline(request.extensions.get("rubik_total_s")):
        return _send_sync(client, request, limiter=limiter, request_body=request_body, observation=observation)


def _remaining_timeout(request):
    from ..llm.waits import check_deadline, remaining_s
    check_deadline()
    timeout = request.extensions.setdefault("timeout", {})
    for phase in ("connect", "read", "write", "pool"):
        value = timeout.get(phase)
        timeout[phase] = remaining_s(value)


def _bounded_sync_send(client, request):
    """Keep the native pool, bounding each phase and every body read by remaining time.

    Socket reads/writes/TLS/connect use the shared remaining deadline. Native
    DNS resolution is still owned by the OS and cannot be cancelled here.
    """
    from ..llm.waits import check_deadline
    _remaining_timeout(request)
    if not isinstance(client, httpx.Client):
        response = client.send(request)
        check_deadline()
        return response
    _bound_sync_client(client)
    response = client.send(request, stream=True)
    try:
        chunks = response.iter_bytes()
        content = []
        while True:
            _remaining_timeout(request)
            try:
                content.append(next(chunks))
            except StopIteration:
                break
        check_deadline()
        response._content = b"".join(content)
        return response
    finally:
        response.close()


def _phase_timeout(timeout):
    from ..llm.waits import check_deadline, remaining_s
    check_deadline()
    return remaining_s(timeout)


class _DeadlineStream:
    """Apply the shared deadline to every native read, including HTTP headers."""
    def __init__(self, stream):
        self.stream = stream

    def read(self, max_bytes, timeout=None):
        return self.stream.read(max_bytes, timeout=_phase_timeout(timeout))

    def write(self, buffer, timeout=None):
        return self.stream.write(buffer, timeout=_phase_timeout(timeout))

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        return _DeadlineStream(self.stream.start_tls(ssl_context, server_hostname=server_hostname,
                                                     timeout=_phase_timeout(timeout)))

    def close(self):
        return self.stream.close()

    def get_extra_info(self, info):
        return self.stream.get_extra_info(info)


class _DeadlineBackend:
    def __init__(self, backend):
        self.backend = backend

    def connect_tcp(self, *args, timeout=None, **kwargs):
        return _DeadlineStream(self.backend.connect_tcp(*args, timeout=_phase_timeout(timeout), **kwargs))

    def connect_unix_socket(self, *args, timeout=None, **kwargs):
        return _DeadlineStream(self.backend.connect_unix_socket(*args, timeout=_phase_timeout(timeout), **kwargs))

    def __getattr__(self, name):
        return getattr(self.backend, name)


def _bound_sync_client(client):
    # HTTPX does not expose a network_backend option. Decorate its existing
    # httpcore pools once, including environment/proxy mounts; retain pool reuse.
    transports = [client._transport, *client._mounts.values()]
    for transport in transports:
        pool = getattr(transport, "_pool", None)
        backend = getattr(pool, "_network_backend", None)
        if backend is not None and not isinstance(backend, _DeadlineBackend):
            pool._network_backend = _DeadlineBackend(backend)


def _send_sync(client, request, *, limiter=None, request_body=None, observation=None):
    for attempt in range(2):
        try:
            if observation is not None:
                observation.waiting(request)
            if limiter is None:
                if observation is not None:
                    observation.admitted()
                    observation.sent(request)
                return _bounded_sync_send(client, request)
            from ..llm.adaptive import measured_footprint_bytes
            with limiter.request_sync(footprint_bytes=measured_footprint_bytes(request.content, request_body)) as lease:
                if observation is not None:
                    observation.admitted()
                    observation.sent(request)
                response = _bounded_sync_send(client, request)
                _observe_response(lease, response)
                if not 200 <= response.status_code < 300:
                    raise _ResponseFailure(response)
                return response
        except _ResponseFailure as exc:
            return exc.response
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            if attempt:
                raise
            if observation is not None:
                observation.connection_retry(exc)


@dataclass
class _AsyncEntry:
    client: Any
    key: Any = None
    users: int = 0
    timer: Any = None
    watcher: Any = None
    closed: bool = False


class AsyncClients:
    """每个事件循环独占客户端；空闲主动关闭，asyncio.run退出时也在原loop关闭。"""
    def __init__(self, spec):
        self.enabled = getattr(spec, "http_keepalive", True)
        self.idle_s = getattr(spec, "http_keepalive_idle_s", 60.0)
        self._loops: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._all = []
        _ASYNC_POOLS.add(self)

    async def _retire(self, loop, entry, *, idle=False):
        if entry.closed or idle and entry.users:
            return
        entry.closed = True
        if self._loops.get(loop) is entry:
            self._loops.pop(loop, None)
        self._all = [(owner, item) for owner, item in self._all if item is not entry]
        if entry.timer is not None:
            entry.timer.cancel()
        try:
            await entry.client.aclose()
        finally:
            if entry.watcher is not None and entry.watcher is not asyncio.current_task():
                entry.watcher.cancel()

    async def _watch_loop(self, loop, entry):
        try:
            await asyncio.Future()
        finally:
            await self._retire(loop, entry)

    @asynccontextmanager
    async def borrow(self, options):
        if not self.enabled:
            async with httpx.AsyncClient(**options) as client:
                yield client
            return
        loop = asyncio.get_running_loop()
        key = _options_key(options)
        entry = self._loops.get(loop)
        if entry is not None and entry.key != key:
            if not entry.users:
                await self._retire(loop, entry)
            entry = None
        if entry is None or entry.closed:
            entry = _AsyncEntry(httpx.AsyncClient(**options, limits=httpx.Limits(
                max_connections=None, max_keepalive_connections=None, keepalive_expiry=self.idle_s)), key=key)
            self._loops[loop] = entry
            self._all.append((loop, entry))
            entry.watcher = loop.create_task(self._watch_loop(loop, entry))
        if entry.timer is not None:
            entry.timer.cancel()
            entry.timer = None
        entry.users += 1
        try:
            yield entry.client
        finally:
            entry.users -= 1
            if not entry.users and not entry.closed:
                entry.timer = loop.call_later(self.idle_s, lambda: loop.create_task(self._retire(loop, entry, idle=True)))

    async def aclose(self):
        loop = asyncio.get_running_loop()
        for owner, entry in list(self._all):
            if owner is loop:
                await self._retire(loop, entry)


class SyncClients:
    def __init__(self, spec):
        self.enabled = getattr(spec, "http_keepalive", True)
        self.idle_s = getattr(spec, "http_keepalive_idle_s", 60.0)
        self._client = None
        self._key = None
        self._counts = {}
        self._retired = set()
        self._users = 0
        self._timer = None
        self._lock = threading.RLock()
        _SYNC_POOLS.add(self)

    def _idle_close(self):
        with self._lock:
            if not self._users:
                self.close()

    @contextmanager
    def borrow(self, options):
        if not self.enabled:
            with httpx.Client(**options) as client:
                yield client
            return
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            key = _options_key(options)
            if self._client is not None and self._key != key:
                if self._counts.get(self._client, 0):
                    self._retired.add(self._client)
                else:
                    self._client.close()
                self._client = None
            if self._client is None:
                self._client = httpx.Client(**options, limits=httpx.Limits(
                    max_connections=None, max_keepalive_connections=None, keepalive_expiry=self.idle_s))
                self._key = key
            self._users += 1
            client = self._client
            self._counts[client] = self._counts.get(client, 0) + 1
        try:
            yield client
        finally:
            with self._lock:
                self._users -= 1
                self._counts[client] -= 1
                if not self._counts[client]:
                    self._counts.pop(client)
                    if client in self._retired:
                        client.close()
                        self._retired.remove(client)
                if not self._users:
                    self._timer = threading.Timer(self.idle_s, self._idle_close)
                    self._timer.daemon = True
                    self._timer.start()

    def close_when_idle(self):
        """Retire an embedding probe client without interrupting current borrowers."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            client, self._client = self._client, None
            if client is not None:
                if self._counts.get(client, 0):
                    self._retired.add(client)
                else:
                    client.close()

    def close(self):
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            if self._client is not None:
                self._client.close()
                self._client = None
            for client in self._retired:
                client.close()
            self._retired.clear()


async def close_http_connections():
    for pool in list(_ASYNC_POOLS):
        await pool.aclose()
    for pool in list(_SYNC_POOLS):
        pool.close()
