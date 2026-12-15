"""对话模型与检索模型的调用：都直接发 HTTP、按实测选出的调用格式发送，见 `chat_wire` 与 `embedding_wire`。只做一轮模型调用，不执行工具。

TLS 与代理是进程级策略，由 `hb/tls.py::configure_tls` 在服务启动时设置一次；这里不读配置。
"""

from __future__ import annotations

import asyncio
import threading
import weakref
from collections.abc import AsyncIterator, Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import aclosing
from contextvars import copy_context
from dataclasses import dataclass, field
from typing import Any

from .chat_wire import STANDARD_WIRE, ChatDiscovery, ChatRequestError, ChatTransport, ChatWire, build_body
from .chat_wire import discover as discover_chat
from .embedding_wire import Discovery, EmbeddingRequestError, EmbeddingTransport, EmbeddingWire, discover
from .model_diagnostics import CURRENT
from .request_budget import RequestTokenCounter, check_request_budget
from .usage import Usage, normalize_usage
from .compatibility import RequestBody


@dataclass(frozen=True)
class LLMSpec:
    model: str
    base_url: str
    api_key: str
    extra_body: dict[str, Any] | None = None
    timeout_s: float = 180.0
    #: "openai" 为真实端点；"mock" 只用于测试，配合 `mock` 字典（mock_chat 交给 HB 的 mock；mock_embed 可调用）
    gateway: str = "openai"
    #: 只作用于模型请求的代理（RUBIK_HTTP_PROXY）：挂在每次请求自己的 httpx 客户端上，NO_PROXY 命中的主机直连
    http_proxy: str | None = None
    mock: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)
    http_keepalive: bool = True
    http_keepalive_idle_s: float = 60.0
    context_window_tokens: int | None = None
    # Auxiliary inline input policy; the request-budget model override remains separate.
    input_context_window_tokens: int | None = None
    # Saved administrator values stay separate from request-only engine defaults.
    # None supports callers constructing a spec directly: non-engine extras are admin values.
    admin_extra_body: dict[str, Any] | None = None
    engine_parameters: dict[str, str] = field(default_factory=dict)


@dataclass
class ChatChunk:
    text: str = ""
    think: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    #: 归一后的用量（见 usage.py）；端点这一片没给或给的全是 0 → None
    usage: Usage | None = None
    finish_reason: str | None = None


class ChatClient:
    """一个对话模型的客户端：按选定的调用格式（``ChatWire``）直接发 HTTP，见 ``chat_wire``。

    ``wire`` 为 None 时，第一次调用先探测一次（mock 网关直接用标准格式，不消耗测试剧本），选中后经 ``on_wire`` 落库；
    探测全部失败不缓存，下次调用再探。所有调用都经 ``stream``：非流式格式只产出一个分片。
    """

    def __init__(self, spec: LLMSpec, *, wire: ChatWire | None = None, on_wire: Callable[[ChatWire], None] | None = None) -> None:
        self.spec = spec
        self.wire = wire if wire is not None else (STANDARD_WIRE if spec.gateway == "mock" else None)
        self._on_wire = on_wire
        self._transport = ChatTransport(spec)
        self._budget_counter = RequestTokenCounter()
        self._prepare_lock = threading.Lock()
        self._wire_locks = weakref.WeakKeyDictionary()
        self._wire_lock_guard = threading.Lock()

    def _prepare_request(self, wire, messages, tools, system, tool_choice, diagnostic):
        # History rendering/copies and reference tokenization are CPU work. The
        # existing executor owns it; no provider call or event-loop policy moves.
        with self._prepare_lock:
            body = RequestBody(build_body(self.spec.model, wire, messages, tools=tools, system=system, extra_body=self.spec.extra_body))
            if tool_choice is not None and wire.tools == "native":
                body.setdefault("tool_choice", tool_choice)
            original_fields = set(body)
            check_request_budget(self.spec, body, counter=self._budget_counter)
            for key in ("max_tokens", "max_completion_tokens"):
                if key in body and key not in original_fields:
                    body.engine_parameters[key] = "output_budget"
            if diagnostic is not None:
                diagnostic.request(wire, body, self.spec.extra_body)
            return body
    def _wire_lock(self):
        loop = asyncio.get_running_loop()
        with self._wire_lock_guard:
            lock = self._wire_locks.get(loop)
            if lock is None:
                lock = self._wire_locks[loop] = asyncio.Lock()
            return lock

    @property
    def adaptive_limiter(self):
        return self._transport.adaptive_limiter

    async def discover(self) -> ChatDiscovery:
        """先试标准格式，不行再并行试其余格式；选中的格式立即生效（并经 ``on_wire`` 落库）。"""
        from ..llm.adaptive import request_progress_scope
        async with request_progress_scope():
            async with self._wire_lock():
                return await self._discover()

    async def _discover(self) -> ChatDiscovery:
        found = await discover_chat(self._transport)
        if found.wire is not None:
            self.wire = found.wire
            if self._on_wire is not None:
                from ..concurrency.pools import save_in_pool
                await save_in_pool(self._on_wire, found.wire)
        return found

    async def ensure_wire(self) -> ChatWire:
        from ..llm.adaptive import request_progress_scope
        async with request_progress_scope():
            return await self._ensure_wire()

    async def _ensure_wire(self) -> ChatWire:
        if self.wire is None:
            # Same-loop callers share the first successful discovery. Waiting
            # for this lock remains under the caller's logical-step deadline.
            async with self._wire_lock():
                if self.wire is None:
                    found = await self._discover()
                    if found.wire is None:
                        raise ChatRequestError(f"对话模型不可用：{found.error()}") from found.cause()
        assert self.wire is not None
        return self.wire

    async def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        system: str | None,
        tool_choice: str | None = None,
    ) -> AsyncIterator[ChatChunk]:
        from ..llm.adaptive import request_progress_scope
        try:
            async with request_progress_scope():
                async with aclosing(self._stream(messages, tools=tools, system=system, tool_choice=tool_choice)) as chunks:
                    async for chunk in chunks:
                        yield chunk
        except TimeoutError as exc:
            # Keep the physical deadline in the established transient-error API;
            # external cancellation is still propagated as CancelledError.
            raise ChatRequestError("对话模型等待内容超时（或达到绝对上限）") from exc

    async def _stream(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        system: str | None,
        tool_choice: str | None = None,
    ) -> AsyncIterator[ChatChunk]:
        """一轮：逐个产出增量文本 / 思考 / 工具调用分片（分片重组由调用方做）；空分片不产出。"""
        diagnostic = CURRENT.get()
        token = CURRENT.set(None) if diagnostic is not None else None
        try:
            wire = await self.ensure_wire()
        finally:
            if token is not None:
                CURRENT.reset(token)
        from ..concurrency.pools import finish_pool_task
        from ..llm.waits import local_model_wait
        # Request rendering, budget checks and their worker wait are local
        # preparation, not upstream silence. Keep the absolute wall cap active.
        with local_model_wait():
            body = await finish_pool_task(asyncio.create_task(asyncio.to_thread(
                self._prepare_request, wire, messages, tools, system, tool_choice, diagnostic)))
        async with aclosing(self._transport.pieces(body)) as pieces:
            async for piece in pieces:
                chunk = ChatChunk(text=piece.text, think=piece.think, tool_calls=piece.tool_calls, usage=normalize_usage(piece.usage),
                                  finish_reason=getattr(piece, "finish_reason", None))
                if chunk.text or chunk.think or chunk.tool_calls or chunk.usage or chunk.finish_reason:
                    yield chunk

    async def probe_tools(self) -> tuple[bool, str, int, bool]:
        """连通测试：返回 (supports_tools, served_model, elapsed_ms, reports_usage)。"""
        found = await self.discover()
        if found.wire is None:
            raise ChatRequestError(found.error() or "对话模型不可用") from found.cause()
        return found.supports_tools, self.spec.model, found.elapsed_ms, found.reports_usage


class EmbeddingClient:
    """一个检索模型的客户端：按选定的调用格式（``EmbeddingWire``）直接发 HTTP，见 ``embedding_wire``。

    ``wire`` 为 None（新配置、旧版本升级上来、或配置改过）时，第一次调用先并行探测一次，选中后经 ``on_wire`` 落库；
    探测全部失败不缓存，下次调用再探。选中的格式不支持批量时，``embed_batch`` 逐条发。
    """

    def __init__(self, spec: LLMSpec, dimension: int, *, wire: EmbeddingWire | None = None, on_wire: Callable[[EmbeddingWire], None] | None = None,
                 batch_size: int | None = None, max_workers: int | None = None) -> None:
        self.spec = spec
        self.dimension = dimension
        self.batch_size = batch_size
        self.max_workers = max_workers
        self.wire = wire
        self._on_wire = on_wire
        self._transport = EmbeddingTransport(spec)
        self._lock = threading.Lock()

    @property
    def adaptive_limiter(self):
        return self._transport.adaptive_limiter

    def discover(self) -> Discovery:
        """并行试所有候选格式；选中的格式立即生效（并经 ``on_wire`` 落库）。"""
        found = discover(self._transport, self.dimension)
        if found.wire is not None:
            self.wire = found.wire
            if self._on_wire is not None:
                self._on_wire(found.wire)
        return found

    def ensure_wire(self) -> EmbeddingWire:
        if self.wire is not None:
            return self.wire
        from ..llm.waits import remaining_s
        if not self._lock.acquire(timeout=remaining_s()):
            raise EmbeddingRequestError("等待检索模型格式探测超时", kind="timeout")
        try:
            if self.wire is None:
                found = self.discover()
                if found.wire is None:
                    raise EmbeddingRequestError(f"检索模型不可用：{found.error()}") from found.cause()
            assert self.wire is not None
            return self.wire
        finally:
            self._lock.release()

    def _request(self, texts: list[str], *, timeout_s: float | None = None) -> list[list[float]]:
        from ..llm.waits import request_deadline
        with request_deadline(timeout_s or self.spec.timeout_s):
            return self._request_impl(texts, timeout_s=timeout_s)

    def _request_impl(self, texts: list[str], *, timeout_s: float | None = None) -> list[list[float]]:
        wire = self.ensure_wire()
        options = {"timeout_s": timeout_s} if timeout_s is not None else {}
        if wire.batch or len(texts) == 1:
            vectors, _ = self._transport.send(wire, texts, self.dimension, **options)
        else:
            vectors = [self._transport.send(wire, [text], self.dimension, **options)[0][0] for text in texts]
        if len(vectors[0]) != self.dimension:
            raise EmbeddingRequestError(f"检索模型返回 {len(vectors[0])} 维向量，配置的是 {self.dimension} 维；请重新测试检索模型",
                                        kind="dimension", actual_dimension=len(vectors[0]), requested_dimension=self.dimension)
        return vectors

    def set_pause(self, pause) -> None:
        """Build-owned client: each actual HTTP request stops at the pause boundary."""
        self._transport.pause = pause

    @property
    def batch_limit(self) -> int | None:
        """每个 HTTP 请求最多几条文本：已知不能批量时为 1，否则不限（None）。"""
        if self.wire is not None and not self.wire.batch:
            return 1
        if self.spec.model == "text-embedding-v3" and "dashscope.aliyuncs.com" in self.spec.base_url:
            return 10
        return None

    def embed(self, text: str, *, timeout_s: float | None = None) -> list[float]:
        if not text.strip():
            return [0.0] * self.dimension
        return self._request([text.strip()], timeout_s=timeout_s)[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """把整个列表作为一个 HTTP 请求发出（格式不支持批量时逐条发），返回顺序与输入一致；并发由调用方控制。"""
        if not texts:
            return []
        return self._request(list(texts))

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """批量向量：按端点当前容量补充请求，空文本给零向量。"""
        if not texts:
            return []
        index = [i for i, t in enumerate(texts) if t.strip()]
        out: list[list[float]] = [[0.0] * self.dimension for _ in texts]
        if index:
            size = 1 if not self.ensure_wire().batch else max(1, self.batch_size or self.batch_limit or 16)
            if self.batch_limit is not None:
                size = min(size, self.batch_limit)
            chunks = [[texts[i].strip() for i in index[k:k + size]] for k in range(0, len(index), size)]
            results: dict[int, list[list[float]]] = {}
            with ThreadPoolExecutor(max_workers=len(chunks), thread_name_prefix="embedding") as pool:
                pending = {}
                cursor = 0
                while pending or cursor < len(chunks):
                    target = max(1, self.adaptive_limiter.current)
                    while cursor < len(chunks) and len(pending) < target:
                        pending[pool.submit(copy_context().run, self._request, chunks[cursor])] = cursor
                        cursor += 1
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        results[pending.pop(future)] = future.result()
            vectors = [v for k in range(len(chunks)) for v in results[k]]
            for i, vec in zip(index, vectors, strict=True):
                out[i] = vec
        return out

    def close(self) -> None:
        self._transport.close()
