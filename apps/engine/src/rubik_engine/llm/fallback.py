"""Ordered model fallback; run-local selection and process-local failure cooldowns."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from contextlib import aclosing
from contextvars import ContextVar
from typing import Any

import httpx

from ..hb.chat_wire import ChatRequestError
from ..hb.embedding_wire import EmbeddingRequestError
from ..hb.model_diagnostics import CURRENT

log = logging.getLogger(__name__)
COOLDOWN_S = 300.0


def request_failure(exc: BaseException) -> bool:
    """Only transport/provider errors switch models; cancellation and bad output do not."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if getattr(exc, "status_code", None) is not None:
            return True
        if getattr(exc, "kind", None) in {"timeout", "connection", "provider"}:
            return True
        if isinstance(exc, (TimeoutError, ConnectionError, httpx.TransportError)) or type(exc).__name__ in {
            "APITimeoutError", "APIConnectionError", "ReadTimeout", "ConnectTimeout", "PoolTimeout",
            "WriteTimeout", "ConnectError", "ReadError", "WriteError", "RemoteProtocolError",
        }:
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def failure_reason(exc: BaseException) -> str:
    """No response body, URL, credential or prompt is included in public reasons."""
    current, seen = exc, set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        configured = getattr(current, "admin_parameter_keys", ())
        rejected = getattr(current, "rejected_parameter_keys", ())
        if getattr(current, "kind", None) == "invalid_index":
            return "检索模型返回的 index 重复、缺失或超出范围，无法对应输入文本"
        if configured:
            return "模型服务不支持管理员配置的参数 " + "、".join(configured)
        if rejected:
            return "模型服务不支持请求参数 " + "、".join(rejected)
        status = getattr(current, "status_code", None)
        if getattr(current, "kind", None) == "provider":
            return f"模型服务报告错误（状态 {status}）" if status is not None else "模型服务报告错误"
        if status is not None:
            return f"服务返回 HTTP {status}"
        if getattr(current, "kind", None) == "timeout" or isinstance(current, TimeoutError) or "Timeout" in type(current).__name__:
            return "请求超时"
        if getattr(current, "kind", None) == "connection" or isinstance(current, ConnectionError) or type(current).__name__ in {
            "APIConnectionError", "ConnectError", "ReadError", "WriteError", "RemoteProtocolError",
        }:
            return "网络连接失败"
        current = current.__cause__ or current.__context__
    return "模型请求失败"


class CooldownRegistry:
    def __init__(self, *, clock: Callable[[], float] = time.monotonic, seconds: float = COOLDOWN_S) -> None:
        self.clock, self.seconds = clock, seconds
        self._entries: dict[tuple[str, str], tuple[float, str]] = {}
        self._lock = threading.Lock()

    def failed(self, kind: str, model_id: str, reason: str) -> None:
        with self._lock:
            self._entries[kind, model_id] = (self.clock() + self.seconds, reason)

    def reason(self, kind: str, model_id: str) -> str | None:
        with self._lock:
            entry = self._entries.get((kind, model_id))
            if entry and entry[0] > self.clock():
                return "冷却中（上次" + entry[1] + "）"
            self._entries.pop((kind, model_id), None)
            return None


class FallbackStepRetry(ChatRequestError):
    fallback_retry = True

    def __init__(self, *, delay_s: float = 0.0, native_retry: bool = False) -> None:
        super().__init__("本步模型请求需要重新开始")
        self.delay_s, self.native_retry = delay_s, native_retry


class AllChatModelsFailed(ChatRequestError):
    fallback_exhausted = True
    has_temporary_failure = False


class AllEmbeddingModelsFailed(EmbeddingRequestError):
    fallback_exhausted = True


class _Fallback:
    kind = ""

    def __init__(self, primary_id: str, fallback_ids: list[str], client_factory: Callable,
                 *, names: dict[str, str] | None = None, cooldown: CooldownRegistry | None = None) -> None:
        self.primary_model_id = primary_id
        self._ids = list(dict.fromkeys([primary_id, *fallback_ids[:3]]))
        self._factory, self._names = client_factory, names or {}
        self._cooldown = cooldown or CooldownRegistry()
        self._index = 0
        self._clients: dict[str, Any] = {}
        self._failures: dict[str, str] = {}
        self._on_fallback: Callable[[dict], None] | None = None
        self._selection_lock = threading.RLock()

    @property
    def actual_model_id(self) -> str:
        return self._ids[self._index]

    @property
    def _current(self):
        return self._client(self.actual_model_id)

    def _client(self, model_id: str):
        with self._selection_lock:
            if model_id not in self._clients:
                self._clients[model_id] = self._factory(model_id)
            return self._clients[model_id]

    def __getattr__(self, key: str):
        if key.startswith("_"):
            raise AttributeError(key)
        # The product factory and selection worker initialize a client before
        # exposing its index. Reading spec/limiter never waits behind DB IO.
        client = self._clients.get(self.actual_model_id)
        return getattr(client if client is not None else self._current, key)

    def set_on_fallback(self, callback: Callable[[dict], None]) -> None:
        self._on_fallback = callback

    def metadata(self) -> dict:
        return {"primary_model_id": self.primary_model_id, "actual_model_id": self.actual_model_id,
                "fallback_used": self.actual_model_id != self.primary_model_id,
                "failures": [{"model_id": key, "name": self._names.get(key, key), "reason": value}
                             for key, value in self._failures.items()]}

    def _exhausted(self):
        reasons = "；".join(f"{self._names.get(key, key)}：{value}" for key, value in self._failures.items())
        error = AllChatModelsFailed if self.kind == "chat" else AllEmbeddingModelsFailed
        return error("所有" + ("对话" if self.kind == "chat" else "检索") + "模型都不可用：" + reasons)

    def _select(self, failed_id: str, reason: str, *, cooldown: bool = True) -> None:
        with self._selection_lock:
            self._failures[failed_id] = reason
            if cooldown:
                self._cooldown.failed(self.kind, failed_id, reason)
            if failed_id != self.actual_model_id:
                return  # Another concurrent build request already moved the selection.
            old = self.actual_model_id
            index = self._index + 1
            while index < len(self._ids):
                candidate = self._ids[index]
                cooling = self._cooldown.reason(self.kind, candidate)
                if not cooling:
                    self._client(candidate)
                    self._index = index
                    event = {"kind": self.kind, "from_model_id": old, "to_model_id": candidate,
                             "from_name": self._names.get(old, old), "to_name": self._names.get(candidate, candidate),
                             "reason": reason}
                    log.warning("%s模型从 %s 切换到 %s（%s）", "对话" if self.kind == "chat" else "检索",
                                event["from_name"], event["to_name"], reason)
                    if self._on_fallback is not None:
                        self._on_fallback(event)
                    return
                self._failures[candidate] = cooling
                index += 1
            raise self._exhausted()

    def _ready(self) -> None:
        reason = self._cooldown.reason(self.kind, self.actual_model_id)
        if reason:
            self._select(self.actual_model_id, reason, cooldown=False)


class ChatFallbackClient(_Fallback):
    kind = "chat"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._native_retries = 0
        self._retry_last_transient = False
        self._temporary_failures: set[str] = set()
        # Wording/followups can use this same wrapper concurrently. Retain a
        # mid-stream restart's count in its caller task, never on the client.
        self._attempt: ContextVar[tuple[object, int] | None] = ContextVar("fallback_attempt", default=None)

    def set_native_retries(self, count: int) -> None:
        self._native_retries = count

    def use_request_local_cooldown(self) -> None:
        """A subsequent reasoning read may probe the models again."""
        self._cooldown = CooldownRegistry()

    def retry_transient_until_stalled(self) -> None:
        self._retry_last_transient = True

    async def stream(self, messages, *, tools, system, tool_choice=None):
        from ..knowledge.profile_requests import congestion_failure, retry_delay
        from ..concurrency.pools import save_in_pool
        from .waits import current_step_budget, dashboard_first_header_s

        dashboard = dashboard_first_header_s() is not None
        if dashboard:
            from ..dashboard.recovery import model_budget_stop, model_retry_delay
        await save_in_pool(self._ready)
        task = asyncio.current_task()
        previous = self._attempt.get()
        attempt = previous[1] if previous is not None and previous[0] is task else 0
        while True:
            emitted = False
            model_id = self.actual_model_id
            try:
                options = {"tool_choice": tool_choice} if tool_choice is not None else {}
                client = await save_in_pool(self._client, model_id)
                async with aclosing(client.stream(messages, tools=tools, system=system, **options)) as stream:
                    async for chunk in stream:
                        emitted = True
                        yield chunk
                self._attempt.set(None)
                return
            except Exception as exc:
                if not request_failure(exc) or (dashboard and model_budget_stop(exc)):
                    self._attempt.set(None)
                    raise
                attempt += 1
                self._attempt.set((task, attempt))
                delay = retry_delay(exc, attempt)
                transient = delay is not None
                more_time = self._retry_last_transient and current_step_budget() is not None
                remaining = self._ids[self._index + 1:]
                native = delay is not None and (attempt <= self._native_retries or
                         (more_time and not any(not self._cooldown.reason(self.kind, key) for key in remaining)))
                if dashboard and delay is not None:
                    if not native and not any(not self._cooldown.reason(self.kind, key) for key in remaining):
                        # The block owns the recovery window for the last
                        # usable model and can still try it after a bad stretch.
                        self._attempt.set(None)
                        raise
                    delay = model_retry_delay(exc, attempt) or 0.0
                else:
                    delay = min(delay, 8.0) if native else 0.0
                if not native:
                    self._attempt.set(None)
                    if transient or congestion_failure(exc):
                        self._temporary_failures.add(model_id)
                    else:
                        self._temporary_failures.discard(model_id)
                    try:
                        await save_in_pool(self._select, model_id, failure_reason(exc))
                    except AllChatModelsFailed as exhausted:
                        exhausted.has_temporary_failure = bool(self._temporary_failures)
                        raise
                    attempt = 0
                from ..runs.facts import CURRENT as FACT_CURRENT
                from .request_facts import note_retry
                note_retry(FACT_CURRENT.get(), reason=exc, wait=delay)
                if emitted:
                    raise FallbackStepRetry(delay_s=delay, native_retry=native) from exc
                diagnostic = CURRENT.get()
                if diagnostic is not None and hasattr(diagnostic, "next_attempt"):
                    diagnostic.next_attempt(exc)
                if delay:
                    from contextlib import nullcontext

                    from ..runs.facts import CURRENT as FACT_CURRENT
                    facts = FACT_CURRENT.get()
                    if facts is not None:
                        facts.record("action", kind="retry", message=str(exc))
                    with facts.span("waiting", operation="model_retry_delay") if facts is not None else nullcontext():
                        budget = current_step_budget()
                        if budget is None:
                            await asyncio.sleep(delay)
                        else:
                            await budget.sleep(delay)
            except BaseException:
                self._attempt.set(None)
                raise


class EmbeddingFallbackClient(_Fallback):
    kind = "embedding"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._pause = None

    def _request_model(self) -> str:
        """Each embedding request starts from primary; cooldowns skip failed models.

        The returned identity pins in-flight work even when another batch switches.
        Chat's run-local sticky selection deliberately does not use this boundary.
        """
        with self._selection_lock:
            self._index = 0
            self._ready()
            return self.actual_model_id

    def _call(self, method: str, *args, **kwargs):
        model_id = self._request_model()
        while True:
            try:
                return getattr(self._client(model_id), method)(*args, **kwargs)
            except Exception as exc:
                if not request_failure(exc):
                    raise
                self._select(model_id, failure_reason(exc))
                model_id = self.actual_model_id

    def embed(self, text: str, *, timeout_s: float | None = None):
        return self._call("embed", text, timeout_s=timeout_s)

    def embed_batch(self, texts: list[str]):
        return self._call("embed_batch", texts)

    def ensure_wire(self):
        return self._call("ensure_wire")

    def embed_many(self, texts: list[str]):
        return self._call("embed_many", texts)

    def embed_batch_native(self, texts: list[str]):
        """Build scheduler owns its existing retry/backoff before calling advance."""
        model_id = self._request_model()
        try:
            return self._client(model_id).embed_batch(texts)
        except Exception as exc:
            exc.fallback_model_id = model_id
            raise

    def advance_after_failure(self, exc: BaseException) -> bool:
        if not request_failure(exc):
            return False
        self._select(getattr(exc, "fallback_model_id", self.actual_model_id), failure_reason(exc))
        return True

    def set_pause(self, pause) -> None:
        self._pause = pause
        for model_id in self._ids:
            # Job-owned isolated clients must all inherit the same pause boundary.
            if model_id not in self._clients:
                self._clients[model_id] = self._factory(model_id)
            client = self._clients[model_id]
            client.set_pause(pause)

    def close(self) -> None:
        for client in self._clients.values():
            client.close()
