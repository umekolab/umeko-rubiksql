"""问答检索：每次尝试有总等待上限，暂时性故障立即重试一次。

超时不等待或取消工作线程；迟到的结果/异常只消费并丢弃。线程池满时排队也计入等待上限。
构建、规则保存、后台学习与格式探测不调用此入口，共享客户端的默认超时不变。
"""

from __future__ import annotations

import logging
import math
import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from functools import partial
from contextvars import copy_context
from time import perf_counter

from .embedding_wire import EmbeddingRequestError
from .llm import EmbeddingClient
from .vector_identity import embedding_identity

log = logging.getLogger(__name__)
# 与工具线程（默认执行器最多 32 个）同量级：并发提问时排队时间也算进等待上限，池太小会把正常请求判成超时
_POOL = ThreadPoolExecutor(max_workers=32, thread_name_prefix="query-embed")
# Bound both entry count and retained vector payload; answers and tool results never enter this cache.
_CACHE_MAX_ENTRIES = 256
_CACHE_MAX_BYTES = 16 * 1024 * 1024
_CACHE: OrderedDict[tuple[str, int, str], tuple[float, ...]] = OrderedDict()
_CACHE_BYTES = 0
_CACHE_LOCK = threading.Lock()


def _key(client, text, model_id=""):
    dimension = getattr(client, "dimension", None)
    spec = getattr(getattr(client, "_transport", None), "spec", None) or getattr(client, "spec", None)
    if not isinstance(dimension, int) or dimension <= 0 or not getattr(spec, "base_url", None):
        return None
    return embedding_identity(client, model_id=model_id), dimension, text


def _cached(key):
    if key is None:
        return None
    with _CACHE_LOCK:
        vector = _CACHE.get(key)
        if vector is not None:
            _CACHE.move_to_end(key)
            return list(vector)
    return None


def _remember(key, vector):
    global _CACHE_BYTES
    if key is None or len(vector) != key[1] or not all(math.isfinite(float(v)) for v in vector):
        return
    # Python float + tuple pointer, plus a conservative UTF-8/text allowance.
    size = len(vector) * 32 + len(key[2].encode("utf-8")) * 4 + 256
    if size > _CACHE_MAX_BYTES:
        return
    values = tuple(float(v) for v in vector)
    with _CACHE_LOCK:
        previous = _CACHE.pop(key, None)
        if previous is not None:
            _CACHE_BYTES -= len(previous) * 32 + len(key[2].encode("utf-8")) * 4 + 256
        _CACHE[key] = values
        _CACHE_BYTES += size
        while len(_CACHE) > _CACHE_MAX_ENTRIES or _CACHE_BYTES > _CACHE_MAX_BYTES:
            old_key, old = _CACHE.popitem(last=False)
            _CACHE_BYTES -= len(old) * 32 + len(old_key[2].encode("utf-8")) * 4 + 256


def _discard(future: Future) -> None:
    future.exception()


def _reason(error: EmbeddingRequestError, limit: float) -> str:
    if error.kind == "timeout":
        return f"超时（{limit:g} 秒）"
    if error.kind == "connection":
        return f"无法连接（{error}）"
    return str(error)


def query_embed(client: EmbeddingClient, text: str, *, timeout_s: float) -> list[float]:
    from ..llm.waits import retrieval_wait

    with retrieval_wait():
        return _query_embed(client, text, timeout_s=timeout_s)


def _query_embed(client: EmbeddingClient, text: str, *, timeout_s: float) -> list[float]:
    from ..llm.fallback import EmbeddingFallbackClient

    if isinstance(client, EmbeddingFallbackClient):
        return _fallback_query(client, text, timeout_s=timeout_s)
    cached = _cached(_key(client, text))
    if cached is not None:
        return cached
    failures: list[str] = []
    for attempt in range(1, 3):
        started = perf_counter()
        config = embedding_identity(client, include_wire=False)
        future = _POOL.submit(copy_context().run, client.embed, text, timeout_s=timeout_s)
        try:
            vector = future.result(timeout=timeout_s)
        except TimeoutError:
            future.add_done_callback(_discard)
            error = EmbeddingRequestError(f"请求超时（{timeout_s:g} 秒）", kind="timeout")
        except EmbeddingRequestError as exc:
            error = exc
        else:
            if attempt == 2:
                log.info("检索模型重试成功（第 2 次请求，等了 %d 毫秒）", (perf_counter() - started) * 1000)
            if config == embedding_identity(client, include_wire=False):
                _remember(_key(client, text), vector)
            return vector
        failures.append(f"第 {attempt} 次{_reason(error, timeout_s)}")
        retryable = error.kind in ("timeout", "connection") or (error.status_code is not None and 500 <= error.status_code < 600)
        if attempt == 1 and retryable:
            label = {"timeout": "超时", "connection": "无法连接"}.get(error.kind, f"HTTP {error.status_code}")
            log.warning("检索模型请求第 %d 次失败（%s，等了 %d 毫秒，上限 %g 秒），立即重试",
                        attempt, label, (perf_counter() - started) * 1000, timeout_s)
            continue
        if attempt == 1:
            raise error
        raise EmbeddingRequestError("检索模型两次请求都失败：" + "，".join(failures),
                                    kind=error.kind, status_code=error.status_code, response=error.response) from error
    raise AssertionError("unreachable")


def _fallback_query(client, text: str, *, timeout_s: float) -> list[float]:
    """Each model has one total deadline; late primary results cannot replace a fallback."""
    from ..llm.fallback import request_failure

    model_id = client._request_model()
    while True:
        raw = client._client(model_id)
        cached = _cached(_key(raw, text, model_id))
        if cached is not None:
            return cached
        config = embedding_identity(raw, model_id=model_id, include_wire=False)
        future = _POOL.submit(copy_context().run, raw.embed, text, timeout_s=timeout_s)
        try:
            vector = future.result(timeout=timeout_s)
        except TimeoutError:
            future.add_done_callback(_discard)
            error = EmbeddingRequestError(f"请求超时（{timeout_s:g} 秒）", kind="timeout")
        except Exception as exc:
            if not request_failure(exc):
                raise
            error = exc
        else:
            if config == embedding_identity(raw, model_id=model_id, include_wire=False):
                _remember(_key(raw, text, model_id), vector)
            return vector
        error.fallback_model_id = model_id
        client.advance_after_failure(error)
        model_id = client.actual_model_id


def question_embedding(client: EmbeddingClient, timeout_s: float):
    """返回给 ToolRunner 的单文本 callable；不改变 client/spec/transport 的共享默认值。"""
    return partial(query_embed, client, timeout_s=timeout_s)
