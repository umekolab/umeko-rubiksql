"""Endpoint-adaptive batched embedding requests; drain workers before returning."""
from __future__ import annotations

from ..concurrency.pools import save_in_pool

import asyncio
import math
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
from dataclasses import dataclass, field
from datetime import UTC, datetime

from ..ids import new_id

from .profile_requests import TRANSIENT_PATIENCE_S, AdaptiveLimit, recovery_detail, retry_delay

# 服务拒绝整批后学到的每请求条数上限，按检索模型记在进程里：下一次建库直接从这里开始，
# 不再每次从 64 条重新试探、刷一串警告（DashScope text-embedding-v3 每请求最多 10 条）。
_learned_limits: dict[str, int] = {}
_learned_lock = threading.Lock()


def learned_batch_limit(key: str | None) -> int | None:
    if key is None:
        return None
    with _learned_lock:
        return _learned_limits.get(key)


def _learn_batch_limit(key: str | None, limit: int) -> None:
    if key is None:
        return
    with _learned_lock:
        _learned_limits[key] = min(limit, _learned_limits.get(key, limit))


def embedding_endpoint(embed_many, limit_key=None):
    """Use the physical endpoint, including through the build's rule wrapper."""
    client = getattr(embed_many, "__self__", None)
    spec = getattr(client, "spec", None)
    if spec is not None:
        from ..llm.adaptive import endpoint_key
        return repr(endpoint_key(spec.base_url, spec.model))
    return limit_key


def initial_batch_size(embed_many, configured=None, limit_key=None):
    client = getattr(embed_many, "__self__", None)
    provider_limit = getattr(client, "batch_limit", None)
    size = configured if configured is not None else (provider_limit or 16)
    if provider_limit:
        size = min(size, provider_limit)
    learned = learned_batch_limit(embedding_endpoint(embed_many, limit_key))
    return min(size, learned) if learned else size


def _error_texts(exc):
    current, seen = exc, set()
    texts = []
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status = getattr(current, "status_code", None) or getattr(getattr(current, "response", None), "status_code", None)
        # Authentication and transient failures must never teach a length limit,
        # even when a provider happens to mention input length in its message.
        if status in (401, 403, 408, 429) or isinstance(status, int) and status >= 500:
            return []
        text = str(current).lower().replace("_", " ")
        texts.append(text)
        current = current.__cause__ or current.__context__
    return texts


def _text_size_rejection(exc):
    return any(any(hint in text for hint in ("input too large", "input too long", "text too long",
                    "maximum input", "max input", "input length", "text length", "token limit",
                    "context length", "maximum context")) for text in _error_texts(exc))


def _size_rejection(exc):
    if _text_size_rejection(exc):
        return True
    if any(any(hint in text for hint in ("too many inputs", "batch too large", "batch size", "maximum batch", "maximum items"))
           for text in _error_texts(exc)):
        return True
    return False


def _documented_token_limit(embed_many, limit_key):
    # Alibaba Cloud's synchronous embedding API documents 8192 tokens per v3/v4
    # text. No compatible tokenizer is bundled: this value is metadata, never a
    # claim that a Python character is one provider token.
    spec = getattr(getattr(embed_many, "__self__", None), "spec", None)
    model = getattr(spec, "model", "") or limit_key or ""
    return 8192 if any(name in model for name in ("text-embedding-v3", "text-embedding-v4")) else None


@dataclass
class _Job:
    """One HTTP request: a group of distinct texts. Attempts carry over a transient retry."""

    keys: list[str]
    attempt: int = 0
    give_up_at: float | None = None
    queued: float = field(default_factory=time.monotonic, compare=False)
    queued_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(), compare=False)
    logical_id: str = field(default_factory=new_id, compare=False)
    last_request_id: str | None = field(default=None, compare=False)

    def halves(self) -> list["_Job"]:
        middle = max(1, len(self.keys) // 2)
        return [_Job(self.keys[:middle], self.attempt, self.give_up_at, logical_id=self.logical_id, last_request_id=self.last_request_id),
                _Job(self.keys[middle:], self.attempt, self.give_up_at, logical_id=self.logical_id, last_request_id=self.last_request_id)]


async def save_progress(callback, *args, **kwargs):
    """Keep ordered disk writes off the loop and finish before storage can close."""
    return await save_in_pool(callback, *args, **kwargs)


async def embed_texts(texts, embed_many, *, dimension, maximum=None, batch_size=None, progress, check_cancelled, remember=None, warn=None, pause=None, limit_key=None, observation_scope=None, limiter=None):
    """Embed every text; returns (vectors, notes).

    ``embed_many(list[str])`` must send exactly one provider request for the list it is given
    and return one vector per text, in order. Identical texts are requested once and the vector
    is shared by every position that carries that text. Up to ``batch_size`` distinct texts go
    into one request; the adaptive window counts requests in flight, not texts.

    An explicit provider input-size rejection halves the endpoint batch size and
    re-queues every text. Other permanent errors split only the rejected batch;
    they do not teach an endpoint capacity (an invalid key is not a batch limit).
    A single text explicitly rejected for input length is shortened and retried
    until the provider accepts a nonempty prefix. Other single-text rejections
    stop the build. Nonempty texts are never replaced by a zero vector. Original
    keys and indexes remain unchanged; notes and warnings identify truncation.

    Each provider request retains its model-configured timeout. Separately, each batch gets
    TRANSIENT_PATIENCE_S for retries from its first dispatch, excluding its initial queue wait.
    Backoff and subsequent attempts consume that budget; splitting or shortening preserves it.
    Existing model-chain fallback starts a new budget only for the affected batch. Exhaustion
    fails the source. There is no whole-stage deadline here: the caller owns cancellation and
    any overall stage budget. ``remember(index, vector)`` is called as each vector arrives,
    so an interrupted build keeps what it already has.

    ``limit_key`` (the embedding model) carries a learned batch cap across builds in this process:
    the next build starts at that cap instead of probing down from ``batch_size`` again.
    """
    if maximum is not None and (isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1):
        raise ValueError("向量请求并发上限必须是正整数或自动")
    if batch_size is not None and (isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1):
        raise ValueError("向量每请求条数必须是正整数或自动")
    client = getattr(embed_many, "__self__", None)
    shared = limiter or getattr(client, "adaptive_limiter", None)
    limit_key = embedding_endpoint(embed_many, limit_key)
    batch_size = initial_batch_size(embed_many, batch_size, limit_key)
    # Real clients admit every physical attempt at the transport. This scheduler
    # follows that controller without counting the same result twice. Plain
    # callable fixtures retain local scheduling with a workload-derived bound.
    local = AdaptiveLimit(maximum or max(1, len(texts)), window=min(maximum or 4, 4))

    def window():
        return shared.current if shared is not None else local.window

    def epoch():
        return shared.snapshot()["epoch"] if shared is not None else local.epoch
    results: list[list[float] | None] = [None] * len(texts)
    notes: dict[int, str] = {}
    completed = 0
    async def remember_vector(index, vector):
        if remember is None:
            return
        await save_progress(remember, index, vector)

    # Distinct non-blank texts, in first-seen order; blank texts never reach the provider.
    positions: dict[str, list[int]] = {}
    for index, text in enumerate(texts):
        if text and text.strip():
            positions.setdefault(text, []).append(index)
        else:
            results[index] = [0.0] * dimension
            completed += 1
            await remember_vector(index, results[index])
    sending = {key: key.strip() for key in positions}
    documented_token_limit = _documented_token_limit(embed_many, limit_key)
    truncations: dict[str, dict] = {}
    learned = learned_batch_limit(limit_key)
    batch_limit = min(batch_size, learned) if learned else batch_size
    keys = list(positions)
    todo: deque[_Job] = deque(_Job(keys[i:i + batch_limit]) for i in range(0, len(keys), batch_limit))
    pending: dict[asyncio.Future, tuple[_Job, int, dict]] = {}
    cooldown_until = 0.0
    # Sync provider calls retain their model-configured timeout. Cancelling an
    # asyncio wrapper cannot stop an HTTP thread; explicitly drain the pool.
    # This is the finite amount of work, not a service concurrency ceiling.
    # Threads are created lazily, only for the current adaptive window.
    pool = ThreadPoolExecutor(max_workers=max(1, len(keys)), thread_name_prefix="init-embedding")
    fallback_client = getattr(embed_many, "__self__", None)
    native_embed = getattr(fallback_client, "embed_batch_native", None)
    advance = getattr(fallback_client, "advance_after_failure", None)

    def request(batch: list[str], metadata: dict) -> list[list[float]]:
        if pause is not None:
            pause.check()
        with observation_scope(metadata) if observation_scope is not None else nullcontext():
            vectors = native_embed(batch) if native_embed is not None else embed_many(batch)
            if len(vectors) != len(batch):
                raise ValueError("检索模型返回的向量条数与请求条数不符")
            for vector in vectors:
                if len(vector) != dimension or not all(math.isfinite(float(v)) for v in vector):
                    raise ValueError("检索模型返回的向量维度不符或包含非有限值")
            return vectors

    async def settle(key: str, vector: list[float]) -> int:
        for index in positions[key]:
            results[index] = vector
            await remember_vector(index, vector)
        return len(positions[key])

    def status(message: str) -> str:
        return f"{message}；向量：当前同时 {window()} 个请求，自动适应模型服务，每个请求最多 {batch_limit} 条"

    async def recovery(message: str, payload: dict) -> None:
        # The observer and progress callback both write visible log entries in the
        # builder. Send a recovery event through one of them, never both.
        message = status(message)
        if warn is not None:
            await save_progress(warn, message, payload)
        else:
            await save_progress(progress, completed, len(texts), window(), message)

    if completed:
        await save_progress(progress, completed, len(texts), window(), status(f"{completed} 条内容为空，不需要检索"))
    workload = shared.build() if callable(getattr(shared, "build", None)) else nullcontext()
    workload.__enter__()
    try:
        while todo or pending:
            check_cancelled()
            # Other builds of this same endpoint may have learned a smaller
            # accepted batch while this build was in flight.
            batch_limit = min(batch_limit, learned_batch_limit(limit_key) or batch_limit)
            stopping = pause is not None and pause.requested
            if stopping and not pending:
                pause.check()
            while not (pause is not None and pause.requested) and todo and len(pending) < window() and time.monotonic() >= cooldown_until:
                job = todo.popleft()
                if len(job.keys) > batch_limit:
                    # The cap dropped while this job waited: re-chunk without losing its attempts.
                    todo.extendleft(_Job(job.keys[i:i + batch_limit], job.attempt, job.give_up_at, logical_id=job.logical_id,
                                         last_request_id=job.last_request_id) for i in reversed(range(0, len(job.keys), batch_limit)))
                    continue
                if job.give_up_at is None:
                    job.give_up_at = time.monotonic() + TRANSIENT_PATIENCE_S
                job.attempt += 1
                metadata = {"positions": [index for key in job.keys for index in positions[key]], "outer_attempt": job.attempt,
                            "logical_id": job.logical_id, "outer_retry_of": job.last_request_id,
                            "queued_at": job.queued_at, "queue_seconds": time.monotonic() - job.queued}
                future = asyncio.wrap_future(pool.submit(copy_context().run, request, [sending[key] for key in job.keys], metadata))
                pending[future] = (job, epoch(), metadata)
            if not pending:
                await asyncio.sleep(max(0.01, min(0.25, max(0.0, cooldown_until - time.monotonic()))))
                continue
            done, _ = await asyncio.wait(pending, timeout=0.25, return_when=asyncio.FIRST_COMPLETED)
            # Failures first, so simultaneous successes do not reopen a window that was just throttled.
            for future in sorted(done, key=lambda f: f.cancelled() or f.exception() is None):
                job, dispatched_epoch, metadata = pending.pop(future)
                job.last_request_id = metadata.get("physical_request_id") or job.last_request_id
                job.queued, job.queued_at = time.monotonic(), datetime.now(UTC).isoformat()
                first = positions[job.keys[0]][0]
                try:
                    vectors = future.result()
                except Exception as exc:
                    if pause is not None and pause.requested:
                        continue  # Failed/unfinished units are retried on resume.
                    delay = retry_delay(exc, job.attempt)
                    if delay is not None and shared is not None:
                        # The physical endpoint already enforces Retry-After for
                        # all builds. Do not add a second, stage-wide exponential
                        # pause after that cooldown has expired.
                        delay = shared.snapshot()["cooldown_seconds"]
                    # The original scheduler retains its retry/backoff. Only when it
                    # would stop retrying may the configured model chain take over.
                    terminal = delay is None or time.monotonic() + delay > job.give_up_at
                    if terminal and not _size_rejection(exc) and advance is not None and advance(exc):
                        job.give_up_at = None
                        cooldown_until = 0.0
                        job.attempt = 0
                        todo.appendleft(job)
                        continue
                    if delay is None:
                        if len(job.keys) > 1:
                            if _size_rejection(exc):
                                # 只往下调：上限已经降过以后，之前发出去的大批次陆续被拒，不能把上限又抬回去
                                reduced = max(1, len(job.keys) // 2)
                                if reduced < batch_limit:
                                    batch_limit = reduced
                                    _learn_batch_limit(limit_key, batch_limit)
                                    detail = recovery_detail(exc)
                                    await recovery(f"模型服务本次未接受 {len(job.keys)} 条内容，改为每次最多 {batch_limit} 条继续（具体错误：{detail}）", {"code": "embedding_batch_reduced", "batch_size": batch_limit, "detail": detail})
                            else:
                                await save_progress(progress, completed, len(texts), window(), status(f"模型服务本次未接受 {len(job.keys)} 条内容，分开后继续处理（具体错误：{recovery_detail(exc)}）"))
                            todo.extendleft(reversed(job.halves()))
                            continue
                        key = job.keys[0]
                        if _text_size_rejection(exc) and len(sending[key]) > 1:
                            current = sending[key]
                            # This is rejection-driven prefix shortening, not an
                            # exact token count. A documented model starts with
                            # at most that many characters; further refusals
                            # halve the prefix, including unknown endpoints.
                            length = (documented_token_limit if documented_token_limit and len(current) > documented_token_limit
                                      else max(1, len(current) // 2))
                            sending[key] = current[:length]
                            previous = truncations.get(key, {})
                            truncations[key] = {"code": "embedding_text_truncated", "positions": positions[key],
                                "original_characters": len(key), "sent_characters": length,
                                "documented_token_limit": documented_token_limit,
                                "reason": "provider_input_length_rejection", "method": "character_prefix_then_halving",
                                "shortening_attempts": previous.get("shortening_attempts", 0) + 1}
                            todo.appendleft(job)
                            continue
                        raise ValueError(f"检索模型无法接受第 {first + 1} 条原文，构建已停止；未用零向量替代（具体错误：{recovery_detail(exc)}）") from exc
                    if time.monotonic() + delay > job.give_up_at:
                        raise ValueError(f"检索向量本轮未能生成完成（第 {first + 1} 条；具体错误：{recovery_detail(exc)}）") from exc
                    if shared is None:
                        local.congested(dispatched_epoch)
                    cooldown_until = max(cooldown_until, time.monotonic() + delay)
                    todo.appendleft(job)
                    detail = recovery_detail(exc)
                    await recovery(f"模型服务本次未完成请求，{delay:g} 秒后重试（{len(job.keys)} 条内容，含第 {first + 1} 条，第 {job.attempt} 次请求；具体错误：{detail}）", {"code": "model_retry", "attempt": job.attempt, "delay_s": delay, "detail": detail})
                else:
                    if shared is None:
                        local.success(dispatched_epoch)
                    for key, vector in zip(job.keys, vectors, strict=True):
                        completed += await settle(key, vector)
                        if key in truncations:
                            payload = truncations[key]
                            message = (f"第 {positions[key][0] + 1} 条检索内容因模型长度限制已截短，"
                                       f"原文 {len(key)} 字符，本次发送 {len(sending[key])} 字符，已成功生成向量")
                            for index in positions[key]:
                                notes[index] = f"第 {index + 1} 条检索内容已截短（{len(key)} → {len(sending[key])} 字符），向量来自模型成功响应"
                            await recovery(message, payload)
                    await save_progress(progress, completed, len(texts), window(), status("正在生成检索所需的数据"))
        return results, [notes[index] for index in sorted(notes)]
    finally:
        # Even cancelled/failed builds must leave no live provider requests behind.
        await asyncio.to_thread(pool.shutdown, wait=True, cancel_futures=True)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        workload.__exit__(None, None, None)
