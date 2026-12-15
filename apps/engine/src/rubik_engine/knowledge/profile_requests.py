"""Schedule independent descriptions using the model endpoint's adaptive window.

The transport owns endpoint admission and feedback. Legacy/custom clients without
that limiter use a local adaptive window, with an optional explicit caller cap.
Concurrent failures from the same window cause one reduction, not repeated
halving. Failed targets get two attempts per round and three deferred rounds;
unavailable descriptions finally use existing evidence and remain pending rewrite.
"""

from __future__ import annotations

from ..concurrency.pools import save_in_pool

import asyncio
import time
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime, timezone
from email.utils import parsedate_to_datetime

from ..hb.llm import ChatClient
from ..ids import new_id
from ..llm.adaptive import request_with_timeout
from ..llm.waits import request_class
from ..sources.redact import public_error, redact
from .profile import Batch, DescriptionSelectionError, deterministic_select, llm_select
from .profile_segments import Segment, SegmentQueue, combine, select_segment

# Retained for callers importing the old constant; description retries are now round-bounded.
TRANSIENT_PATIENCE_S = 600.0
# Two attempts ride out brief errors without holding a failing target in place indefinitely.
IN_PLACE_ATTEMPTS = 2
DEFERRED_RETRY_DELAYS_S = (60.0, 180.0, 600.0)
# Starting at one made a small source wait through 1, 2, 4, 8 before real concurrency.
START_CONCURRENCY = 8


class ProfileDeferred(RuntimeError):
    """Unfinished descriptions can be retried against the saved build inputs."""


def request_counts(maximum: int | None, current: int | None = None) -> str:
    """Display the configured cap separately from the adaptive request window."""
    if current is None:
        current = min(maximum, START_CONCURRENCY) if maximum is not None else START_CONCURRENCY
    if maximum is None:
        return f"自动调整并发，当前 {current} 个请求"
    return f"同时最多 {maximum} 个请求，当前 {current} 个"


def failure_reason(exc: BaseException) -> str:
    """Classify failures without echoing provider bodies, credentials or prompts."""
    current, seen = exc, set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        configured = getattr(current, "admin_parameter_keys", ())
        rejected = getattr(current, "rejected_parameter_keys", ())
        if getattr(current, "kind", None) == "invalid_index":
            return "检索模型返回的 index 重复、缺失或超出范围；请检查向量服务响应"
        if configured:
            return "模型服务不支持管理员配置的参数 " + "、".join(configured) + "；请管理员调整该项配置"
        if rejected:
            return "模型服务不支持请求参数 " + "、".join(rejected) + "；已停止兼容重试"
        if isinstance(current, DescriptionSelectionError):
            return str(current)
        response = getattr(current, "response", None)
        status = getattr(current, "status_code", None) or getattr(response, "status_code", None)
        if isinstance(status, int):
            hint = {401: "请检查默认对话模型的密钥", 403: "请检查模型访问权限",
                    404: "请检查模型名称及 API 地址", 400: "请检查模型名称、请求参数和上下文长度",
                    422: "请检查模型请求参数", 429: "请求受到限流，请稍后重试"}.get(status, "请检查模型服务状态")
            return f"模型服务返回 HTTP {status}；{hint}"
        if isinstance(current, TimeoutError) or type(current).__name__ in {"APITimeoutError", "ReadTimeout", "ConnectTimeout", "PoolTimeout", "WriteTimeout"}:
            return "模型请求超时，请检查服务响应速度或调整描述请求超时"
        if type(current).__name__ in {"APIConnectionError", "ConnectError", "ReadError", "RemoteProtocolError"}:
            return "无法正常连接模型服务，请检查 API 地址与网络"
        current = current.__cause__ or current.__context__
    return f"模型调用异常（{type(exc).__name__}），请检查默认对话模型配置"


def recovery_detail(exc: BaseException) -> str:
    """Preserve the full redacted error chain for copied diagnostics."""
    parts, seen = [], set()
    current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        detail = public_error(current, max_chars=len(redact(str(current))) + len(type(current).__name__) + 10)
        response = getattr(current, "response", None)
        status = getattr(current, "status_code", None) or getattr(response, "status_code", None)
        parts.append(f"HTTP {status}; {detail}" if isinstance(status, int) else detail)
        current = current.__cause__ or current.__context__
    return " | ".join(parts)


def recovery_reason(exc: BaseException) -> str:
    """Short error fact for automatic recovery; detailed diagnostics stay in payloads."""
    return failure_reason(exc).split("；", 1)[0].split("，请", 1)[0].replace("模型服务返回", "服务返回")


@dataclass
class AdaptiveLimit:
    maximum: int | None
    window: int = 1
    epoch: int = 0
    successes: int = 0
    slow_start: bool = True

    def success(self, epoch: int) -> None:
        if epoch != self.epoch:
            return
        self.successes += 1
        if self.successes >= self.window:
            self.successes = 0
            grown = self.window * 2 if self.slow_start else self.window + 1
            self.window = min(self.maximum, grown) if self.maximum is not None else grown

    def congested(self, epoch: int) -> None:
        if epoch == self.epoch:
            floor = min(2, self.maximum) if self.maximum is not None else 2
            self.window = max(floor, self.window // 2)
            self.epoch += 1
            self.successes = 0
            self.slow_start = False


def configuration_failure(exc: BaseException) -> bool:
    """Configuration errors stop dispatch; transport/body failures do not."""
    current, seen = exc, set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "response", None)
        status = getattr(current, "status_code", None) or getattr(response, "status_code", None)
        text = str(current).lower().replace("_", " ")
        if status in {401, 403, 404} or any(hint in text for hint in (
            "model not found", "modelnotfound", "invalid api key", "invalid key", "incorrect api key",
        )) or ("model" in text and ("does not exist" in text or "not found" in text)):
            return True
        current = current.__cause__ or current.__context__
    return False


def congestion_failure(exc: BaseException) -> bool:
    current, seen = exc, set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "response", None)
        status = getattr(current, "status_code", None) or getattr(response, "status_code", None)
        if status == 429 or (isinstance(status, int) and 500 <= status < 600) or isinstance(current, (TimeoutError, ConnectionError)) or type(current).__name__ in {
            "APITimeoutError", "ReadTimeout", "ConnectTimeout", "PoolTimeout", "WriteTimeout",
            "APIConnectionError", "ConnectError", "ReadError", "RemoteProtocolError", "SSLError",
        }:
            return True
        current = current.__cause__ or current.__context__
    return False


def retry_delay(exc: BaseException, attempt: int) -> float | None:
    """Classify typed/HTTP errors through SDK wrappers, without logging their text."""
    seen = set()
    current: BaseException | None = exc
    transient = False
    delay = None
    if configuration_failure(exc):
        return None
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "connection_exhausted", False):
            return None
        response = getattr(current, "response", None)
        status = getattr(current, "status_code", None) or getattr(response, "status_code", None)
        chat_error = any(base.__name__ == "ChatRequestError" for base in type(current).__mro__)
        if status is not None:
            if status != 429 and not (isinstance(status, int) and 500 <= status < 600) and not (chat_error and isinstance(status, int) and 200 <= status < 300):
                return None
            transient = True
        if isinstance(current, TimeoutError) or chat_error or type(current).__name__ in {
            "APITimeoutError", "APIConnectionError", "ReadTimeout", "ConnectTimeout", "PoolTimeout",
            "WriteTimeout", "ConnectError", "ReadError", "RemoteProtocolError", "SSLError", "ChatRequestError",
        }:
            transient = True
        headers = getattr(response, "headers", None) or getattr(current, "headers", None) or {}
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw:
            try:
                delay = max(0.0, float(raw))
            except (TypeError, ValueError):
                try:
                    date = parsedate_to_datetime(str(raw))
                    if date.tzinfo is None:
                        date = date.replace(tzinfo=timezone.utc)
                    delay = max(0.0, (date - datetime.now(timezone.utc)).total_seconds())
                except (ValueError, TypeError, OverflowError):
                    pass
        current = current.__cause__ or current.__context__
    if not transient:
        return None
    return max(min(30.0, 2.0 ** (attempt - 1)), delay or 0.0)


async def select_columns(
    batches: list[Batch],
    client: ChatClient,
    *,
    maximum: int | None = None,
    timeout_s: float,
    progress: Callable[[int, int, int, str], None],
    check_cancelled: Callable[[], None],
    remember: Callable[[Batch], None] | None = None,
    warn: Callable[[str, dict], None] | None = None,
    pause=None,
    observation_scope=None,
    clock: Callable[[], float] | None = None,
    sleep: Callable[[float], Awaitable[None]] | None = None,
    per_table: bool = False,
    defer_transient: bool = False,
) -> list[str]:
    """Select descriptions and await/cancel every request before returning.

    ``per_table`` combines a table and up to 50 columns into one request. All
    segments can run concurrently through the endpoint limiter. A failed segment
    splits into two halves down to one object. Missing/invalid members of an
    otherwise usable response and failed singletons enter the unchanged
    individual retry/deferral/fallback path below.

    Each request keeps ``timeout_s``. Transient failures get two attempts in each
    round, with existing exponential/Retry-After backoff; only failed targets are
    retried after 60, 180, then 600 seconds. Exhaustion falls back to deterministic
    evidence with ``pending_rewrite=True``. Configuration failures cancel and
    drain in-flight requests and fall back all unfinished targets immediately.
    Only valid model selections reach ``remember``. Cancellation and pause still
    propagate. The optional clock/sleep pair makes waits deterministic in tests.
    """
    if maximum is not None and (isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1):
        raise ValueError("描述请求并发上限必须是正整数或自动")
    endpoint_limit = getattr(client, "adaptive_limiter", None)
    limiter = AdaptiveLimit(maximum, window=min(maximum, START_CONCURRENCY) if maximum is not None else START_CONCURRENCY)

    def window():
        current = endpoint_limit.current if endpoint_limit is not None else limiter.window
        return min(maximum, current) if maximum is not None else current
    clock = clock or time.monotonic
    sleep = sleep or asyncio.sleep
    todo = SegmentQueue(batches, per_table=per_table)
    attempts = [0] * len(batches)
    round_attempts = [0] * len(batches)
    pending: dict[asyncio.Task, tuple[Segment, int]] = {}
    deferred: list[int] = []
    deferred_round = 0
    cooldown_until = 0.0
    completed = 0
    finished: set[int] = set()
    fallen_back: set[int] = set()
    queued = {index: (clock(), datetime.now(UTC).isoformat()) for index in range(len(batches))}
    logical_ids = {index: new_id() for index in range(len(batches))}
    last_request_ids = {}

    async def observed_select(segment, attempt):
        index = segment.indices[0]
        since, queued_at = queued[index]
        metadata = {"target_id": batches[index].targets[0].id, "outer_attempt": attempt,
                    "logical_id": logical_ids[index], "outer_retry_of": last_request_ids.get(index),
                    "queued_at": queued_at, "queue_seconds": clock() - since,
                    "target_ids": [batches[i].targets[0].id for i in segment.indices]}
        try:
            with request_class("background"), observation_scope(metadata) if observation_scope is not None else nullcontext():
                if segment.table is not None:
                    return await select_segment(combine([batches[i] for i in segment.indices]), client)
                await llm_select(batches[index], client)
                return {batches[index].targets[0].id}
        finally:
            if metadata.get("physical_request_id"):
                for item in segment.indices:
                    last_request_ids[item] = metadata["physical_request_id"]

    async def notify(message, payload):
        if warn is not None:
            await save_in_pool(warn, message, payload)
        else:
            await save_in_pool(progress, completed, len(batches), window(), message)

    retry_error = None

    async def fallback(index, detail):
        nonlocal completed
        batch = batches[index]
        deterministic_select(batch)
        for target in batch.targets:
            target.pending_rewrite = True
        fallen_back.add(index)
        finished.add(index)
        completed += 1
        label = batch.targets[0].label
        await notify(f"{label} 的说明已改用现有资料，待后续重写（具体错误：{detail}）；{request_counts(maximum, window())}",
                     {"code": "profile_fallback", "target_id": batch.targets[0].id,
                      "detail": detail, "pending_rewrite": True})

    async def succeeded(index, epoch):
        nonlocal completed
        batch = batches[index]
        completed += 1
        finished.add(index)
        for target in batch.targets:
            target.pending_rewrite = False
        if remember is not None:
            await save_in_pool(remember, batch)
        await save_in_pool(progress, completed, len(batches), window(), f"已完成 {batch.targets[0].label}；{request_counts(maximum, window())}")

    async def wait_until(deadline):
        while clock() < deadline:
            check_cancelled()
            if pause is not None:
                pause.check()
            await sleep(min(0.25, max(0.0, deadline - clock())))

    build = getattr(endpoint_limit, "build", None)
    workload = build() if callable(build) else nullcontext()
    workload.__enter__()
    try:
        while todo or pending or deferred:
            check_cancelled()
            stopping = pause is not None and pause.requested
            if stopping and not pending:
                pause.check()
            if not todo and not pending and deferred:
                delay = DEFERRED_RETRY_DELAYS_S[deferred_round]
                deferred_round += 1
                await notify(f"{len(deferred)} 项说明将在 {delay:g} 秒后进行第 {deferred_round} 轮补试",
                             {"code": "profile_round", "round": deferred_round,
                              "delay_s": delay, "count": len(deferred)})
                await wait_until(clock() + delay)
                todo.extend(sorted(deferred))
                deferred.clear()
                round_attempts = [0] * len(batches)
                cooldown_until = 0.0
            while not (pause is not None and pause.requested) and todo and len(pending) < window() and clock() >= cooldown_until:
                segment = todo.take()
                index = segment.indices[0]
                for item in segment.indices:
                    attempts[item] += 1
                    # A grouped attempt must not consume the p335 per-object budget.
                    if segment.table is None:
                        round_attempts[item] += 1
                task = asyncio.create_task(request_with_timeout(observed_select(segment, attempts[index]), timeout_s))
                pending[task] = (segment, limiter.epoch)
            if not pending:
                if window() < 1:
                    await sleep(0.05)
                else:
                    await wait_until(cooldown_until)
                continue
            done, _ = await asyncio.wait(pending, timeout=0.25, return_when=asyncio.FIRST_COMPLETED)
            # Process failures first, so simultaneous successes do not reopen a
            # window that was just throttled. Successful old-epoch calls still count.
            # Among failures, report the earliest target so the message does not depend on timing.
            ordered = sorted(done, key=lambda task: (task.cancelled() or task.exception() is None, pending[task][0].indices[0]))
            for task in ordered:
                segment, epoch = pending.pop(task)
                index = segment.indices[0]
                batch = batches[index]
                target = batch.targets[0]
                try:
                    valid = task.result()
                except Exception as exc:
                    if pause is not None and pause.requested:
                        continue  # Failed/unfinished units are retried on resume.
                    detail = recovery_detail(exc)
                    if configuration_failure(exc):
                        await notify(f"描述模型配置不可用，停止后续请求并改用现有资料（具体错误：{detail}）",
                                     {"code": "profile_configuration_stop", "target_id": target.id, "detail": detail})
                        for other in pending:
                            other.cancel()
                        if pending:
                            await asyncio.gather(*pending, return_exceptions=True)
                        pending.clear()
                        for unfinished in range(len(batches)):
                            if unfinished not in finished:
                                await fallback(unfinished, detail)
                        todo.clear()
                        deferred.clear()
                        break
                    if segment.table is not None:
                        children = todo.split(segment)
                        if children:
                            await notify("本段表级说明未完成，仅将本段拆成两半后补试",
                                         {"code": "profile_segment_split", "table": segment.table,
                                          "segment_objects": len(segment.indices),
                                          "split_sizes": [len(child.indices) for child in children],
                                          "target_ids": [batches[i].targets[0].id for i in segment.indices], "detail": detail})
                        else:
                            todo.extend(segment.indices)
                            await notify("单对象分段未完成，转为原逐项补试",
                                         {"code": "profile_segment_retry", "table": segment.table,
                                          "target_ids": [target.id], "detail": detail})
                        if endpoint_limit is None and congestion_failure(exc):
                            limiter.congested(epoch)
                        continue
                    # llm_select already tried its correction answers. Let other
                    # targets finish before asking for a fresh answer next round.
                    if isinstance(exc, DescriptionSelectionError):
                        delay = 0.0
                        round_attempts[index] = IN_PLACE_ATTEMPTS
                    else:
                        delay = retry_delay(exc, round_attempts[index])
                    if delay is None:
                        # Unknown/local errors have no useful in-place backoff,
                        # but a fresh deferred round may still succeed.
                        delay = 0.0
                        round_attempts[index] = IN_PLACE_ATTEMPTS
                    if endpoint_limit is None and congestion_failure(exc):
                        limiter.congested(epoch)
                    if round_attempts[index] >= IN_PLACE_ATTEMPTS:
                        if deferred_round < len(DEFERRED_RETRY_DELAYS_S):
                            deferred.append(index)
                            await notify(f"{target.label} 本轮未完成，先处理其余说明后再补试（具体错误：{detail}）",
                                         {"code": "profile_deferred", "target_id": target.id, "round": deferred_round,
                                          "attempt": attempts[index], "detail": detail})
                        elif defer_transient and (retry_delay(exc, 1) is not None or congestion_failure(exc)):
                            # Let other completed work reach its checkpoint before
                            # giving the job worker the unresolved request to retry.
                            if retry_error is None:
                                retry_error = exc
                            finished.add(index)
                        else:
                            await fallback(index, detail)
                        continue
                    cooldown_until = max(cooldown_until, clock() + delay)
                    todo.appendleft(index)
                    queued[index] = (clock(), datetime.now(UTC).isoformat())
                    message = f"模型服务本次未完成请求，{delay:g} 秒后重试（{target.label}，第 {attempts[index]} 次请求；具体错误：{detail}）；{request_counts(maximum, window())}"
                    await notify(message, {"code": "model_retry", "attempt": attempts[index],
                                           "delay_s": delay, "detail": detail})
                else:
                    missing = [i for i in segment.indices if batches[i].targets[0].id not in valid]
                    todo.extend(missing)
                    if missing:
                        await notify("表级说明缺少有效对象，缺失对象转为原逐项补试",
                                     {"code": "profile_segment_retry", "table": segment.table,
                                      "target_ids": [batches[i].targets[0].id for i in missing]})
                    if endpoint_limit is None:
                        limiter.success(epoch)
                    for item in segment.indices:
                        if item not in missing:
                            await succeeded(item, epoch)
    finally:
        try:
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        finally:
            workload.__exit__(None, None, None)
    if retry_error is not None:
        raise ProfileDeferred(f"整理表和字段说明失败，仍有请求未完成：{recovery_detail(retry_error)}") from retry_error
    return [batches[index].targets[0].label for index in sorted(fallen_back)]
