"""Process-wide adaptive admission for physical model HTTP attempts.

The same normalized endpoint/model shares state across clients, threads and event
loops. New endpoints start at sixteen slots. Each healthy sample adds one slot
until the first confirmed congestion event. Non-streamed requests thereafter add
one slot per clean completion window; streamed chat uses throughput probes.
Two transient failures within one window (or a 429 with a retry hint) halve it.
Streamed chat also measures aggregate useful character delivery: a throughput
plateau leaves startup, drains admission, and probes for later capacity growth.
Request duration is not capacity evidence. There is no automatic fixed ceiling.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
import ctypes
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import math
import os
import sys
import threading
import time
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit

from .waits import background_pause_max_s, current_request_class, foreground_share, remaining_s


_REQUEST_TIMEOUTS: ContextVar[tuple[asyncio.Timeout, ...]] = ContextVar("model_request_timeouts", default=())

# BBR-inspired startup/drain/probe, adapted to application output rather than
# network packets. These gains/round counts are algorithm constants, not limits.
_RATE_GROWTH = 1.25
_RATE_PLATEAU_ROUNDS = 3
_RATE_MIN_ROUND_SECONDS = 1.0
_RATE_CRUISE_ROUNDS = 4
_RATE_PROBE_GAIN = 1.25
_RATE_PROBE_KEEP_GAIN = 1.05


async def request_with_timeout(awaitable, timeout: float | None, *, total=False):
    """Use content-stall semantics unless a caller explicitly requests a total.

    ``timeout`` bounds content silence, with the configured stall setting as an
    upper bound; active generation can exceed it until the absolute cap. ``total``
    preserves explicit auxiliary-operation wall deadlines. Leases can identify
    our own cancellation before asyncio translates it to TimeoutError, while
    user/shutdown cancellation remains neutral admission feedback.
    """
    scope = request_timeout_scope(timeout) if total else request_progress_scope(timeout)
    async with scope:
        return await awaitable


@asynccontextmanager
async def request_progress_scope(stall_s=None):
    """Share content progress through client/transport wrappers, without polling."""
    from .waits import CallProgressTracker, _PROGRESS, current_progress, note_model_request
    inherited = current_progress()
    # Child tasks (parallel format probes) require their own timer: an asyncio
    # Timeout always cancels the task in which its context was entered.
    if inherited is not None and inherited.owner is asyncio.current_task():
        yield inherited
        return
    tracker = CallProgressTracker(stall_s, parent=inherited)
    tracker.owner = asyncio.current_task()
    failed = False
    token = _PROGRESS.set(tracker)
    note_model_request(True)
    try:
        async with asyncio.timeout(None) as scope:
            tracker.scope = scope
            tracker.reschedule()
            scopes = _REQUEST_TIMEOUTS.set((*_REQUEST_TIMEOUTS.get(), scope))
            try:
                yield tracker
            finally:
                _REQUEST_TIMEOUTS.reset(scopes)
    except BaseException:
        failed = True
        if tracker.scope is not None and tracker.scope.expired():
            tracker.report_timeout()
        raise
    finally:
        tracker.finish(failed)
        _PROGRESS.reset(token)
        note_model_request(False)


@asynccontextmanager
async def request_timeout_scope(timeout):
    """Expose our own deadline while cancellation releases an HTTP lease."""
    async with asyncio.timeout(timeout) as scope:
        token = _REQUEST_TIMEOUTS.set((*_REQUEST_TIMEOUTS.get(), scope))
        try:
            yield
        finally:
            _REQUEST_TIMEOUTS.reset(token)


def endpoint_key(base_url: str, model: str) -> tuple[str, str]:
    parts = urlsplit(base_url.strip())
    # Credentials and query strings are deliberately excluded from keys/logs.
    host = (parts.hostname or "").lower()
    if ":" in host:
        host = f"[{host}]"
    port = parts.port
    if port and not ((parts.scheme.lower() == "https" and port == 443) or
                     (parts.scheme.lower() == "http" and port == 80)):
        host += f":{port}"
    normalized = urlunsplit((parts.scheme.lower(), host, parts.path.rstrip("/"), "", ""))
    return normalized, model.strip()


def available_memory_bytes() -> int:
    """Return physical AND commit headroom on Windows; actual free pages elsewhere."""
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in (
                    "total_physical", "available_physical", "total_pagefile",
                    "available_pagefile", "total_virtual", "available_virtual", "extended")]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed")
        return min(status.available_physical, status.available_pagefile, status.available_virtual)
    return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))


def measured_footprint_bytes(*objects: Any) -> int:
    """Measure retained Python allocations, including supplied transport buffers.

    Callers pass request/response objects AND encoded buffers while they exist.
    Shared references are counted once. This is an allocation observation, not an
    assumed bytes-per-token constant or a claim to measure allocator/SDK overhead.
    """
    seen: set[int] = set()

    def size(value: Any) -> int:
        identity = id(value)
        if identity in seen:
            return 0
        seen.add(identity)
        result = sys.getsizeof(value)
        if isinstance(value, dict):
            result += sum(size(k) + size(v) for k, v in value.items())
        elif isinstance(value, (list, tuple, set, frozenset)):
            result += sum(size(v) for v in value)
        return result
    return max(1, sum(size(value) for value in objects))


def _positive_cap(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("model concurrency cap must be a positive integer")
    return value


def _environment_cap(key: tuple[str, str]) -> int | None:
    raw = os.environ.get("RUBIK_MODEL_CONCURRENCY_CAPS", "").strip()
    if not raw:
        return None
    caps = json.loads(raw)
    if not isinstance(caps, dict):
        raise ValueError("RUBIK_MODEL_CONCURRENCY_CAPS must be a JSON object")
    value = caps.get(f"{key[0]}|{key[1]}", caps.get(key[1]))
    return _positive_cap(value)


def _retry_seconds(headers: Mapping[str, Any] | None, body: Any = None) -> float:
    values = {str(k).lower(): v for k, v in (headers or {}).items()}
    delays: list[float] = []
    for name, scale in (("retry-after", 1), ("retry-after-ms", .001), ("x-ms-retry-after-ms", .001)):
        value = values.get(name)
        if value is None:
            continue
        try:
            delays.append(float(value) * scale)
        except (TypeError, ValueError):
            if name == "retry-after":
                try:
                    date = parsedate_to_datetime(str(value))
                    if date.tzinfo is None:
                        date = date.replace(tzinfo=timezone.utc)
                    delays.append((date - datetime.now(timezone.utc)).total_seconds())
                except (TypeError, ValueError, OverflowError):
                    pass
    if isinstance(body, dict):
        for candidate in (body, body.get("error")):
            if isinstance(candidate, dict):
                for name, scale in (("retry_after", 1), ("retry_after_seconds", 1), ("retry_after_ms", .001)):
                    try:
                        delays.append(float(candidate[name]) * scale)
                    except (KeyError, TypeError, ValueError):
                        pass
    return max((v for v in delays if math.isfinite(v)), default=0.0, ) if delays else 0.0


def _error_chain(error: BaseException | None):
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        yield error
        error = getattr(error, "__cause__", None) or getattr(error, "__context__", None)


def _transient_reason(error: BaseException | None) -> str | None:
    for candidate in _error_chain(error):
        status = getattr(candidate, "status_code", None)
        if status is None:
            status = getattr(getattr(candidate, "response", None), "status_code", None)
        if isinstance(status, int) and (status == 429 or 500 <= status <= 599):
            return f"http_{status}"
        if isinstance(candidate, (TimeoutError, ConnectionError)) or any(
            marker in type(candidate).__name__.lower()
            for marker in ("timeout", "connectionerror", "connecterror", "readerror", "remoteprotocolerror")):
            return type(candidate).__name__
    return None


def _transient(error: BaseException | None) -> bool:
    return _transient_reason(error) is not None


class RequestLease:
    """Record serialized request + response bytes without retaining their content."""
    def __init__(self, limiter: EndpointLimiter, footprint_bytes: int):
        self.limiter = limiter
        self.request_bytes = max(1, int(footprint_bytes))
        self.response_bytes = 0
        self.observed_footprint = self.request_bytes
        self.generation = limiter._backoff_generation
        self.headers: Mapping[str, Any] | None = None
        self.body: Any = None
        self.started = time.monotonic()
        self.stream_sampled = False
        self.stream_started = False
        self.request_class = current_request_class()

    def observe_stream_data(self, output_chars: int = 0) -> None:
        """Credit first data once; count every useful delta without retaining it."""
        self.limiter._stream_data(self)
        if output_chars > 0:
            self.limiter._stream_output(self, output_chars)

    def observe_response(self, response_bytes: int = 0, *, headers: Mapping[str, Any] | None = None,
                         body: Any = None, footprint_bytes: int = 0) -> None:
        self.response_bytes = max(self.response_bytes, int(response_bytes))
        self.headers = headers
        self.body = body
        self.observed_footprint = max(self.observed_footprint, int(footprint_bytes))


class EndpointLimiter:
    def __init__(self, key: tuple[str, str], *, max_concurrency: int | None = None,
                 kind: str = "chat"):
        self.key = key
        self.max_concurrency = _positive_cap(max_concurrency)
        self._window = 16
        self._active = 0
        self._background_active = 0
        self._builds = 0
        self._footprint = 1
        self._cooldown_until = 0.0
        self._latencies: list[float] = []
        self._window_failures = 0
        self._window_failure_reasons: list[str] = []
        self._window_completed = 0
        self._completion_window = 0
        self._slow_start = True
        self._growth_samples = 0
        self._request_timeout_failures = 0
        self._kinds = {kind}
        self._last_backoff: dict[str, Any] | None = None
        self._last_good = 16
        self._epoch = 0
        self._backoff_generation = 0
        self._condition = threading.Condition(threading.RLock())
        self._async_waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self._reset_rate_model()

    def _reset_rate_model(self) -> None:
        self._rate_enabled = False
        self._rate_state = "startup" if self._slow_start else "cruise"
        self._rate_min_first_data = math.inf
        self._rate_round_started: float | None = None
        self._rate_chars = 0
        self._rate_total_chars = 0
        self._rate_peak_active = 0
        self._rate_peak_capacity = 0
        self._rate_demand = False
        self._rate_clean = True
        self._rate_rounds = 0
        self._rate_last_round: dict[str, Any] | None = None
        self._rate_baseline = 0.0
        self._rate_level = self._window
        self._startup_budget = 2 * self._window
        self._rate_growth_pending = 0
        self._rate_plateau_rounds = 0
        self._rate_cruise_rounds = 0
        self._rate_probe_ready = False
        self._rate_probe_started = 0.0
        self._rate_probe_count = 0
        self._rate_saturation_count = 0

    def _effective(self, footprint: int = 1) -> int:
        # Serialized input+output high water is measured per endpoint, with current
        # input considered before admission. No assumed token/response-size ceiling.
        memory_slots = max(0, available_memory_bytes() // max(1, footprint, self._footprint))
        return min(self._window, memory_slots, self.max_concurrency or self._window)

    @property
    def current(self) -> int:
        with self._condition:
            return self._effective()

    @property
    def recommended_batch_size(self) -> int:
        return max(1, self.current)

    def snapshot(self) -> dict[str, Any]:
        with self._condition:
            return {"current": self._effective(), "window": self._window, "active": self._active,
                    "background_active": self._background_active,
                    "foreground_reserved_share": foreground_share(),
                    "last_good": self._last_good, "footprint_bytes": self._footprint,
                    "cooldown_seconds": max(0.0, self._cooldown_until - time.monotonic()),
                    "max_concurrency": self.max_concurrency, "epoch": self._epoch,
                    "slow_start": self._slow_start, "kinds": sorted(self._kinds),
                    "growth_samples": self._growth_samples,
                    "request_timeout_failures": self._request_timeout_failures,
                    "rate_state": self._rate_state, "rate_enabled": self._rate_enabled,
                    "rate_rounds": self._rate_rounds,
                    "rate_last_round": dict(self._rate_last_round) if self._rate_last_round else None,
                    "rate_chars_per_second": self._rate_baseline, "rate_level": self._rate_level,
                    "useful_output_chars": self._rate_total_chars,
                    "startup_budget": self._startup_budget,
                    "saturation_count": self._rate_saturation_count, "probe_count": self._rate_probe_count,
                    "window_completed": self._window_completed,
                    "completion_window": self._completion_window,
                    "window_successes": len(self._latencies), "window_failures": self._window_failures,
                    "backoff_count": self._backoff_generation,
                    "last_backoff": dict(self._last_backoff) if self._last_backoff else None}

    @contextmanager
    def build(self):
        """Start a workload at its last demonstrated window when endpoint is idle.

        Overlapping builds and standalone in-flight HTTP attempts retain their
        live controller state. New build admission never resets another workload.
        """
        with self._condition:
            if self._builds == 0 and self._active == 0:
                self._window = self._last_good
                self._latencies.clear()
                self._growth_samples = 0
                self._window_completed = self._window_failures = 0
                self._completion_window += 1
                self._window_failure_reasons.clear()
                self._reset_rate_model()
            self._builds += 1
        try:
            yield self
        finally:
            with self._condition:
                self._builds -= 1
                self._wake()

    def _try_acquire(self, footprint: int) -> bool:
        effective = self._effective(footprint)
        background = current_request_class() == "background"
        # Reserve a proportion of the learned window for interactive work. A
        # one-slot endpoint still permits background progress; there is no new
        # absolute concurrency cap or replacement for the learned controller.
        background_slots = max(1, effective - math.ceil(effective * foreground_share()))
        if ((background and (time.monotonic() < self._cooldown_until or
                             self._background_active >= background_slots)) or
                self._active >= effective):
            if self._active >= effective or (background and self._background_active >= background_slots):
                self._rate_demand = True
            return False
        self._active += 1
        if background:
            self._background_active += 1
        return True

    def _wake(self) -> None:
        self._condition.notify_all()
        for loop, event in self._async_waiters:
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:  # An owning loop may close after cancellation.
                pass

    def _finish(self, lease: RequestLease, error: BaseException | None) -> None:
        request_timed_out = isinstance(error, asyncio.CancelledError) and any(
            scope.expired() for scope in _REQUEST_TIMEOUTS.get())
        if request_timed_out:
            error = TimeoutError("product model request deadline exceeded")
        elapsed = max(0.000001, time.monotonic() - lease.started)
        delay = max(0.0, _retry_seconds(lease.headers, lease.body))
        for candidate in _error_chain(error):
            response = getattr(candidate, "response", None)
            delay = max(delay, _retry_seconds(getattr(response, "headers", None), getattr(candidate, "body", None)))
        with self._condition:
            if request_timed_out:
                self._request_timeout_failures += 1
            self._active -= 1
            if lease.request_class == "background":
                self._background_active -= 1
            self._footprint = max(self._footprint, lease.observed_footprint,
                                  lease.request_bytes + lease.response_bytes)
            if delay:
                self._cooldown_until = max(self._cooldown_until, time.monotonic() + min(delay, background_pause_max_s()))
            current_generation = lease.generation == self._backoff_generation
            failure_reason = _transient_reason(error)
            transient = failure_reason is not None
            rate_limit_hint = delay > 0 and any(
                getattr(candidate, "status_code", None) == 429 or
                getattr(getattr(candidate, "response", None), "status_code", None) == 429
                for candidate in _error_chain(error))
            if current_generation and (transient or error is None):
                self._window_completed += 1
                if transient:
                    self._rate_clean = False
                    self._rate_growth_pending = 0
                    self._window_failures += 1
                    self._window_failure_reasons.append(failure_reason)
                    self._growth_samples = 0
                else:
                    self._latencies.append(elapsed)
            clean_sample = self._window_failures == 0
            if current_generation and (rate_limit_hint or self._window_failures >= 2):
                previous_window = self._window
                self._window = max(1, self._window // 2)
                self._last_good = min(self._last_good, self._window)
                self._last_backoff = {
                    "cause": "429_retry_after" if rate_limit_hint else "repeated_transient_failure",
                    "error_type": type(error).__name__,
                    "window_before": previous_window, "window_after": self._window,
                    "window_completed": self._window_completed,
                    "completion_window": self._completion_window,
                    "window_failures": self._window_failures,
                    "failure_reasons": list(self._window_failure_reasons),
                    "window_successes": len(self._latencies),
                    "slow_start_before": self._slow_start, "slow_start_after": False,
                    "retry_after_seconds": delay, "generation": self._backoff_generation + 1,
                }
                self._slow_start = False
                self._growth_samples = 0
                self._latencies.clear()
                self._window_completed = self._window_failures = 0
                self._completion_window += 1
                self._window_failure_reasons.clear()
                self._epoch += 1
                self._backoff_generation += 1
                # Also prepare this state before the first useful stream output:
                # a later stream must never restore a pre-failure admission level.
                self._rate_level = self._window
                self._rate_baseline = 0.0
                self._rate_state = "drain"
                self._rate_cruise_rounds = 0
                self._rate_round_started = None
                if transient and not delay:
                    self._cooldown_until = max(self._cooldown_until, time.monotonic() + min(elapsed, background_pause_max_s()))
            elif current_generation and self._window_completed >= self._window:
                # Only a full error-free window can grow. An isolated failure
                # expires with its completion window; it never accumulates
                # against another unrelated failure in a later window.
                if self._window_failures == 0 and not self._slow_start and not self._rate_enabled:
                    self._last_good = max(1, self._effective())
                    self._window += 1
                    self._epoch += 1
                self._latencies.clear()
                self._growth_samples = 0
                self._window_completed = self._window_failures = 0
                self._completion_window += 1
                self._window_failure_reasons.clear()
            if (current_generation and error is None and clean_sample and
                    self._slow_start and not lease.stream_sampled):
                self._healthy_sample()
            self._wake()

    def _healthy_sample(self, *, streamed: bool = False) -> None:
        # Failure accounting remains completion-based. No growth through a dirty
        # completion window, and no second credit when an early-sampled stream ends.
        if self._window_failures:
            return
        if streamed and self._rate_enabled and self._window >= self._startup_budget:
            self._rate_growth_pending += 1
            return
        self._growth_samples += 1
        self._last_good = max(1, self._effective())
        self._window += 1
        self._epoch += 1

    def _stream_data(self, lease: RequestLease) -> None:
        with self._condition:
            if not lease.stream_started:
                lease.stream_started = True
                self._rate_min_first_data = min(self._rate_min_first_data,
                                                max(0.000001, time.monotonic() - lease.started))
                if (self._rate_state == "probe" and not self._rate_probe_ready and
                        lease.started >= self._rate_probe_started and
                        lease.generation == self._backoff_generation):
                    self._rate_probe_ready = True
                    # Give the raised level a full measurement round after its
                    # first new stream actually starts returning useful data.
                    self._rate_round_started = time.monotonic()
                    self._rate_chars = 0
                    self._rate_peak_active = self._active
                    self._rate_peak_capacity = self._rate_capacity_level()
            if (lease.stream_sampled or not self._slow_start or
                    lease.generation != self._backoff_generation):
                return
            lease.stream_sampled = True
            self._healthy_sample(streamed=True)
            self._wake()

    def _rate_set_window(self, level: int, *, remember: bool = True) -> None:
        self._window = max(1, level)
        if remember:
            self._last_good = self._window
        self._epoch += 1
        self._wake()

    def _rate_capacity_level(self) -> int:
        # Pure background load deliberately leaves the foreground share unused.
        # Convert its observed occupancy back to the controller's total window,
        # so drain does not reserve that same share a second time.
        if self._active and self._active == self._background_active and self._window > 1:
            return max(self._active, min(self._window, math.ceil(self._active / (1 - foreground_share()))))
        return self._active

    def _stream_output(self, lease: RequestLease, output_chars: int) -> None:
        """Aggregate delivery over first-data-time rounds, across all live streams.

        No timer thread, retained chunks, completed-request latency, or fixed
        concurrency bound. A shrinking window only blocks future admissions.
        """
        with self._condition:
            self._rate_enabled = True
            now = time.monotonic()
            if self._rate_round_started is None:
                self._rate_round_started = now
                self._rate_chars = 0
                self._rate_peak_active = self._active
                self._rate_peak_capacity = self._rate_capacity_level()
                self._rate_clean = self._window_failures == 0
            self._rate_chars += output_chars
            self._rate_total_chars += output_chars
            self._rate_peak_active = max(self._rate_peak_active, self._active)
            self._rate_peak_capacity = max(self._rate_peak_capacity, self._rate_capacity_level())
            self._rate_clean = self._rate_clean and self._window_failures == 0
            duration = now - self._rate_round_started
            round_seconds = max(_RATE_MIN_ROUND_SECONDS, self._rate_min_first_data)
            if duration < round_seconds:
                return
            rate = self._rate_chars / duration
            # A bounded producer (the description scheduler) holds its remaining
            # work upstream instead of creating acquire waiters. A full admission
            # window is therefore also evidence that this round was limit-bound.
            demand = (self._rate_demand or bool(self._async_waiters) or
                      self._rate_peak_active >= self._window)
            eligible = demand and self._rate_clean
            self._rate_rounds += 1
            self._rate_last_round = {
                "round": self._rate_rounds, "chars_per_second": rate,
                "seconds": duration, "peak_active": self._rate_peak_active,
                "eligible": eligible, "state": self._rate_state,
                "app_limited": not demand, "failed": not self._rate_clean,
                "window": self._window,
            }
            if self._rate_state == "startup" and eligible:
                if self._rate_baseline == 0 or rate >= self._rate_baseline * _RATE_GROWTH:
                    self._rate_baseline = rate
                    self._rate_level = max(1, self._rate_peak_capacity)
                    self._rate_plateau_rounds = 0
                    self._startup_budget = max(self._startup_budget, 2 * self._rate_level)
                    credit = min(self._rate_growth_pending, self._startup_budget - self._window)
                    if credit > 0:
                        self._rate_growth_pending -= credit
                        self._rate_set_window(self._window + credit)
                else:
                    self._rate_plateau_rounds += 1
                    if self._rate_plateau_rounds >= _RATE_PLATEAU_ROUNDS:
                        self._slow_start = False
                        self._rate_saturation_count += 1
                        self._rate_state = "drain"
                        self._rate_growth_pending = 0
                        self._rate_set_window(self._rate_level)
            elif self._rate_state == "drain":
                if self._active <= self._window:
                    self._rate_state = "cruise"
                    self._rate_cruise_rounds = 0
                    self._rate_baseline = rate
            elif self._rate_state == "cruise" and eligible:
                self._rate_baseline = rate
                self._rate_cruise_rounds += 1
                if self._rate_cruise_rounds >= _RATE_CRUISE_ROUNDS:
                    self._rate_level = self._window
                    self._rate_state = "probe"
                    self._rate_probe_ready = False
                    self._rate_probe_started = now
                    self._rate_probe_count += 1
                    self._rate_set_window(max(self._window + 1, math.ceil(self._window * _RATE_PROBE_GAIN)),
                                          remember=False)
            elif self._rate_state == "probe" and self._rate_probe_ready and eligible:
                if rate >= self._rate_baseline * _RATE_PROBE_KEEP_GAIN:
                    self._rate_level = self._window
                    self._last_good = self._window
                    self._rate_baseline = rate
                    self._rate_state = "cruise"
                    self._rate_cruise_rounds = 0
                else:
                    self._rate_state = "drain"
                    self._rate_set_window(self._rate_level)
            self._rate_round_started = now
            self._rate_chars = 0
            self._rate_peak_active = self._active
            self._rate_peak_capacity = self._rate_capacity_level()
            self._rate_demand = False
            self._rate_clean = self._window_failures == 0

    @contextmanager
    def request_sync(self, *, footprint_bytes: int = 1):
        deadline = time.monotonic() + remaining_s()
        with self._condition:
            if time.monotonic() >= deadline:
                raise TimeoutError("model admission slot deadline exceeded")
            while not self._try_acquire(footprint_bytes):
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("model admission slot deadline exceeded")
                self._condition.wait(timeout=min(left, max(.001, min(.1, self._cooldown_until - time.monotonic()))
                                                if self._cooldown_until > time.monotonic() else .1))
            lease = RequestLease(self, footprint_bytes)
        error = None
        try:
            yield lease
        except BaseException as exc:
            error = exc
            raise
        finally:
            self._finish(lease, error)

    @asynccontextmanager
    async def request(self, *, footprint_bytes: int = 1):
        deadline = time.monotonic() + remaining_s()
        event = asyncio.Event()
        waiter = (asyncio.get_running_loop(), event)
        with self._condition:
            self._async_waiters.add(waiter)
        try:
            while True:
                with self._condition:
                    event.clear()
                    if time.monotonic() >= deadline:
                        raise TimeoutError("model admission slot deadline exceeded")
                    if self._try_acquire(footprint_bytes):
                        lease = RequestLease(self, footprint_bytes)
                        break
                    delay = max(.001, min(.1, self._cooldown_until - time.monotonic())) if self._cooldown_until > time.monotonic() else .1
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise TimeoutError("model admission slot deadline exceeded")
                    delay = min(delay, left)
                try:
                    await asyncio.wait_for(event.wait(), timeout=delay)
                except asyncio.TimeoutError:
                    pass
        finally:
            with self._condition:
                self._async_waiters.discard(waiter)
        error = None
        try:
            yield lease
        except BaseException as exc:
            error = exc
            raise
        finally:
            self._finish(lease, error)


_registry_lock = threading.Lock()
_registry: dict[tuple[str, str], EndpointLimiter] = {}


def get_limiter(base_url: str, model: str, *, max_concurrency: int | None = None,
                kind: str = "chat") -> EndpointLimiter:
    """Reuse learned state for this endpoint; explicit/admin caps remain optional."""
    key = endpoint_key(base_url, model)
    if kind not in {"chat", "embedding"}:
        raise ValueError("model request kind must be chat or embedding")
    cap = _positive_cap(max_concurrency) if max_concurrency is not None else _environment_cap(key)
    with _registry_lock:
        limiter = _registry.get(key)
        if limiter is None:
            limiter = _registry[key] = EndpointLimiter(key, max_concurrency=cap, kind=kind)
        elif cap != limiter.max_concurrency:
            with limiter._condition:
                limiter.max_concurrency = cap
                limiter._wake()
        with limiter._condition:
            limiter._kinds.add(kind)
        return limiter
