"""Adaptive source controller implementation; public API is database_concurrency."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from statistics import median
import threading
import time

from .database_concurrency import (
    LATENCY_TOLERANCE, STABLE_OBSERVATIONS,
    congested, es_rejected, memory_ceiling,
)

_UNOBSERVED = object()


class DatabaseConcurrency:
    def __init__(self, maximum, *, adaptive=False, kind=None, manual_cap=None,
                 on_change=lambda before, after, reason: None, clock=time.monotonic):
        self._validate(maximum)
        if manual_cap is not None:
            self._validate(manual_cap)
        self.maximum = min(maximum, manual_cap) if manual_cap is not None else maximum
        self._memory_maximum, self.manual_cap = maximum, manual_cap
        # Missing monitoring facts are not evidence for an invented one-slot
        # ceiling. The load gate warns and keeps trying to read the environment.
        self._mysql_maximum = None
        self.adaptive, self.kind, self.on_change, self.clock = adaptive, kind, on_change, clock
        self.current = min(2, self.maximum) if adaptive else self.maximum
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._local = threading.local()
        self._epoch = self._demand = self._inflight = 0
        self._baselines, self._samples = {}, {}
        self._stable_windows = {}
        self._stable_probes = 0
        self._probe_required = kind not in (None, "elasticsearch")
        self._probe_stable = not self._probe_required
        self._level = "normal"
        self._busy_episode = False
        self._backoff_until = 0.0
        self._rejections = 0
        self._last_environment_refresh = clock()

    def configure_probe(self, required):
        with self._condition:
            self._probe_required = bool(required)
            self._probe_stable = not required
            self._stable_probes = 0

    @staticmethod
    def _group_key(group):
        # measure() receives (table identity, operation, dtype). A table usually
        # has only one aggregate; compare the same operation/type across tables
        # so a source can actually collect a window and recover after throttling.
        return tuple(group[1:]) if isinstance(group, tuple) and len(group) >= 2 else group

    @staticmethod
    def _validate(value):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("database concurrency must be a positive integer")

    def demand(self, count):
        with self._lock:
            self._demand = count

    def _change(self, after, reason):
        before = self.current
        self.current = max(1, min(self.maximum, after))
        self._epoch += 1
        self._samples.clear()
        self._stable_windows.clear()
        self._stable_probes = 0
        self._condition.notify_all()
        if before != self.current:
            self.on_change(before, self.current, reason)

    def set_maximum(self, maximum):
        """Update a measured memory ceiling; preserve optional other ceilings."""
        self._validate(maximum)
        with self._condition:
            self._memory_maximum = maximum
            caps = [maximum]
            if self.manual_cap is not None:
                caps.append(self.manual_cap)
            if self._mysql_maximum is not None:
                caps.append(self._mysql_maximum)
            self.maximum = min(caps)
            if self.current > self.maximum or not self.adaptive:
                self._change(self.maximum, "环境可用内存或连接余量改变")
            self._condition.notify_all()
        return self.maximum

    def refresh_environment(self, *, max_connections=_UNOBSERVED, threads_connected=_UNOBSERVED,
                            available_memory_bytes=None):
        with self._condition:
            self._last_environment_refresh = self.clock()
            if max_connections is not _UNOBSERVED or threads_connected is not _UNOBSERVED:
                known = (max_connections is not _UNOBSERVED and threads_connected is not _UNOBSERVED
                         and max_connections is not None and threads_connected is not None)
                self._mysql_maximum = (max(1, (int(max_connections) - int(threads_connected)) // 10)
                                       if known else None)
            maximum = self.set_maximum(memory_ceiling(available_memory_bytes))
            return maximum

    def observe_probe(self, decision, reading=None):
        """One real p334 observation; no additional probe or cancellation."""
        self.refresh_environment(
            max_connections=getattr(reading, "max_connections", None),
            threads_connected=getattr(reading, "threads_connected", None))
        if not self.adaptive or not self._probe_required:
            return
        with self._condition:
            self._level = decision.level
            if decision.level != "normal":
                if not self._busy_episode:
                    self._change(self.current // 2, "数据库负载繁忙，减少并发")
                self._busy_episode = True
                self._probe_stable = False
                self._stable_probes = 0
                self._condition.notify_all()
                return
            self._busy_episode = False
            # Use p334's existing normal/recovery envelope. load-r1's baseline
            # was 0ms with ordinary 0–187ms jitter; a separate 5ms gate kept
            # rejecting readings that p334 consistently classified as normal.
            normal_limit = decision.busy_ms
            latency = getattr(reading, "latency_ms", None)
            if latency is None:
                latency = decision.latency_ms
            stable = (normal_limit is not None and latency is not None
                      and not getattr(reading, "timed_out", False)
                      and latency <= normal_limit)
            self._probe_stable = stable
            self._stable_probes = self._stable_probes + 1 if stable else 0
            self._maybe_grow()
            self._condition.notify_all()

    def _maybe_grow(self):
        if (not self.adaptive or self.current >= self.maximum or self._demand < self.current
                or not self._probe_stable or self._level != "normal"
                or self.clock() < self._backoff_until):
            return
        if self._probe_required and self._stable_probes < STABLE_OBSERVATIONS:
            return
        if not self._stable_windows:
            return
        if not all(self._stable_windows.values()):
            return
        self._change(self.current + 1, "探测接近基线且同类语句耗时稳定，增加一条并发")

    def acquire_statement(self, check=lambda: None):
        check()
        if self.statement_active():
            self._local.statement_depth += 1
            return
        while True:
            check()
            with self._condition:
                if (self._level == "normal" and self._inflight < self.current
                        and self.clock() >= self._backoff_until):
                    self._inflight += 1
                    self._local.statement_epoch = self._epoch
                    self._local.statement_active = True
                    self._local.statement_depth = 1
                    return
                self._condition.wait(0.1)

    def statement_active(self):
        return getattr(self._local, "statement_active", False)

    def release_statement(self, seconds, error=None):
        if not self.statement_active():
            return
        if self._local.statement_depth > 1:
            self._local.statement_depth -= 1
            return
        with self._condition:
            self._inflight = max(0, self._inflight - 1)
            self._local.statement_active = False
            self._local.measured_statement = True
            self._condition.notify_all()
        self.observe(getattr(self._local, "group", "statement"), seconds,
                     epoch=getattr(self._local, "statement_epoch", None), error=error)

    @contextmanager
    def measure(self, group):
        previous = getattr(self._local, "group", None)
        self._local.group, self._local.measured_statement, self._local.failed = group, False, False
        started, epoch = self.clock(), self._epoch
        try:
            yield
        except Exception as error:
            if not self._local.measured_statement and not self._local.failed:
                self.observe(group, self.clock() - started, epoch=epoch, error=error)
            raise
        else:
            if not self._local.measured_statement and not self._local.failed:
                self.observe(group, self.clock() - started, epoch=epoch)
        finally:
            self._local.group = previous

    def failed(self, error):
        self._local.failed = True
        self.observe(None, 0, error=error)

    def observe(self, group, seconds, *, epoch=None, error=None):
        now = self.clock()
        if now - self._last_environment_refresh >= 10:
            self._last_environment_refresh = now
            self.refresh_environment()
        group = self._group_key(group)
        with self._condition:
            if not self.adaptive or (epoch is not None and epoch != self._epoch):
                return
            if error is not None:
                if es_rejected(error):
                    self.report_rejection(error)
                elif congested(error) and self._claim_congestion(error):
                    self._change(self.current // 2, "查询超时或资源受限，减少并发")
                    if not self._probe_required:
                        self._backoff_until = max(self._backoff_until, self.clock() + max(0.0, seconds))
                return
            if self._demand < self.current:
                return
            seconds = max(float(seconds), 0.000001)
            values = self._samples.setdefault(group, deque(maxlen=STABLE_OBSERVATIONS))
            values.append(seconds)
            if len(values) < STABLE_OBSERVATIONS:
                return
            # Compare disjoint complete windows, then advance the reference.
            # The after-r2 run had stable later queries but could never recover
            # against a permanent first-sample baseline. Advancing only after
            # comparison still detects a continuing rise on every next window.
            latency = median(values)
            baseline = self._baselines.get(group, latency)
            stable = latency <= baseline * LATENCY_TOLERANCE
            self._baselines[group] = latency
            values.clear()
            self._stable_windows[group] = stable
            if not stable:
                if not self._probe_required:
                    self._change(self.current // 2, "同类语句耗时上升，减少并发并等待")
                    # No external probe exists here. Wait one observed slow
                    # window median before admitting more work; use the shared
                    # monotonic deadline checked by both SQL and HTTP callers.
                    self._backoff_until = max(self._backoff_until, self.clock() + latency)
                # With a live load probe, own latency only gates growth. p334
                # busy/critical remains authoritative for halving and waiting.
            else:
                # ES metadata/probe latency can govern capacity, but only a
                # confirmed data read ends its search-rejection history.
                if self.kind != "elasticsearch":
                    self._rejections = 0
                self._maybe_grow()

    @staticmethod
    def _claim_congestion(error):
        chain = []
        while error is not None and all(error is not seen for seen in chain):
            chain.append(error)
            error = getattr(error, "orig", None) or error.__cause__ or error.__context__
        if any(getattr(item, "_rubik_congestion_reported", False) for item in chain):
            return False
        for item in chain:
            item._rubik_congestion_reported = True
        return True

    def observe_http(self, seconds, error=None, group="es:http"):
        self.observe(group, seconds, error=error)

    def confirm_es_search_success(self):
        """A decoded successful data request ends the old rejection streak.

        Keep any cooldown already started by another in-flight request, and
        leave capacity recovery to the existing stable observation windows.
        """
        with self._condition:
            self._rejections = 0

    def backoff_remaining(self):
        with self._condition:
            return max(0.0, self._backoff_until - self.clock())

    def report_rejection(self, error):
        if not es_rejected(error):
            return False
        return self._report_rejection(error)

    def report_load_rejection(self, error):
        """The ES caller has confirmed typed or counter-based load evidence."""
        return self._report_rejection(error)

    def report_possible_load(self, error):
        """Conservatively limit an opaque failure without inventing rejection history."""
        with self._condition:
            if self._claim_congestion(error):
                self._change(self.current // 2, "ES 服务端失败原因未确认，保守限制并发")

    def _report_rejection(self, error):
        if getattr(error, "_rubik_rejection_reported", False):
            return True
        error._rubik_rejection_reported = True
        with self._condition:
            # All refusals during one backoff belong to one busy episode.
            if self.clock() >= self._backoff_until:
                self._change(self.current // 2, "Elasticsearch 拒绝请求，减少并发并等待")
                self._rejections += 1
                delay = min(30.0, 2.0 ** min(5, self._rejections - 1))
                self._backoff_until = self.clock() + delay
            self._condition.notify_all()
        return True

    def wait_backoff(self, check=lambda: None, deadline=None):
        while True:
            check()
            with self._condition:
                remaining = self._backoff_until - self.clock()
                if remaining <= 0:
                    return
                if deadline is not None and self.clock() + remaining >= deadline:
                    raise TimeoutError("Elasticsearch rejection retry deadline reached")
                self._condition.wait(min(0.1, remaining))
