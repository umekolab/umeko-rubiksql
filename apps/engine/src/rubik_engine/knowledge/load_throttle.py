"""Build-only, wait-only source load gate. Thresholds are p334 product choices.

Percona supplies the MySQL absolute/relative rules; gh-ost supplies any-signal
throttling, recovery without hysteresis, hibernation, and duration-based pacing.
The latency multipliers and margins below are explicitly chosen by the user.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from statistics import median
import threading
import time

PROBE_INTERVAL_S = 10.0
PROBE_TIMEOUT_S = 10.0
BASELINE_PROBES = 5
RECENT_PROBES = 3
BUSY_MULTIPLIER = 3.0
BUSY_MARGIN_MS = 200.0
CRITICAL_MULTIPLIER = 6.0
CRITICAL_MARGIN_MS = 1000.0
CONSECUTIVE_CHECKS = 3
MYSQL_BUSY_THREADS = 25
MYSQL_CRITICAL_THREADS = 50
MYSQL_RELATIVE_BUSY = 1.2
MYSQL_RELATIVE_CRITICAL = 2.0
CRITICAL_HIBERNATE_S = 60.0
WAIT_REMINDER_S = 300.0
LOAD_RECOVERED = "数据库已恢复空闲，继续接入"
PROBE_RECOVERED = "数据库已恢复连接，继续接入"


class LoadInterrupted(BaseException):
    """Legacy control signal retained for older callers; never raised by load gating.

    Ordinary probe and SQL errors remain Exceptions. This control signal must
    cross existing tolerant statistics/reflection code without recording an
    interrupted observation as a failed-but-complete checkpoint.
    """


class SourceProbeFailed(BaseException):
    """Terminal source failure; bypass tolerant per-table SQL fallbacks."""

    def __init__(self, source_error):
        super().__init__(str(source_error))
        self.source_error = source_error
        self.__cause__ = source_error


@dataclass(frozen=True)
class ProbeReading:
    latency_ms: float = 0.0
    threads_running: int | None = None
    timed_out: bool = False
    # Display text for failures well before the time limit. Transient errors
    # hold the gate; permanent errors are propagated using exception below.
    error: str | None = None
    # Keep the original exception and its chain for classification; the short
    # display text above is deliberately insufficient for that purpose.
    exception: Exception | None = None
    # Distinguish a failed connection attempt from a probe SQL failure after
    # the DBAPI handshake; only the former is an initial connection failure.
    connected: bool = False
    max_connections: int | None = None
    threads_connected: int | None = None


@dataclass(frozen=True)
class LoadDecision:
    level: str
    reason: str
    latency_ms: float | None = None
    baseline_ms: float | None = None
    busy_ms: float | None = None
    critical_ms: float | None = None
    threads_running: int | None = None
    busy_threads: float | None = None
    critical_threads: float | None = None
    probe_error: str | None = None
    detail: str | None = None


def load_probe(kind: str):
    """这种类型的构建期负载探测（连接器声明）；None = 不探测。"""
    from ..hb.database.connectors import CONNECTORS

    connector = CONNECTORS.get(kind)
    return connector.load_probe() if connector is not None else None


class LoadPolicy:
    def __init__(self, kind: str):
        self.kind = kind
        probe = load_probe(kind)
        #: 探测还读服务端在跑的语句数（MySQL Threads_running），按它另设繁忙线
        self.threads = probe is not None and probe.threads_sql is not None
        self.connection_ceiling = probe is not None and probe.connection_ceiling
        self.baseline_ms: float | None = None
        self.recent: deque[float] = deque(maxlen=RECENT_PROBES)
        self.start_threads: int | None = None
        self.busy_threads: float = MYSQL_BUSY_THREADS
        self.critical_threads: float = MYSQL_CRITICAL_THREADS
        self.busy_checks = 0
        self.critical_checks = 0

    def calibration(self):
        return {"baseline_ms": self.baseline_ms, "start_threads": self.start_threads,
                "busy_threads": self.busy_threads, "critical_threads": self.critical_threads}

    def restore(self, calibration):
        self.baseline_ms = calibration.get("baseline_ms")
        self.start_threads = calibration.get("start_threads")
        self.busy_threads = calibration.get("busy_threads") or MYSQL_BUSY_THREADS
        self.critical_threads = calibration.get("critical_threads") or MYSQL_CRITICAL_THREADS

    def set_baseline(self, readings: list[ProbeReading]) -> None:
        self.baseline_ms = median(r.latency_ms for r in readings)
        self.recent.extend(r.latency_ms for r in readings[-RECENT_PROBES:])

    def observe(self, reading: ProbeReading, own_inflight: int = 0, *, record: bool = True) -> LoadDecision:
        baseline = self.baseline_ms
        latency = None
        busy = None if baseline is None else max(BUSY_MULTIPLIER * baseline, baseline + BUSY_MARGIN_MS)
        critical = None if baseline is None else max(CRITICAL_MULTIPLIER * baseline, baseline + CRITICAL_MARGIN_MS)
        level, reasons = "normal", []
        if record:
            # A timeout is an over-line sample, not a missing observation.
            self.recent.append((critical or 0.0) + PROBE_TIMEOUT_S * 1000
                               if reading.timed_out else reading.latency_ms)
        if reading.timed_out:
            level = "critical"
            reasons.append(reading.error or f"探测超时（上限 {PROBE_TIMEOUT_S:g} 秒）")
        else:
            if baseline is not None and len(self.recent) == RECENT_PROBES:
                latency = median(self.recent)
                if latency > critical:
                    level = "critical"
                elif latency > busy:
                    level = "busy"
                if level != "normal":
                    reasons.append(f"探测耗时 {latency:.0f} ms（基线 {baseline:.0f} ms，繁忙线 {busy:.0f} ms，临界线 {critical:.0f} ms）")
        threads = reading.threads_running
        if self.threads and threads is not None:
            threads = max(0, threads - own_inflight)
            if self.start_threads is None:
                self.start_threads = threads
                if threads > MYSQL_BUSY_THREADS:
                    self.busy_threads = threads * MYSQL_RELATIVE_BUSY
                    self.critical_threads = threads * MYSQL_RELATIVE_CRITICAL
            thread_level = "critical" if threads > self.critical_threads else "busy" if threads > self.busy_threads else "normal"
            if thread_level != "normal":
                if thread_level == "critical" or level == "normal":
                    level = thread_level
                reasons.append(f"Threads_running={threads}（已扣除本构建 {own_inflight} 条在途语句，繁忙线 {self.busy_threads:g}，临界线 {self.critical_threads:g}）")
        if record:
            self.busy_checks = self.busy_checks + 1 if level != "normal" else 0
            self.critical_checks = self.critical_checks + 1 if level == "critical" else 0
        level = ("critical" if self.critical_checks >= CONSECUTIVE_CHECKS else
                 "busy" if self.busy_checks >= CONSECUTIVE_CHECKS else "normal")
        if level != "normal":
            reasons.append(f"连续 {self.critical_checks if level == 'critical' else self.busy_checks} 次探测超线（要求 {CONSECUTIVE_CHECKS} 次）")
        return LoadDecision(level, "；".join(reasons), latency, baseline, busy, critical,
                            threads, self.busy_threads if self.threads else None,
                            self.critical_threads if self.threads else None,
                            reading.error if reading.timed_out else None)


class DedicatedProbe:
    """Direct DBAPI connection, never checked out of the statistics pool."""
    def __init__(self, kind: str, connection: dict, source_id: str):
        from ..sources import open_database

        self.spec = load_probe(kind)
        if self.spec is None:
            raise ValueError(f"{kind} 没有构建期负载探测")
        config = self.spec.connection(connection, PROBE_TIMEOUT_S) if self.spec.connection else dict(connection)
        self.kind = kind
        self.handle = open_database(kind, config, timeout_s=PROBE_TIMEOUT_S,
                                    source_key=source_id + "-load-probe", max_connections=1)
        self.connection = None
        self.cursor = None

    def __call__(self) -> ProbeReading:
        attempt = time.monotonic()
        connected = self.connection is not None
        try:
            if self.connection is None:
                # Creator makes a new physical connection even when HB shares
                # an engine with an equivalent config. No pool queue is timed.
                self.connection = self.handle.engine.pool._creator()
                if self.spec.call_timeout:
                    self.connection.call_timeout = int(PROBE_TIMEOUT_S * 1000)
            connected = True
            self.cursor = self.connection.cursor()
            started = time.monotonic()
            self.cursor.execute(self.spec.sql)
            self.cursor.fetchall()
            elapsed = (time.monotonic() - started) * 1000
            threads = None
            maximum = connected_threads = None
            if self.spec.threads_sql:
                self.cursor.execute(self.spec.threads_sql)
                threads = int(self.cursor.fetchone()[1])
                # Optional environment facts do not turn a working p334 probe
                # into a permanent failure for a restricted monitoring role.
                try:
                    self.cursor.execute("SHOW GLOBAL VARIABLES LIKE 'max_connections'")
                    maximum = int(self.cursor.fetchone()[1])
                    self.cursor.execute("SHOW GLOBAL STATUS LIKE 'Threads_connected'")
                    connected_threads = int(self.cursor.fetchone()[1])
                except Exception:
                    pass
            return ProbeReading(elapsed, threads, max_connections=maximum,
                                threads_connected=connected_threads)
        except Exception as exc:
            # Retry transient failures on a fresh physical connection. Keep
            # the full exception so permanent failures can end the build.
            self.close_connection()
            if time.monotonic() - attempt < PROBE_TIMEOUT_S * 0.8:
                # Failed long before the limit: a down source or a rejected
                # statement, not a slow one. Say so instead of "load".
                detail = " ".join(str(exc).split())[:200] or type(exc).__name__
                return ProbeReading(timed_out=True, error=f"{'探测语句出错' if connected else '连不上源库'}：{detail}", exception=exc, connected=connected)
            return ProbeReading(timed_out=True, exception=exc, connected=connected)
        finally:
            if self.cursor is not None:
                try:
                    self.cursor.close()
                except Exception:
                    pass
                self.cursor = None

    def close_connection(self):
        if self.connection is not None:
            try:
                self.connection.close()
            except Exception:
                pass
            self.connection = None

    def cancel(self):
        action = getattr(self.cursor, "cancel", None)
        if callable(action):
            try:
                action()
            except Exception:
                pass

    def close(self):
        self.close_connection()
        self.handle.dispose()


class LoadThrottle:
    """Probe worker plus wait-only statement gate; clock is injectable.

    ``on_state`` records transitions and five-minute reminders. ``on_activity``
    refreshes the current numbers and known-wait heartbeat on every probe.
    """
    def __init__(self, kind, probe, check, interrupt, inflight, on_state, *,
                 ratio=0.0, clock=time.monotonic, interval_s=PROBE_INTERVAL_S,
                 hibernate_s=CRITICAL_HIBERNATE_S, calibration=None,
                 save_calibration=None, hibernate_until_wall=0.0,
                 save_hibernate=None, wall_clock=time.time, on_activity=None,
                 concurrency=None, protect_load=True):
        self.policy = LoadPolicy(kind)
        if calibration:
            self.policy.restore(calibration)
        self.save_calibration, self.save_hibernate = save_calibration, save_hibernate
        self.wall_clock = wall_clock
        self.probe, self.check = probe, check
        self.interrupt, self.inflight, self.on_state = interrupt, inflight, on_state
        self.on_activity = on_activity
        self.concurrency = concurrency
        self.protect_load = protect_load
        if concurrency is not None:
            concurrency.configure_probe(probe is not None and protect_load)
        self.ratio, self.clock = ratio, clock
        self.interval_s, self.hibernate_s = interval_s, hibernate_s
        self.hibernate_until_wall = hibernate_until_wall or 0.0
        self.hibernate_until = clock() + max(0.0, self.hibernate_until_wall - wall_clock()) if hibernate_until_wall else 0.0
        self.decision = LoadDecision("normal", "")
        self.ready = probe is None or not protect_load
        self._environment_unavailable = False
        self.active = True
        self.stopped = threading.Event()
        self.wake = threading.Event()
        self.local = threading.local()
        self.lock = threading.RLock()
        self.thread = None
        self._waiting = False
        self._state_key = None
        self._announced_hibernate_until = 0.0
        self._wait_started = None
        self._last_reminder = None
        self._hold_failed = False
        self._wait_failed = False
        self._hibernate_needs_check = bool(hibernate_until_wall)
        self.failure = None
        # Each Builder (including pause/restart resume) must reach the source
        # anew. Calibration and a saved hibernation deadline are not contact.
        self.source_reached = False

    def mark_source_reached(self):
        with self.lock:
            self.source_reached = True

    def raise_if_failed(self):
        with self.lock:
            if self.failure is not None:
                raise self.failure

    def _read_probe(self):
        from ..hb.database import StepFailure
        from ..jobs.failures import classify
        from ..sources.introspect import IntrospectError
        from ..sources.redact import public_error

        try:
            reading = self.probe()
        except Exception as exc:
            reading = ProbeReading(timed_out=True, error=public_error(exc, max_chars=200), exception=exc)
        if not reading.timed_out:
            self.mark_source_reached()
        if reading.exception is not None:
            secrets = getattr(getattr(self.probe, "handle", None), "secrets", ())
            if isinstance(reading.exception, (IntrospectError, StepFailure)):
                # Introspection passes these structured failures through too.
                source_error = reading.exception
            else:
                source_error = IntrospectError(f"内省失败：{public_error(reading.exception, secrets)}")
                source_error.__cause__ = reading.exception
            failure = classify(source_error, phase="introspect")
            with self.lock:
                terminal = (failure.code in {"source_auth", "source_permission", "source_tls", "source_database"}
                            or (not self.source_reached and not reading.connected))
                if terminal:
                    self.failure = SourceProbeFailed(source_error)
            if terminal:
                self.interrupt()
                self.raise_if_failed()
        return reading

    def _hibernate(self):
        self.hibernate_until = self.clock() + self.hibernate_s
        self.hibernate_until_wall = self.wall_clock() + self.hibernate_s
        if self.save_hibernate:
            self.save_hibernate(self.hibernate_until_wall)
        # Load never cancels a source statement. Only its next statement waits.
        self._hibernate_needs_check = True

    def _hold_message(self, decision):
        self._publish(decision)

    def _numbers(self, decision):
        if decision.probe_error:
            return decision.probe_error
        if decision.latency_ms is not None and decision.baseline_ms is not None:
            return f"这次响应用了 {decision.latency_ms:.0f} 毫秒，平时约 {decision.baseline_ms:.0f} 毫秒"
        if decision.reason.startswith("探测超时"):
            return f"这次测试超过 {PROBE_TIMEOUT_S:g} 秒还没有响应"
        return ""

    def _publish(self, decision):
        detail = decision.reason
        if decision.threads_running is not None:
            detail += f"; Threads_running={decision.threads_running}, busy_threads={decision.busy_threads}, critical_threads={decision.critical_threads}"
        decision = replace(decision, detail=detail)
        now = self.clock()
        hibernating = now < self.hibernate_until
        waiting = decision.level != "normal" or hibernating or self._hibernate_needs_check
        rule = None if not self.policy.threads else (
            "relative" if (self.policy.start_threads or 0) > MYSQL_BUSY_THREADS else "absolute")
        state_key = (decision.level, rule)
        changed = state_key != self._state_key
        numbers = self._numbers(decision)
        suffix = f"（{numbers}）" if numbers else ""
        new_hold = hibernating and self.hibernate_until != self._announced_hibernate_until
        old_hold = self._announced_hibernate_until
        remaining = max(0, self.hibernate_until - now)
        # An expired hold may immediately be renewed. Both boundaries are real
        # events, but intermediate probes only refresh activity and heartbeats.
        if old_hold and now >= old_hold:
            self.on_state(("正在重新测试数据库连接" if self._hold_failed else "等待已结束，正在检查数据库负载") + suffix, decision, waiting)
            self._announced_hibernate_until = 0.0
        if new_hold:
            self._hold_failed = decision.probe_error is not None
        # A hold started by a failed probe is about reachability, not load.
        failed = hibernating and self._hold_failed
        recovered = PROBE_RECOVERED if self._wait_failed else LOAD_RECOVERED
        if failed:
            message = (f"暂时连不上数据库，{remaining:.0f} 秒后再试{suffix}" if decision.probe_error
                       else f"数据库已恢复连接，{remaining:.0f} 秒后继续{suffix}")
        elif hibernating:
            message = f"暂缓发送新查询，等待 {remaining:.0f} 秒后检查{suffix}"
        elif waiting:
            message = f"暂缓发送新查询，等待数据库负载恢复{suffix}"
        elif self._waiting:
            message = recovered
        else:
            message = f"数据库负载已恢复正常{suffix}"
        if new_hold:
            message_start = (f"暂时连不上数据库，{self.hibernate_s:g} 秒后再试（{decision.reason}）" if failed
                             else f"数据库当前很忙，暂缓发送新查询，等待 {self.hibernate_s:g} 秒后检查{suffix}"
                             if decision.level == "critical" else message)
            self.on_state(message_start, decision, True)
            self._announced_hibernate_until = self.hibernate_until
        elif changed and waiting:
            # Critical may become busy/normal while the fixed hold is still in
            # force. Record that state change without releasing the SQL gate.
            level_name = {"normal": "正常", "busy": "繁忙", "critical": "很忙"}[decision.level]
            event_message = (f"数据库当前{level_name}，等待 {remaining:.0f} 秒再继续{suffix}"
                             if hibernating and not failed else message)
            self.on_state(event_message, decision, True)
        elif not waiting and self._waiting:
            self.on_state(recovered, decision, False)
        elif changed and self._state_key is not None and rule != self._state_key[1]:
            self.on_state(f"已调整判断数据库负载的标准{suffix}", decision, False)
        if waiting:
            if self._wait_started is None:
                self._wait_started = self._last_reminder = now
            elif now - self._last_reminder >= WAIT_REMINDER_S:
                elapsed = int((now - self._wait_started) // 60)
                state = ("仍无法连接" if failed and decision.probe_error else
                         "仍繁忙" if decision.level == "busy" and not hibernating else "仍在等待负载恢复")
                self.on_state(f"数据库{state}，已等待 {elapsed} 分钟{suffix}", decision, True)
                self._last_reminder = now
            self._wait_failed = failed
        else:
            self._wait_started = self._last_reminder = None
        if self.on_activity:
            self.on_activity(message, decision, waiting)
        self._waiting = waiting
        self._state_key = state_key

    def poll_once(self):
        if not self.protect_load:
            try:
                reading = self.probe()
            except Exception:
                reading = ProbeReading(timed_out=True)
            with self.lock:
                if not self.stopped.is_set():
                    self._feed_concurrency(self.decision, reading)
            return self.decision
        reading = self._read_probe()
        with self.lock:
            if self.stopped.is_set():
                return self.decision
            decision = self.policy.observe(reading, self.inflight())
            self._feed_concurrency(decision, reading)
            self.decision = decision
            hibernating = self.clock() < self.hibernate_until
            if not hibernating:
                self._hibernate_needs_check = False
            if decision.level == "critical" and not hibernating:
                self._hibernate()
            if hibernating:
                self._hold_message(decision)
            else:
                self._publish(decision)
            return decision

    def _feed_concurrency(self, decision, reading):
        if self.concurrency is None:
            return
        self.concurrency.observe_probe(decision, reading)
        if self.policy.connection_ceiling:
            missing = reading.max_connections is None or reading.threads_connected is None
            if missing and not self._environment_unavailable:
                self.on_state("无法读取 MySQL 的连接余量，当前仅按可用内存和人工上限限制并发；将继续尝试读取连接余量。",
                              replace(decision, detail="connection_ceiling_unavailable=True"), False)
            self._environment_unavailable = missing

    def _monitor(self):
        try:
            if not self.protect_load:
                while not self.stopped.is_set():
                    if self.active:
                        self.poll_once()
                    self.wake.wait(self.interval_s)
                    self.wake.clear()
                return
            baseline = []
            restored = self.policy.baseline_ms is not None
            initial_probes = RECENT_PROBES if restored else BASELINE_PROBES
            while len(baseline) < initial_probes and not self.stopped.is_set():
                reading = self._read_probe()
                with self.lock:
                    if self.stopped.is_set():
                        return
                    decision = self.policy.observe(reading, 0)
                    if self.save_calibration:
                        self.save_calibration(self.policy.calibration())
                    if reading.timed_out:
                        self.decision = decision
                        hibernating = self.clock() < self.hibernate_until
                        if decision.level == "critical" and not hibernating:
                            self._hibernate()
                        if hibernating:
                            self._hold_message(decision)
                        else:
                            self._publish(decision)
                    else:
                        baseline.append(reading)
                if reading.timed_out and self.stopped.wait(self.interval_s):
                    return
            if self.stopped.is_set():
                return
            with self.lock:
                if not restored:
                    self.policy.set_baseline(baseline)
                if self.save_calibration:
                    self.save_calibration(self.policy.calibration())
                self.ready = True
                self.decision = self.policy.observe(baseline[-1], 0, record=False)
                self._feed_concurrency(self.decision, baseline[-1])
                hibernating = self.clock() < self.hibernate_until
                if not hibernating:
                    # These startup probes are fresh too, including a resume
                    # whose saved hold already expired while the build paused.
                    self._hibernate_needs_check = False
                if self.decision.level == "critical" and not hibernating:
                    self._hibernate()
                self.on_state(f"{'沿用本次接入测得的' if restored else '已测得数据库'}正常响应时间 {self.policy.baseline_ms:.0f} 毫秒", replace(self.decision,
                    detail=f"baseline_ms={self.policy.baseline_ms}; 首次 {BASELINE_PROBES} 次探测中位数; Threads_running 启动值 {self.policy.start_threads}; busy_threads={self.policy.busy_threads}; critical_threads={self.policy.critical_threads}"), False)
                if hibernating:
                    self._hold_message(self.decision)
                else:
                    self._publish(self.decision)
            next_probe = self.clock() + self.interval_s
            while not self.stopped.is_set():
                # Continue cheap probes every 10 seconds during the fixed 60s
                # hold. Fresh samples never shorten or renew that hold.
                delay = max(0.0, next_probe - self.clock())
                self.wake.wait(delay)
                self.wake.clear()
                if self.stopped.is_set():
                    return
                # A phase activation wakes this loop to reconsider activity,
                # not to shorten the probe interval. A wake left set during
                # calibration formerly issued an extra immediate fresh probe.
                if self.clock() < next_probe:
                    continue
                if self.active:
                    next_probe = self.clock() + self.interval_s
                    self.poll_once()
                else:
                    next_probe = self.clock() + self.interval_s
        except SourceProbeFailed:
            # The statement gate/build checks deliver the failure on the build
            # thread; an exception confined to this monitor would leave it waiting.
            return
        finally:
            close = getattr(self.probe, "close", None)
            if close:
                close()

    def start(self):
        if self.probe is not None:
            if not self.protect_load:
                self.thread = threading.Thread(target=self._monitor, name="build-source-environment", daemon=True)
                self.thread.start()
                return
            message = ("正在测试数据库的响应速度"
                       if self.policy.baseline_ms is not None else
                       "正在测试数据库的响应速度")
            decision = replace(self.decision, detail=f"probe_count={RECENT_PROBES if self.policy.baseline_ms is not None else BASELINE_PROBES}; probe_timeout_s={PROBE_TIMEOUT_S:g}; baseline_ms={self.policy.baseline_ms}")
            self.on_state(message, decision, True)
            if self.on_activity:
                self.on_activity(message, decision, True)
            self.thread = threading.Thread(target=self._monitor, name="build-source-load", daemon=True)
            self.thread.start()

    def set_active(self, active):
        if self.active != active:
            self.active = active
            if active:
                self.wake.set()

    def wait_before_connection(self, *, pace_until=0.0):
        """Wait for existing load/backoff holds without consuming a SQL slot.

        The main engine's do_connect hook uses this before the driver handshake;
        cursor admission reuses it and acquires its statement permit afterward.
        """
        deadline = pace_until
        while True:
            self.check()
            self.raise_if_failed()
            with self.lock:
                permitted = (self.ready and self.decision.level == "normal"
                             and self.clock() >= self.hibernate_until and not self._hibernate_needs_check)
                remaining = deadline - self.clock()
                if permitted and remaining <= 0:
                    # The fixed deadline may fall between two probes. Announce
                    # actual release here rather than leave a stale wait in UI.
                    if self._waiting:
                        self._publish(self.decision)
                    break
            if self.stopped.wait(min(0.1, remaining) if permitted and remaining > 0 else 0.1):
                self.check()
                from .pause import BuildInterrupted
                raise BuildInterrupted()
        if self.concurrency is not None:
            self.concurrency.wait_backoff(self.check)

    def before_statement(self):
        self.wait_before_connection(pace_until=getattr(self.local, "pace_until", 0.0))
        if self.concurrency is not None:
            self.concurrency.acquire_statement(self.check)
        self.local.started = self.clock()
        self.local.statement_active = True

    def statement_finished(self, duration_s=None, *, error=None):
        duration = max(0.0, self.clock() - getattr(self.local, "started", self.clock())) if duration_s is None else duration_s
        if self.concurrency is not None and getattr(self.local, "statement_active", False):
            self.local.statement_active = False
            self.concurrency.release_statement(max(0.0, duration), error=error)
        self.local.pace_until = self.clock() + self.ratio * max(0.0, duration)
        return self.ratio * max(0.0, duration)

    def statement_failed(self, error):
        return self.statement_finished(error=error)

    def stop(self):
        self.stopped.set()
        self.wake.set()
        cancel = getattr(self.probe, "cancel", None)
        if cancel:
            cancel()
        # User pause while waiting must not drain a slow health probe. Its
        # bounded worker closes the dedicated handle in its own finally block.
        if self.thread:
            self.thread.join(timeout=0.2)
