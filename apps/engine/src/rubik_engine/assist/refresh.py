"""Source SQL admission for suggestion refresh, independent of knowledge builds."""
from __future__ import annotations

import threading

from rubiksql_hb.database_concurrency import DatabaseConcurrency

from ..knowledge.load_throttle import DedicatedProbe, LoadThrottle, load_probe


class RefreshLimiter:
    def __init__(self, source, spec):
        options = source.get("options") or {}
        maximum = options.get("database_max_concurrency") or 4
        # Environment refresh may change capacity, but must retain this cap.
        self.database_concurrency = DatabaseConcurrency(maximum,
            adaptive=options.get("database_adaptive_concurrency", False), manual_cap=maximum)
        self.stopped = threading.Event()
        self._handles = {}
        self._lock = threading.Lock()
        probe = DedicatedProbe(spec.kind, spec.connection, source["id"]) if load_probe(spec.kind) is not None and options.get("load_throttle", True) else None
        self._load = LoadThrottle(spec.kind, probe, self._check, self._interrupt, self._inflight,
                                  lambda *_: None, ratio=options.get("query_pacing_ratio", 0))
        self._load.start()

    def _check(self):
        if self.stopped.is_set():
            raise RuntimeError("推荐问题生成已停止")

    def _inflight(self):
        with self._lock:
            return sum(h.inflight_count() for h in self._handles.values())

    def _interrupt(self):
        with self._lock:
            hooks = list(self._handles.values())
        for hook in hooks:
            hook.interrupt()

    def register(self, handle):
        from sqlalchemy import event
        from ..hb.database.pause import install_pause
        hook = install_pause(handle.engine, None, self._before_source_statement,
                             kind=handle.kind, build_tag=True)
        def ended(_conn, _cursor, _statement, _params, context, _many):
            if getattr(context, "_rubik_source_interrupted", False):
                raise RuntimeError("源库负载较高，本条推荐问题验证已停止")
            self._load.mark_source_reached()
        event.listen(handle.engine, "after_cursor_execute", ended)
        def remove():
            event.remove(handle.engine, "after_cursor_execute", ended)
            hook()
        remove.interrupt = hook.interrupt
        remove.inflight_count = hook.inflight_count
        with self._lock:
            self._handles[id(handle)] = remove

    def unregister(self, handle):
        with self._lock:
            hook = self._handles.pop(id(handle), None)
        if hook:
            hook()

    def _before_source_statement(self):
        self._check()
        try:
            self._load.before_statement()
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise RuntimeError(str(exc) or "源库暂时不可用") from exc

    def close(self):
        self.stopped.set()
        self._interrupt()
        self._load.stop()
