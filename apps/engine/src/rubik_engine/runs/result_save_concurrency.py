"""Shared adaptive source admission for cursor drains and fallback CSV reruns.

Foreground execution and preview fetching happen before this context is entered.
Local admission and consumer waits do not consume the cursor's fetch budget.
Driver/server statement and transport constraints remain in force independently.
CSV reruns enter before opening their independent query connection.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import threading
from time import monotonic
from typing import Any, Hashable

from rubiksql_hb.database_concurrency import DatabaseConcurrency, memory_ceiling
from ..hb.tool_timing import timing_stage


@dataclass
class _SaveConcurrency:
    controller: DatabaseConcurrency
    demand: int = 0
    lock: Any = field(default_factory=threading.RLock)

    def register(self) -> None:
        with self.lock:
            self.demand += 1
            self.controller.demand(self.demand)

    def unregister(self) -> None:
        with self.lock:
            self.demand -= 1
            self.controller.demand(self.demand)


_registry: dict[tuple[str, str, Hashable], _SaveConcurrency] = {}
_registry_lock = threading.Lock()


def _entry(source, permission_key: Hashable) -> _SaveConcurrency:
    # The caller supplies the actual owner/permission identity, not a digest.
    key = (source.id, source.kind, permission_key)
    with _registry_lock:
        entry = _registry.get(key)
        if entry is None:
            controller = DatabaseConcurrency(memory_ceiling(), adaptive=True,
                                             kind=source.kind, clock=monotonic)
            controller.configure_probe(False)
            entry = _registry[key] = _SaveConcurrency(controller)
        return entry


@contextmanager
def background_save_slot(source, permission_key: Hashable, cancelled):
    """Own one source admission until EOF/error or completion of a CSV rerun.

    Original-cursor drains enter after publishing preview; fallback CSV reruns
    enter before opening a connection. Both paths share this registry and key.

    ``permission_key`` must include the owner and authorized relation scope.
    ``cancelled`` accepts either a predicate or a threading.Event. This context
    must be entered and exited on the same cursor worker thread, as required by
    DatabaseConcurrency's existing statement ownership API.
    """
    def check() -> None:
        stopped = cancelled() if callable(cancelled) else cancelled.is_set()
        if stopped:
            raise RuntimeError("SQL result save cancelled")

    check()
    entry = _entry(source, permission_key)
    entry.register()
    acquired = False
    failure = None
    started = 0.0
    try:
        with timing_stage("background_source_slot_wait"):
            entry.controller.acquire_statement(check)
        acquired = True
        started = monotonic()
        yield
    except BaseException as exc:
        failure = exc
        raise
    finally:
        try:
            if acquired:
                entry.controller.release_statement(max(0.0, monotonic() - started), error=failure)
        finally:
            entry.unregister()
