"""Run-local event batching and pinned public-knowledge provenance lookup."""
from __future__ import annotations

import asyncio
from collections import deque
import sys
from typing import Any

from ..concurrency.pools import finish_pool_task as finish_storage, pool_observation, run_in_pool
from ..llm.adaptive import available_memory_bytes, measured_footprint_bytes
from ..llm.waits import local_model_wait
from ..storage.db import Database, loads
from ..storage.events import EventLog


class PublicKnowledgeProvenance:
    """Read changes once for each source/version used by this run."""

    def __init__(self, db: Database):
        self.db = db
        self._changes: dict[tuple[str, int], dict[str, list[tuple[Any, Any, str]]]] = {}

    @staticmethod
    def _target_key(target):
        # The old lookup compared parsed target dictionaries exactly.
        import json
        return json.dumps(target, sort_keys=True, ensure_ascii=False)

    def annotate(self, payload: dict[str, Any], knowledge: dict[str, int]) -> dict[str, Any]:
        if payload.get("personal"):
            return payload
        source_id = payload.get("source_id")
        version = knowledge.get(source_id, -1)
        key = (source_id, version)
        if key not in self._changes:
            targets = {}
            for change in self.db.query("SELECT target,after_text,created_at,candidate_version FROM public_knowledge_changes WHERE source_id=? AND state='applied' ORDER BY revision DESC", (source_id,)):
                candidate = change["candidate_version"]
                if candidate is None or candidate > version:
                    continue
                target = loads(change["target"], {})
                after = change["after_text"]
                try:
                    rule_after = loads(after, {}).get("desc")
                except (ValueError, AttributeError):
                    rule_after = None
                targets.setdefault(self._target_key(target), []).append((after, rule_after, change["created_at"]))
            self._changes[key] = targets
        target = {"kind": "rule", "title": payload["ref"]} if payload.get("kind") == "rule" and payload.get("ref") else {
            "kind": "column" if payload.get("column") else "table", "table": payload.get("table"),
            **({"column": payload["column"]} if payload.get("column") else {})}
        for after, rule_after, created_at in self._changes[key].get(self._target_key(target), ()):
            if payload.get("kind") == "rule":
                after = rule_after
            if after == payload.get("content"):
                return {**payload, "source": "公共", "added_at": created_at}
        return payload


def event_buffer_bytes(settings):
    """Share available memory across admitted runs, within the configured frame budget."""
    available = available_memory_bytes()
    runs = max(1, int(getattr(settings, "max_concurrent_runs", 1)))
    configured = max(1, int(getattr(settings, "frame_max_bytes", available)))
    return max(1, min(configured, available // runs))


class BufferedEventEmitter:
    """Batch fragments at 75 ms; every other event flushes them first.

    Runs on the owning asyncio loop. close() cancels the timer and flushes;
    offload mode serializes each batch in the existing saves pool and requires
    drain() before its owner releases storage. No independent writer is kept.
    Timer write failures are retained and raised by the next emit/close.
    """

    STREAM_TYPES = frozenset({"text.delta", "reasoning.delta", "tool.delta"})

    def __init__(self, events: EventLog, run_id: str, *, interval_s: float = .075, offload=False, annotate=None, buffer_bytes=None):
        self.events, self.run_id = events, run_id
        self.interval_s = interval_s
        self._pending = []
        self._timer: asyncio.TimerHandle | None = None
        self._error: Exception | None = None
        self._closed = False
        self._offload, self._annotate = offload, annotate
        self._tail: asyncio.Task | None = None
        self._loop = asyncio.get_running_loop() if offload else None
        self.buffer_limit_bytes = max(1, int(buffer_bytes if buffer_bytes is not None else available_memory_bytes())) if offload else 0
        self._writes = deque()
        self._saving_bytes = self._pending_bytes = 0

    @property
    def retained_bytes(self):
        task = self._tail
        overhead = measured_footprint_bytes(task, task.get_coro(), task.get_coro().cr_frame) if task is not None and not task.done() else 0
        overhead += max(0, sys.getsizeof(self._pending) - sys.getsizeof([]))
        overhead += max(0, sys.getsizeof(self._writes) - sys.getsizeof(deque()))
        return self._saving_bytes + self._pending_bytes + overhead

    async def wait_capacity(self):
        """The stream producer awaits this after each event, before reading another chunk.

        A single event may exceed the budget; it is saved whole before production
        resumes. No text, reasoning or tool-argument fragment is dropped/split.
        """
        if self._offload and self.retained_bytes >= self.buffer_limit_bytes:
            await self.flush_async()

    def _on_loop(self, callback, *args):
        if self._loop is None:
            return True
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if current is self._loop:
            return True
        self._loop.call_soon_threadsafe(callback, *args)
        return False

    def defer(self, function, *args) -> None:
        """Serialize this run's synchronous storage callbacks in the existing pool."""
        if not self._on_loop(self.defer, function, *args):
            return
        self._raise_error()
        charge = measured_footprint_bytes((function, args, 0))
        self._writes.append((function, args, charge))
        self._saving_bytes += charge
        if self._tail is not None and not self._tail.done():
            return

        async def save():
            while self._writes:
                callback, values, size = self._writes.popleft()
                try:
                    # Recording an event write's own queue wait would create
                    # another event write. Other question IO stays observed.
                    with pool_observation(lambda _: None):
                        await run_in_pool("saves", callback, *values)
                finally:
                    self._saving_bytes -= size

        self._tail = asyncio.create_task(save())

    def _persist(self, records, single):
        if self._annotate is not None:
            records[:] = [(kind, self._annotate(kind, payload), extra) for kind, payload, extra in records]
        if single:
            kind, payload, extra = records[0]
            self.events.append(self.run_id, kind, payload, **extra)
        else:
            self.events.append_many(self.run_id, records)

    def _append(self, records, *, single=False):
        if self._offload:
            self.defer(self._persist, records, single)
        else:
            self._persist(records, single)

    async def drain(self):
        """Finish every submitted batch, including after repeated cancellation."""
        self.close()
        if self._tail is not None:
            with local_model_wait():
                await finish_storage(self._tail)

    async def flush_async(self):
        """Keep non-stream event publication ahead of the next question stage."""
        self.flush()
        if self._tail is not None:
            with local_model_wait():
                await finish_storage(self._tail)

    def emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if not self._on_loop(self.emit, event_type, dict(payload)):
            return
        if self._closed:
            raise RuntimeError("Event emitter is closed")
        self._raise_error()
        if event_type not in self.STREAM_TYPES:
            self.flush()
            self._append([(event_type, dict(payload), {})], single=True)
            return
        record = (event_type, dict(payload), {})
        self._pending.append(record)
        self._pending_bytes += measured_footprint_bytes(record)
        if self._timer is None:
            self._timer = asyncio.get_running_loop().call_later(self.interval_s, self._timed_flush)

    def _raise_error(self):
        if self._tail is not None and self._tail.done():
            self._tail.result()
        if self._error is not None:
            raise self._error

    def _timed_flush(self):
        self._timer = None
        try:
            self.flush()
        except Exception as exc:
            self._error = exc

    def flush(self) -> None:
        self._raise_error()
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._pending:
            # Async mode transfers ownership to the ordered storage task;
            # sync mode clears only after commit and publication succeed.
            records, size = self._pending, self._pending_bytes
            self._pending, self._pending_bytes = [], 0
            try:
                self._append(records)
            except BaseException:
                self._pending, self._pending_bytes = records, size
                raise

    def close(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self.flush()
        self._closed = True
