"""Passive build facts. Observers cannot change an operation's outcome."""
from __future__ import annotations

import time
from contextlib import contextmanager
from functools import wraps

from ..ids import new_id
from ..storage.db import now_iso
from ..concurrency.pools import save_in_pool


def emit(observer, build_phase, kind, **data):
    try:
        callback = getattr(observer, "fact", None)
        if callback is not None:
            callback(build_phase, kind, data)
    except Exception:
        # Facts must never convert successful product work into failure.
        pass


@contextmanager
def span(observer, phase, key, category, *, table=None, **data):
    identity, started_at, started = new_id(), now_iso(), time.monotonic()
    base = dict(id=identity, key=key, category=category, table=table, started_at=started_at, **data)
    emit(observer, phase, "fact.span", **base, status="running", ended_at=None, seconds=None)
    try:
        yield
    except BaseException as exc:
        emit(observer, phase, "fact.span", **base, status="failed", ended_at=now_iso(),
             seconds=time.monotonic() - started, error=type(exc).__name__)
        raise
    else:
        emit(observer, phase, "fact.span", **base, status="done", ended_at=now_iso(), seconds=time.monotonic() - started)


def operation(key, category):
    def decorate(function):
        @wraps(function)
        async def measured(self, *args, **kwargs):
            phase = self.phase if function.__name__ == "_prepare_sampling" else function.__name__.lstrip("_")
            timing = span(self.observer, phase, key, category)
            await save_in_pool(timing.__enter__)
            try:
                result = await function(self, *args, **kwargs)
            except BaseException as exc:
                await save_in_pool(timing.__exit__, type(exc), exc, exc.__traceback__)
                raise
            else:
                await save_in_pool(timing.__exit__, None, None, None)
                return result
        return measured
    return decorate
