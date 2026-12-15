"""Request-local diagnostic timings, kept outside model-visible tool results.

The existing thread pools copy ContextVars. They share this accumulator across
the async caller and its workers; each call owns its own accumulator. Nested
stages record exclusive time so a read inside catalog construction is not
counted twice. Async/background work can overlap, so stage sums are not a wall
clock identity.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import asyncio
import threading
import time

_CURRENT = ContextVar("tool_timing", default=None)
_STACK = ContextVar("tool_timing_stack", default=())


class _Timings(dict):
    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()

    def add(self, name, milliseconds):
        with self.lock:
            self[name] = self.get(name, 0.0) + max(0.0, milliseconds)

    def snapshot(self):
        with self.lock:
            return dict(self)


@contextmanager
def collect_tool_timing():
    stages = _Timings()
    token = _CURRENT.set(stages)
    stack_token = _STACK.set(())
    try:
        yield stages
    finally:
        _STACK.reset(stack_token)
        _CURRENT.reset(token)


def record_timing(name: str, milliseconds: float) -> None:
    stages = _CURRENT.get()
    if stages is not None:
        stages.add(name, milliseconds)


@contextmanager
def timing_stage(name: str):
    stages = _CURRENT.get()
    if stages is None:
        yield
        return
    # A thread gets a fresh stage stack rather than sharing mutable frame state
    # with its asynchronous parent. Synchronous nesting subtracts child time.
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    owner = (threading.get_ident(), id(task) if task is not None else None)
    parents = _STACK.get()
    parents = parents if not parents or parents[-1][0] == owner else ()
    frame = [owner, time.perf_counter(), 0.0]
    token = _STACK.set((*parents, frame))
    try:
        yield
    finally:
        elapsed = (time.perf_counter() - frame[1]) * 1000
        _STACK.reset(token)
        stages.add(name, elapsed - frame[2])
        if parents:
            parents[-1][2] += elapsed
