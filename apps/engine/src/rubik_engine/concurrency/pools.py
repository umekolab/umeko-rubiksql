"""Separate worker pools; queued callers wait without occupying a worker thread.

Admission is process-wide for each pool, including callers on different loops.
Cancellation returns immediately, but capacity remains held until a running
function returns. Context variables (including request identity) cross threads.
Save work follows caller admission and has no second thread-capacity limit.
"""
from __future__ import annotations

import asyncio
import contextvars
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, Callable

from .activity import ActivityResource, held_lease, touch_held_resources

POOL_NAMES = ("tools", "saves", "python", "builds", "starter", "learning", "reasoning")
_OBSERVER = contextvars.ContextVar("thread_pool_observer", default=None)
_WAIT_OBSERVER = contextvars.ContextVar("thread_pool_wait_observer", default=None)


def resolve_pool_sizes(settings, *, cpu_count=None, available_bytes=None) -> dict[str, int]:
    """Resolve startup sizes; formulas and override semantics are in model-waits-pools.md."""
    cpu = max(1, cpu_count if cpu_count is not None else (os.cpu_count() or 1))
    runs = max(1, int(getattr(settings, "max_concurrent_runs", cpu)))
    processes = max(1, int(getattr(settings, "python_max_processes", runs)))
    python_bytes = max(1, int(getattr(settings, "python_memory_bytes", 2 * 1024**3)))
    if available_bytes is None:
        from ..llm.adaptive import available_memory_bytes
        try:
            available_bytes = available_memory_bytes()
        except (AttributeError, OSError, ValueError):
            available_bytes = 0
    memory_slots = max(1, int(available_bytes) // python_bytes)
    sizes = {"tools": max(cpu, runs), "saves": max(cpu, runs),
             "python": min(cpu, runs, processes, memory_slots), "builds": cpu,
             "starter": min(cpu, runs), "learning": min(cpu, runs), "reasoning": min(cpu, runs)}
    for name in POOL_NAMES:
        override = getattr(settings, "pool_" + name + "_workers", None)
        if override is not None:
            if isinstance(override, bool) or not isinstance(override, int) or override < 1:
                raise ValueError("pool worker count must be a positive integer or None")
            sizes[name] = override
    return sizes


class _DemandExecutor(ThreadPoolExecutor):
    """Cached save threads grow to submitted demand; callers own admission.

    Updating the standard executor's worker bound avoids a second queue below
    DatabaseConcurrency. Idle workers are reused and close on normal shutdown.
    The initial size is a floor, not eagerly started threads or an upper cap.
    """
    def __init__(self, workers, **kwargs):
        super().__init__(max_workers=workers, **kwargs)
        self._demand_lock = threading.RLock()
        self._submitted = 0

    def submit(self, fn, /, *args, **kwargs):
        with self._demand_lock:
            self._submitted += 1
            self._max_workers = max(self._max_workers, self._submitted)
            try:
                future = super().submit(fn, *args, **kwargs)
            except BaseException:
                self._submitted -= 1
                raise
            future.add_done_callback(self._completed)
            return future

    def _completed(self, future):
        with self._demand_lock:
            self._submitted -= 1


class _Pool:
    def __init__(self, name: str, workers: int):
        self.bounded = name != "saves"
        if self.bounded:
            self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rubik-" + name)
        else:
            self.executor = _DemandExecutor(workers, thread_name_prefix="rubik-" + name)
        self.workers = workers
        self.active = 0
        self.waiters = deque()
        self.lock = threading.Lock()
        self.activity = ActivityResource()

    async def acquire(self):
        loop = asyncio.get_running_loop()
        with self.lock:
            if not self.bounded or self.active < self.workers:
                self.active += 1
                return
            ready = loop.create_future()
            self.waiters.append((loop, ready))
        try:
            observer = _WAIT_OBSERVER.get()
            if observer is not None:
                observer(True, self.activity)
            await ready
        except asyncio.CancelledError:
            # If the permit was delivered before task cancellation, return it.
            # Otherwise release() skips the cancelled waiter, or _grant does.
            if ready.done() and not ready.cancelled():
                self.release()
            raise
        finally:
            if observer is not None:
                observer(False, self.activity)

    def _grant(self, ready):
        if ready.done():
            self.release()
        else:
            ready.set_result(None)

    def release(self):
        with self.lock:
            while self.waiters:
                loop, ready = self.waiters.popleft()
                if ready.done():
                    continue
                try:
                    loop.call_soon_threadsafe(self._grant, ready)
                except RuntimeError:  # the caller's loop was closed
                    continue
                return
            self.active -= 1


_POOLS: dict[str, _Pool] = {}
_SIZES: dict[str, int] = {}
_LOCK = threading.Lock()


def configure_pools(settings) -> None:
    """Apply environment-derived sizes/overrides before a pool first starts."""
    sizes = resolve_pool_sizes(settings)
    with _LOCK:
        for name, workers in sizes.items():
            existing = _POOLS.get(name)
            if existing is not None and existing.workers != workers:
                raise RuntimeError(f"{name} pool has already started; restart to resize")
        _SIZES.update(sizes)


@contextmanager
def pool_observation(callback):
    """Route queue observations to an existing background-job fact recorder."""
    token = _OBSERVER.set(callback)
    try:
        yield
    finally:
        _OBSERVER.reset(token)


@contextmanager
def pool_wait_observation(callback):
    """Expose actual admission waits while retaining the existing queue facts."""
    token = _WAIT_OBSERVER.set(callback)
    try:
        yield
    finally:
        _WAIT_OBSERVER.reset(token)


def _observe(name, started, ended, seconds):
    payload = dict(category="waiting", operation="thread_pool_queue", pool=name,
                   started=started, ended=ended, seconds=max(0.0, seconds),
                   queue_seconds=max(0.0, seconds))
    try:
        from ..hb.tool_timing import record_timing
        record_timing("thread_pool_wait", max(0.0, seconds) * 1000)
        callback = _OBSERVER.get()
        if callback is not None:
            callback(payload)
        else:
            from ..runs.facts import CURRENT
            facts = CURRENT.get()
            if facts is not None:
                facts.record("span", **payload)
            else:
                from ..llm.request_facts import emit_scoped_fact
                emit_scoped_fact("fact.span", payload)
    except Exception:
        pass  # Observation must not change the task result.


async def run_in_pool(name: str, function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Run sync work with context, independent workers and caller cancellation."""
    if name not in POOL_NAMES:
        raise ValueError(f"unknown thread pool: {name}")
    with _LOCK:
        if name not in _POOLS:
            if not _SIZES:
                _SIZES.update(resolve_pool_sizes(None))
            _POOLS[name] = _Pool(name, _SIZES[name])
        pool = _POOLS[name]
    started, queued = time.time(), time.perf_counter()
    await pool.acquire()
    operation = getattr(function, "__name__", "")
    phase = "sql" if operation in {"run_sql", "run_sql_base", "submit_final_sql", "exec_sql", "exec_session", "execute_external_probe"} else None
    lease = pool.activity.hold(phase)
    with held_lease(lease):
        context = contextvars.copy_context()
    task = asyncio.current_task()
    if task is not None:
        task._rubik_pool_admitted = True
        task._rubik_activity_lease = lease

    def invoke():
        _observe(name, started, time.time(), time.perf_counter()-queued)
        return function(*args, **kwargs)

    try:
        future = pool.executor.submit(context.run, invoke)
    except BaseException:
        lease.close()
        pool.release()
        raise
    def completed(_future):
        if not _future.cancelled():
            context.run(touch_held_resources)
        lease.close()
        pool.release()
    future.add_done_callback(completed)
    try:
        return await asyncio.wrap_future(future)
    except asyncio.CancelledError:
        lease.deactivate()
        raise


def submit_in_pool(name: str, function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> asyncio.Task:
    """Create a trackable task; callers can shield it until resource cleanup."""
    task = asyncio.create_task(run_in_pool(name, function, *args, **kwargs))
    task._rubik_pool_admitted = False
    return task


async def finish_pool_task(task):
    """Do not detach owned storage IO when its caller is repeatedly canceled."""
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                pass
        task.result()
        raise


async def save_in_pool(function, /, *args, **kwargs):
    """Await one complete storage callback before releasing its caller's state."""
    from ..llm.waits import local_model_wait
    with local_model_wait():
        return await finish_pool_task(submit_in_pool("saves", function, *args, **kwargs))
