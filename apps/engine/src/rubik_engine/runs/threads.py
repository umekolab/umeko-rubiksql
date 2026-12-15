"""Worker threads of one run.

Stopping a run must not wait for a query that is still executing, but a thread cannot be interrupted either.
So the run stops waiting at once, and whatever closes the connections waits here until the threads have returned.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from ..concurrency.pools import submit_in_pool


class Threads:
    def __init__(self) -> None:
        self._pending: set[asyncio.Future] = set()
        self._tracked = ContextVar("run_owned_thread_calls", default=None)

    @contextmanager
    def track(self):
        """Collect one tool's worker futures without taking other tools' IO."""
        futures = set()
        token = self._tracked.set(futures)
        try:
            yield futures
        finally:
            self._tracked.reset(token)

    async def run(self, function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        """Run answer-path work, tracked even after the caller is cancelled."""
        return await self._run("tools", function, *args, **kwargs)

    async def run_save(self, function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        """Run cursor saving and result preparation outside the answer-tool pool.

        Cursor work keeps its worker and source admission after publishing the
        preview. Result preparation can proceed while that worker is still saving.
        """
        return await self._run("saves", function, *args, **kwargs)

    async def _run(self, pool: str, function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        future = submit_in_pool(pool, function, *args, **kwargs)
        self._pending.add(future)
        if (tracked := self._tracked.get()) is not None:
            tracked.add(future)
        future.add_done_callback(self._settled)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            lease = getattr(future, "_rubik_activity_lease", None)
            if lease is not None:
                lease.deactivate()
            raise

    def _settled(self, future: asyncio.Future) -> None:
        self._pending.discard(future)
        if not future.cancelled():
            future.exception()  # an abandoned call may fail; nobody is left to report it to

    @property
    def has_pending(self) -> bool:
        return bool(self._pending)

    async def drain(self, futures=None) -> None:
        pending = self._pending if futures is None else futures
        if pending:
            await asyncio.wait(set(pending))

    def cancel_queued(self, futures=None) -> None:
        """Dashboard cancellation can discard work that owns no worker/resources."""
        for future in tuple(self._pending if futures is None else futures):
            if not getattr(future, "_rubik_pool_admitted", False):
                future.cancel()
