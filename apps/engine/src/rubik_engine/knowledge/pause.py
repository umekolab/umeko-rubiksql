"""Cooperative build suspension with a bounded grace period for active work."""
from __future__ import annotations

import threading
import time


class BuildInterrupted(Exception):
    """Keep committed work for a shutdown or a durable user pause."""


class BuildPauseControl:
    def __init__(self, grace_s: float = 60.0) -> None:
        self.grace_s = max(0.0, float(grace_s))
        self._requested_at: float | None = None
        self._lock = threading.Lock()
        self.changed = threading.Event()
        #: Cancel interrupts active source statements at once; a pause first waits its grace.
        self.cancel_requested = False

    def cancel(self) -> None:
        self.cancel_requested = True
        self.changed.set()

    def request(self) -> None:
        with self._lock:
            if self._requested_at is None:
                self._requested_at = time.monotonic()
        self.changed.set()

    @property
    def requested(self) -> bool:
        return self._requested_at is not None

    def remaining_grace(self) -> float:
        requested = self._requested_at
        return self.grace_s if requested is None else max(0.0, self.grace_s - (time.monotonic() - requested))

    def check(self) -> None:
        if self.requested:
            raise BuildInterrupted()


class PausableChatClient:
    """Check every request, including corrections inside a logical selection."""
    def __init__(self, client, check, pause: BuildPauseControl | None):
        self.client, self.check, self.pause = client, check, pause

    def __getattr__(self, name):
        return getattr(self.client, name)

    async def stream(self, *args, **kwargs):
        import asyncio

        self.check()
        chunks = asyncio.Queue(maxsize=1)

        async def produce():
            # ContextVar scopes in the iterator must enter and exit in one task.
            iterator = self.client.stream(*args, **kwargs).__aiter__()
            try:
                async for chunk in iterator:
                    await chunks.put(chunk)
            finally:
                close = getattr(iterator, "aclose", None)
                if close:
                    await close()

        producer = asyncio.create_task(produce())
        try:
            while True:
                if producer.done() and chunks.empty():
                    break
                if self.pause and self.pause.requested and self.pause.remaining_grace() <= 0:
                    raise BuildInterrupted()
                try:
                    chunk = await asyncio.wait_for(chunks.get(), timeout=0.1)
                except TimeoutError:
                    continue
                yield chunk
        finally:
            cancelled_producer = not producer.done()
            if cancelled_producer:
                producer.cancel()
            try:
                await producer
            except asyncio.CancelledError:
                if not cancelled_producer:
                    raise
