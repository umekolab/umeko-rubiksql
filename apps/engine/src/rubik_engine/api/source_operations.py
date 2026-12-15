"""Expose the latest safe Elasticsearch recovery event for source setup requests."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import re
from threading import Lock
from time import monotonic
from uuid import UUID

from fastapi import Request

from ..errors import Conflict, NotFound
from ..hb.database.elasticsearch.client import es_progress


_OPERATION_HEADER = "x-rubik-source-operation"
_OWNER_HEADER = "x-rubik-source-operation-owner"
_OWNER = re.compile(r"[A-Za-z0-9_.:@-]{1,128}")
_EVENT_STATES = {"request_retry": "retrying", "request_recovered": "recovered"}
_FINISHED_RETENTION_SECONDS = 120


def _key(operation: str, owner: str) -> tuple[str, UUID] | None:
    if not _OWNER.fullmatch(owner):
        return None
    try:
        return owner, UUID(operation)
    except ValueError:
        return None


@dataclass
class _Progress:
    state: str = "waiting"
    message: str = "正在等待查询服务返回 Elasticsearch 检查结果。"
    attempt: int | None = None
    finished_at: float | None = None


class SourceOperations:
    """Process-local polling state, scoped to the authenticated Web user."""

    def __init__(self):
        self._lock = Lock()
        self._items: dict[tuple[str, UUID], _Progress] = {}

    def _prune(self, now: float) -> None:
        expired = [key for key, item in self._items.items() if
                   item.finished_at is not None and now - item.finished_at >= _FINISHED_RETENTION_SECONDS]
        for key in expired:
            del self._items[key]

    @contextmanager
    def track(self, key: tuple[str, UUID]):
        item = _Progress()
        with self._lock:
            self._prune(monotonic())
            previous = self._items.get(key)
            if previous is not None and previous.finished_at is None:
                raise Conflict("此 Elasticsearch 操作编号已在使用")
            self._items[key] = item

        def report(event: dict) -> None:
            state = _EVENT_STATES.get(event.get("event"))
            message = event.get("message")
            if state and isinstance(message, str):
                with self._lock:
                    if item.finished_at is None:
                        item.state = state
                        item.message = message
                        item.attempt = event.get("attempt")

        try:
            with es_progress(report):
                yield
        finally:
            with self._lock:
                item.state = "finished"
                item.message = "查询服务已结束本次操作，正在接收结果。"
                item.finished_at = monotonic()

    def read(self, operation: str, owner: str) -> dict:
        key = _key(operation, owner)
        with self._lock:
            self._prune(monotonic())
            item = self._items.get(key) if key else None
            if item is None:
                raise NotFound("Elasticsearch 操作进度暂不可用")
            return {"state": item.state, "message": item.message, "attempt": item.attempt}


def track_source_operation(request: Request):
    key = _key(request.headers.get(_OPERATION_HEADER, ""), request.headers.get(_OWNER_HEADER, ""))
    return request.app.state.source_operations.track(key) if key else nullcontext()


def read_source_operation(request: Request, operation: str) -> dict:
    return request.app.state.source_operations.read(operation, request.headers.get(_OWNER_HEADER, ""))
