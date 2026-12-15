"""Progress of actual capacity holders, shared across tasks, threads and loops."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import threading
import time


_HELD = ContextVar("held_activity_leases", default=())
_OWNER = ContextVar("activity_owner", default=None)
_PHASE = ContextVar("activity_phase", default=None)


class ActivityOwner:
    def __init__(self):
        self._inactive = threading.Event()
        self.reason = None

    @property
    def active(self):
        return not self._inactive.is_set()

    def deactivate(self, reason="stopped"):
        if not self._inactive.is_set():
            self.reason = reason
            self._inactive.set()


class ActivityResource:
    def __init__(self):
        self._lock = threading.Lock()
        self._last_progress = time.monotonic()
        self._holders = set()

    @property
    def last_progress(self):
        with self._lock:
            return self._last_progress

    def hold(self, phase=None):
        lease = ActivityLease(self, _OWNER.get(), phase or _PHASE.get())
        with self._lock:
            self._holders.add(lease)
        lease.touch()
        return lease

    def blocked_reason(self):
        with self._lock:
            holders = tuple(self._holders)
            if not holders:
                return "尚未获得执行名额"
            if all(not lease.active or (lease.owner is not None and not lease.owner.active) for lease in holders):
                if all(lease.owner is not None and lease.owner.reason == "failed" for lease in holders):
                    return "前面的工作已报错，但还未清理结束"
                return "前面的工作已停止，但还未清理结束"
            if any(lease.phase == "sql" for lease in holders):
                return "前面的查询一直没有结束"
            return "前面的工作仍在占用执行名额"


class ActivityLease:
    def __init__(self, resource, owner, phase):
        self.resource = resource
        self.owner = owner
        self.closed = False
        self.active = True
        self.phase = phase

    def touch(self, phase=None):
        with self.resource._lock:
            if not self.closed and self.active and (self.owner is None or self.owner.active):
                self.resource._last_progress = time.monotonic()
                if phase is not None:
                    self.phase = phase

    def deactivate(self):
        with self.resource._lock:
            self.active = False

    def close(self):
        with self.resource._lock:
            if not self.closed:
                self.closed = True
                self.resource._holders.discard(self)
                # Releasing a real slot permits queued work to advance even if
                # its former owner had already failed.
                self.resource._last_progress = time.monotonic()


@contextmanager
def activity_owner(owner):
    token = _OWNER.set(owner)
    try:
        yield
    finally:
        _OWNER.reset(token)


@contextmanager
def held_lease(lease):
    token = _HELD.set((*_HELD.get(), lease))
    try:
        yield
    finally:
        _HELD.reset(token)


@contextmanager
def hold_resource(resource):
    lease = resource.hold()
    try:
        with held_lease(lease):
            yield
    finally:
        lease.close()


def touch_held_resources(phase=None):
    if phase is not None:
        _PHASE.set(phase)
    for lease in _HELD.get():
        lease.touch(phase)
