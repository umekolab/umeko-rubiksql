"""Request ownership and finite model waits, shared by all model call sites.

Environment values are read on use so an admin override does not require
rebuilding cached clients. Context variables follow asyncio tasks and explicitly
copied thread contexts without mutating shared model configuration.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import asyncio
import logging
import math
import os
import time

_CLASS = ContextVar("model_request_class", default="foreground")
_DEADLINE = ContextVar("model_request_deadline", default=None)
_PROGRESS = ContextVar("model_content_progress", default=None)
_STEP = ContextVar("model_step_no_progress", default=None)
_MODEL_WAIT_POLICY = ContextVar("model_wait_policy", default=None)
_REASONING_MODEL_WAIT = ContextVar("reasoning_model_wait", default=None)
logger = logging.getLogger(__name__)


def _seconds(name, default, *, zero=False):
    try:
        value = float(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = default
    return value if math.isfinite(value) and (value >= 0 if zero else value > 0) else default


def request_total_s():
    """Legacy finite physical total, retained for synchronous embeddings only.

    Chat uses RUBIK_MODEL_STALL_S and RUBIK_MODEL_ABSOLUTE_CAP_S. The old
    RUBIK_MODEL_REQUEST_TOTAL_S/STEP_TOTAL_S do not alias those chat settings.
    """
    return _seconds("RUBIK_MODEL_REQUEST_TOTAL_S", 180.0)


def step_total_s():
    """Compatibility name; old wall-total environment variable is retired."""
    return _seconds("RUBIK_MODEL_STEP_NO_PROGRESS_S", 360.0)


def model_stall_s():
    return _seconds("RUBIK_MODEL_STALL_S", 180.0)


def dashboard_first_header_s():
    if _MODEL_WAIT_POLICY.get() is not None:
        return _seconds("RUBIK_MODEL_FIRST_HEADER_S", 30.0)
    return None


def chat_first_header_s():
    return _REASONING_MODEL_WAIT.get() or dashboard_first_header_s()


@contextmanager
def reasoning_model_wait():
    """Bound silent explanation attempts using the existing first-header limit."""
    seconds = min(model_stall_s(), _seconds("RUBIK_MODEL_FIRST_HEADER_S", 30.0))
    token = _REASONING_MODEL_WAIT.set(seconds)
    try:
        yield
    finally:
        _REASONING_MODEL_WAIT.reset(token)


def absolute_cap_s():
    return _seconds("RUBIK_MODEL_ABSOLUTE_CAP_S", 1800.0)


def aux_total_s():
    return _seconds("RUBIK_MODEL_AUX_TOTAL_S", 120.0)


class StepNoProgressBudget:
    """Cumulative model waiting across attempts, excluding active generation.

    Charge admission/connect/initial response wait, failed trailing silence,
    and explicit retry sleeps. Do not turn this into a step wall-clock timer.
    """
    def __init__(self, total_s=None):
        self.total_s = step_total_s() if total_s is None else total_s
        self.charged_s = 0.0
        self._calls = set()

    def __enter__(self):
        self._token = _STEP.set(self)
        return self

    def __exit__(self, *args):
        _STEP.reset(self._token)

    def remaining_s(self):
        now = time.monotonic()
        pending = sum(max(0.0, now - call.started) for call in self._calls if call.first is None)
        return max(0.0, self.total_s - self.charged_s - pending)

    def expired(self):
        return self.remaining_s() <= 0

    def check(self):
        if self.expired():
            raise TimeoutError("model step cumulative no-progress budget exceeded")

    async def sleep(self, delay):
        self.check()
        started = time.monotonic()
        left = self.remaining_s()
        # Same-task fallback retries can be inside the call tracker already.
        # Its initial wait will debit this interval when content arrives or the
        # call fails. Explicitly charging again would count the same wait twice.
        included = any(call.first is None for call in self._calls)
        try:
            # Windows timers can wake before monotonic reaches the requested
            # deadline. Continue the same timed sleep instead of admitting an
            # extra retry with a few milliseconds left in the budget.
            # Compare the same elapsed duration that finally debits. Adding a
            # short interval to a large clock value can round the deadline down.
            duration = min(max(0, delay), left)
            while (remaining := duration - (time.monotonic() - started)) > 0:
                await asyncio.sleep(remaining)
        finally:
            if not included:
                self.charged_s += max(0, time.monotonic() - started)
        if delay >= left:
            # This branch consumed the remaining allowance. Float rounding in
            # the measured elapsed interval must not leave an already timed-out
            # budget looking available to its next caller.
            self.charged_s = max(self.charged_s, self.total_s)
            raise TimeoutError("model step cumulative no-progress budget exceeded")


class CallProgressTracker:
    """One logical model call; content callbacks reschedule one asyncio timer."""
    def __init__(self, stall_s=None, *, parent=None):
        policy = _MODEL_WAIT_POLICY.get()
        self.stall_s = policy[0] if policy is not None else (model_stall_s() if stall_s is None else min(model_stall_s(), stall_s))
        if (reasoning_limit := _REASONING_MODEL_WAIT.get()) is not None:
            self.stall_s = min(self.stall_s, reasoning_limit)
        self.cap_s = None if policy is not None else absolute_cap_s()
        self.started = self.last = time.monotonic()
        self.first = None
        self.local_wait_started = None
        self.local_wait_s = 0.0
        self.scope = None
        self.timeout_kind = None
        self.parent = parent
        self.budget = _STEP.get() if parent is None else None
        if self.budget is not None:
            self.budget.check()
            self.budget._calls.add(self)

    def remaining_s(self):
        now = time.monotonic()
        limits = [(self.cap_s - (now - self.started), "absolute_cap")] if self.cap_s is not None else []
        if self.local_wait_started is None:
            limits.append((self.stall_s - (now - self.last - self.local_wait_s), "content_stall"))
        if self.first is None and self.budget is not None:
            limits.append((self.budget.remaining_s(), "step_no_progress"))
        if not limits:
            return math.inf
        left, self.timeout_kind = min(limits)
        return max(0.0, left)

    def reschedule(self):
        if self.scope is not None and not self.scope.expired():
            self.scope.reschedule(asyncio.get_running_loop().time() + self.remaining_s())

    def content(self):
        now = time.monotonic()
        if self.first is None:
            self.first = now
            if self.budget is not None:
                self.budget.charged_s += max(0, now - self.started)
        self.last = now
        self.local_wait_s = 0.0
        if self.local_wait_started is not None:
            self.local_wait_started = now
        self.reschedule()
        if self.parent is not None:
            self.parent.content()

    def finish(self, failed=False):
        if self.budget is not None:
            self.budget._calls.discard(self)
            if self.first is None:
                self.budget.charged_s += max(0, time.monotonic() - self.started)
            elif failed:
                self.budget.charged_s += max(0, time.monotonic() - self.last - self.local_wait_s)

    def report_timeout(self):
        from .request_facts import emit_scoped_fact
        data = dict(timeout_kind=self.timeout_kind, stall_seconds=self.stall_s,
                    absolute_cap_seconds=self.cap_s)
        logger.warning("Model request stopped: %s (content stall=%gs, absolute cap=%s)",
                       self.timeout_kind, self.stall_s, self.cap_s)
        emit_scoped_fact("fact.model_wait_timeout", data)


def current_progress():
    return _PROGRESS.get()


def current_step_budget():
    return _STEP.get()


@contextmanager
def local_model_wait():
    """Exclude owned local IO from content silence, retaining the wall cap.

    Preserve the already consumed stall allowance; this is neither model
    content nor a fresh stall period. Nested waits share the outer interval.
    A copied context in a storage worker must not reschedule its owner's timer.
    """
    tracker = current_progress()
    if (tracker is None or tracker.owner is not asyncio.current_task()
            or tracker.local_wait_started is not None):
        yield
        return
    tracker.local_wait_started = time.monotonic()
    tracker.reschedule()
    try:
        yield
    finally:
        tracker.local_wait_s += max(0.0, time.monotonic() - tracker.local_wait_started)
        tracker.local_wait_started = None
        tracker.reschedule()


def note_model_content():
    from ..concurrency.activity import touch_held_resources
    touch_held_resources()
    policy = _MODEL_WAIT_POLICY.get()
    if policy is not None and policy[1] is not None:
        policy[1]()
    tracker = current_progress()
    if tracker is not None:
        tracker.content()


@contextmanager
def model_wait_policy(stall_s, on_content=None, on_request=None, on_retrieval=None):
    """Dashboard calls use configured content silence and permit active generation."""
    token = _MODEL_WAIT_POLICY.set((stall_s, on_content, on_request, on_retrieval))
    try:
        yield
    finally:
        _MODEL_WAIT_POLICY.reset(token)


def note_model_request(entering):
    policy = _MODEL_WAIT_POLICY.get()
    if policy is not None and policy[2] is not None:
        policy[2](entering)


@contextmanager
def retrieval_wait():
    policy = _MODEL_WAIT_POLICY.get()
    callback = policy[3] if policy is not None else None
    if callback is not None:
        callback(True)
    try:
        yield
    finally:
        if callback is not None:
            callback(False)


def background_pause_max_s():
    return _seconds("RUBIK_MODEL_BACKGROUND_PAUSE_MAX_S", 3.0, zero=True)


def foreground_share():
    value = _seconds("RUBIK_MODEL_FOREGROUND_SHARE", .25, zero=True)
    return value if value < 1 else .25


def current_request_class():
    return _CLASS.get()


@contextmanager
def request_class(value):
    if value not in {"foreground", "background"}:
        raise ValueError("model request class must be foreground or background")
    token = _CLASS.set(value)
    try:
        yield
    finally:
        _CLASS.reset(token)


@contextmanager
def request_deadline(total_s=None):
    """Share the remaining physical-call budget with retries and nested sends."""
    deadline = time.monotonic() + min(request_total_s(), total_s if total_s is not None else request_total_s())
    inherited = _DEADLINE.get()
    token = _DEADLINE.set(min(deadline, inherited) if inherited is not None else deadline)
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def remaining_s(limit=None):
    deadline = _DEADLINE.get()
    tracker = current_progress()
    remaining = tracker.remaining_s() if tracker is not None else request_total_s()
    if deadline is not None:
        remaining = min(remaining, max(0.0, deadline - time.monotonic()))
    return min(remaining, limit) if limit is not None else remaining


def check_deadline():
    if remaining_s() <= 0:
        raise TimeoutError("model request total deadline exceeded")
