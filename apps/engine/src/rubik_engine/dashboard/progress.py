"""Dashboard stage progress and prompt failure publication with owned cleanup."""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
from contextlib import contextmanager
from datetime import datetime, timezone
import threading
import time

from ..llm.waits import model_wait_policy
from ..concurrency.pools import pool_wait_observation
from ..concurrency.activity import ActivityOwner, activity_owner, touch_held_resources
from .progress_steps import BlockSteps


CURRENT = ContextVar("dashboard_stage_progress", default=None)
SQL_TOOL = ContextVar("dashboard_sql_tool", default=None)


class _SQLToolDeadline:
    def __init__(self):
        self.owner = asyncio.current_task()
        self.expired = False
        self.cleanup_task = None


def scheduling_allowance_s(settings):
    operation = max(float(getattr(settings, "llm_timeout_s", 180.0)),
                    float(getattr(settings, "sql_timeout_s", 120.0)))
    return max(30.0, operation * .1)


def queue_timeout_s(settings):
    configured = getattr(settings, "dashboard_queue_timeout_s", None)
    if configured is not None:
        return float(configured)
    operation = max(float(getattr(settings, "llm_timeout_s", 180.0)),
                    float(getattr(settings, "sql_timeout_s", 120.0)))
    # Scheduling allowance, independent of a request's model or
    # query deadline. An explicit administrator value remains authoritative.
    return operation + scheduling_allowance_s(settings)


class StageProgress:
    def __init__(self, settings, emit, block_id=None):
        self.settings = settings
        self.emit = emit
        self.block_id = block_id
        self.step = None
        self.base_step = "preparing"
        self.started = time.monotonic()
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.timer = None
        self.task = None
        self.waiting = {}
        self.model_requests = 0
        self.retrieval_requests = 0
        self.driver_requests = {}
        self.sql_tools = {}
        self.sql_driver_deadlines = {}
        self.native_source_waits = set()
        self.loop = asyncio.get_running_loop()
        self.thread = threading.get_ident()
        self.owner = ActivityOwner()
        self.outcome = self.loop.create_future()
        #: Real per-block facts (see progress_steps); page-level progress has none.
        self.steps = BlockSteps() if block_id else None

    def payload(self, trail=False):
        value = {**({"block_id": self.block_id} if self.block_id else {}),
                 "step": self.step, "elapsed_seconds": max(0, time.monotonic() - self.started),
                 "started_at": self.started_at}
        if self.steps is not None:
            value["detail"] = self.steps.summary(self.step, trail)
        return value

    def record(self, method, *args, **kwargs):
        """Apply a BlockSteps update on the loop thread and publish it when it changed something."""
        if self.steps is not None:
            self.dispatch(self._record, method, args, kwargs)

    def _record(self, method, args, kwargs):
        if self.outcome.done():
            return
        changed = getattr(self.steps, method)(*args, **kwargs)
        if changed:
            self.emit("dashboard.progress", self.payload(trail=True))

    def stage(self, step):
        self.dispatch(self._stage, step)

    def dispatch(self, function, *args):
        if not self.owner.active:
            return
        if threading.get_ident() == self.thread:
            function(*args)
        elif not self.loop.is_closed():
            self.loop.call_soon_threadsafe(function, *args)

    def _stage(self, step):
        if self.outcome.done():
            return
        previous = self.step
        self.base_step = step
        self.apply_stage()
        if previous == self.step == step and step not in {"queued", "model", "generating", "retrieval"}:
            # A new local tool invocation keeps its existing operation deadline.
            # It does not constitute progress of a shared resource by itself.
            self.reschedule()

    def apply_stage(self):
        if self.outcome.done():
            return
        step = ("queued" if self.waiting else "retrieval" if self.retrieval_requests else
                "model" if self.model_requests else self.base_step)
        if step == self.step:
            return
        self.step = step
        self.started = time.monotonic()
        self.started_at = datetime.now(timezone.utc).isoformat()
        touch_held_resources(step)
        self.reschedule()
        self.emit("dashboard.progress", self.payload())

    def reschedule(self):
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        # Waiting for capacity and local preparation, reads and saves are
        # observable stages. Chat, retrieval and Python own their deadlines
        # and can return a recoverable error without cancelling this operation.
        if self.step != "sql":
            return
        if self.native_source_waits and not self.sql_tools:
            # ES owns per-request timeouts and shared transient retry admission.
            # A long healthy recovery is not a failed dashboard stage.
            return
        if self.sql_tools:
            allowance = scheduling_allowance_s(self.settings)
            candidates = []
            for key, (entered, _callback) in self.sql_tools.items():
                if key.expired:
                    continue
                drivers = [(start, seconds) for start, seconds, tool in self.driver_requests.values() if tool is key]
                if drivers:
                    candidates.extend((start + seconds + allowance, seconds, key) for start, seconds in drivers)
                elif key in self.sql_driver_deadlines:
                    deadline, seconds = self.sql_driver_deadlines[key]
                    candidates.append((deadline, seconds, key))
                else:
                    seconds = float(getattr(self.settings, "sql_timeout_s", 120.0))
                    candidates.append((entered + seconds, seconds, key))
            if candidates:
                deadline, seconds, key = min(candidates, key=lambda item: item[0])
                self.timer = self.loop.call_later(max(0.0, deadline - time.monotonic()), self.timeout, seconds, key)
            return
        if self.driver_requests:
            # Only the submitted core SQL execution gets this bounded delivery
            # allowance. Its driver deadline remains authoritative and unchanged.
            # Reuse the existing queue policy's scheduling allowance; a broken
            # driver still has an outer deadline, rather than an exemption.
            allowance = scheduling_allowance_s(self.settings)
            deadline = min(entered + seconds + allowance for entered, seconds, _ in self.driver_requests.values())
            self.timer = self.loop.call_later(max(0.0, deadline - time.monotonic()), self.timeout,
                                              max(seconds for _, seconds, _ in self.driver_requests.values()))
            return
        seconds = float(getattr(self.settings, "sql_timeout_s", 120.0))
        self.timer = self.loop.call_later(seconds, self.timeout, seconds)

    def model_content(self):
        self.dispatch(self._model_content)

    def _model_content(self):
        if self.step == "model" and not self.outcome.done():
            self.reschedule()

    def pool_wait(self, waiting, resource):
        self.dispatch(self._wait_resource, resource, waiting)

    def _wait_resource(self, resource, waiting):
        if self.outcome.done():
            return
        count, entered = self.waiting.get(resource, (0, time.monotonic()))
        if waiting:
            self.waiting[resource] = (count + 1, entered)
        elif count > 1:
            self.waiting[resource] = (count - 1, entered)
        else:
            self.waiting.pop(resource, None)
        before = self.step
        self.apply_stage()
        if self.step == before == "queued":
            self.reschedule()

    def model_request(self, entering):
        self.dispatch(self._model_request, entering)

    def _model_request(self, entering):
        self.model_requests += 1 if entering else -1
        self.apply_stage()

    def retrieval_request(self, entering):
        self.dispatch(self._retrieval_request, entering)

    def _retrieval_request(self, entering):
        self.retrieval_requests += 1 if entering else -1
        self.apply_stage()

    def driver_execution(self, key, seconds):
        self.dispatch(self._driver_execution, key, seconds, SQL_TOOL.get())

    def native_source_wait(self, key, entering):
        self.dispatch(self._native_source_wait, key, entering)

    def _native_source_wait(self, key, entering):
        if entering:
            self.native_source_waits.add(key)
        else:
            self.native_source_waits.discard(key)
        self.reschedule()

    def _driver_execution(self, key, seconds, tool):
        if seconds is None:
            self.driver_requests.pop(key, None)
        else:
            entered, seconds = time.monotonic(), float(seconds)
            self.driver_requests[key] = (entered, seconds, tool)
            if tool in self.sql_tools:
                # Deliver the driver's result before reverting to a precheck
                # clock that may already have expired while the SQL was running.
                self.sql_driver_deadlines[tool] = (entered + seconds + scheduling_allowance_s(self.settings), seconds)
        self.reschedule()

    def timeout(self, seconds, tool=None):
        if tool in self.sql_tools:
            # A SQL tool owns this deadline. Interrupt only that call, so its
            # ordinary error result reaches the current model conversation.
            tool.expired = True
            self.sql_tools[tool][1](seconds)
            self.reschedule()
            return
        self.fail(TimeoutError(f"查询已执行 {seconds:g} 秒仍未结束"))
        if self.task is not None:
            self.task.cancel()

    def fail(self, error):
        if not self.outcome.done():
            self.owner.deactivate("failed")
            self.close()
            self.outcome.set_result((None, error))

    def close(self):
        self.owner.deactivate()
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None


def stage(step):
    state = CURRENT.get()
    if state is not None:
        state.stage(step)
    else:
        touch_held_resources(step)


def steps_record(method, *args, **kwargs):
    """Update the current block's BlockSteps (no-op outside a block run)."""
    state = CURRENT.get()
    if state is not None:
        state.record(method, *args, **kwargs)


def start_round(number, label=None):
    """Mark an engine-started round of the current block (e.g. an automatic re-run)."""
    steps_record("start_round", number, label)


def note(label, **facts):
    """Publish a step described by other engine code; clients show the label as given."""
    steps_record("note", label, **facts)


def model_content():
    touch_held_resources()
    state = CURRENT.get()
    if state is not None:
        state.model_content()


def failure(error):
    state = CURRENT.get()
    if state is not None:
        state.fail(error)


@contextmanager
def sql_tool_timeout(callback):
    """Route the stage deadline to one SQL call instead of failing its block."""
    state = CURRENT.get()
    key = _SQLToolDeadline()
    token = SQL_TOOL.set(key)
    if state is not None:
        state.sql_tools[key] = (time.monotonic(), callback)
        state.reschedule()
    try:
        yield key
    finally:
        SQL_TOOL.reset(token)
        if state is not None:
            state.sql_tools.pop(key, None)
            state.sql_driver_deadlines.pop(key, None)
            state.reschedule()


@contextmanager
def native_source_wait():
    """Suspend the dashboard wall clock while a source-owned retry is active."""
    state = CURRENT.get()
    key = object()
    if state is not None:
        state.native_source_wait(key, True)
    try:
        yield
    finally:
        if state is not None:
            state.native_source_wait(key, False)


@contextmanager
def driver_execution(seconds):
    """Bound only a core execution whose native driver already owns a deadline."""
    state = CURRENT.get()
    key = object()
    if state is not None:
        state.driver_execution(key, seconds)
    try:
        yield
    finally:
        if state is not None:
            state.driver_execution(key, None)


@contextmanager
def resource_wait(resource):
    state = CURRENT.get()
    if state is not None:
        state.pool_wait(True, resource)
    try:
        yield
    finally:
        if state is not None:
            state.pool_wait(False, resource)


async def run_owned(service, request, operation, *, block_id=None):
    """Publish the outcome while its tracked worker retains resources through cleanup.

    Cancellation cannot interrupt synchronous database workers. Their owner stays
    in service.tasks and keeps its semaphore/scope until the existing drain ends.
    """
    emit = request.get("_progress_emit") or (lambda _kind, _payload: None)
    states = request.get("_progress_states")
    state = StageProgress(service.services.settings, emit, block_id)
    if state.steps is not None and request.get("_recovery_attempt"):
        # Each automatic re-run is a fresh run; its steps carry the engine's round and reason label.
        state.steps.begin_round(request["_recovery_attempt"], request.get("_recovery_label"))
    if states is not None:
        states.add(state)

    async def execute():
        token = CURRENT.set(state)
        try:
            with activity_owner(state.owner), model_wait_policy(
                    float(getattr(state.settings, "llm_timeout_s", 180.0)), state.model_content,
                    state.model_request, state.retrieval_request), pool_wait_observation(state.pool_wait):
                state.stage("preparing")
                return await operation()
        finally:
            CURRENT.reset(token)

    worker = asyncio.create_task(execute())
    state.task = worker
    service.tasks.add(worker)

    def finished(task):
        service.tasks.discard(task)
        state.close()
        if states is not None:
            states.discard(state)
        if task.cancelled():
            if not state.outcome.done():
                state.outcome.cancel()
            return
        error = task.exception()
        if not state.outcome.done():
            state.outcome.set_result((None if error else task.result(), error))

    worker.add_done_callback(finished)
    try:
        result, error = await state.outcome
        if request.get("_await_attempt_cleanup"):
            # A retry cannot reuse a block slot while the previous synchronous
            # worker or runner still owns its readers and diagnostic files.
            await asyncio.wait({worker}, timeout=queue_timeout_s(state.settings))
        if error is not None:
            raise error
        return result
    except asyncio.CancelledError:
        state.close()
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        raise
    finally:
        if states is not None:
            states.discard(state)
