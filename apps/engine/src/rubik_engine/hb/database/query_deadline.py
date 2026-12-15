"""Per-call source deadlines, with cancellation of the actual DBAPI operation.

The original HB facade still parses and authorizes SQL. These SQLAlchemy hooks
only apply a remaining server/client budget and cancel the same active cursor.
They are thread scoped because different requests may share an Engine.
"""
from __future__ import annotations

from contextlib import contextmanager
from inspect import Parameter, signature
import math
import threading
import time
from uuid import uuid4

from sqlalchemy import event


def _mysql_budget(dbapi, seconds):
    cursor = dbapi.cursor()
    try:
        try:
            cursor.execute("SELECT @@SESSION.MAX_EXECUTION_TIME")
            original = cursor.fetchone()[0]
            name, value = "MAX_EXECUTION_TIME", max(1, math.floor(seconds * 1000))
        except Exception as exc:
            if not exc.args or exc.args[0] != 1193:
                raise
            cursor.execute("SELECT @@SESSION.max_statement_time")
            original = cursor.fetchone()[0]
            name, value = "max_statement_time", seconds
        cursor.execute(f"SET SESSION {name}={value}")
        return name, original
    finally:
        cursor.close()


def _restore_mysql(dbapi, previous):
    name, value = previous
    cursor = dbapi.cursor()
    try:
        restored = int(value) if name == "MAX_EXECUTION_TIME" else float(value)
        cursor.execute(f"SET SESSION {name}={restored}")
    finally:
        cursor.close()


def _kill(engine, statement):
    """Reuse the source's authenticated creator, without taking its pool slot."""
    connection = engine.pool._creator()
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(statement)
    finally:
        try:
            if cursor is not None:
                cursor.close()
        finally:
            connection.close()


@contextmanager
def statement_timeout(handle, seconds, *, require_cancel=True):
    """Hold the deadline through both execute and lazy result consumption.

    Returning from the context joins a cancellation already in progress. A
    cancellation error is surfaced, rather than reporting that the source was
    stopped. Driver/server cleanup can therefore extend the wall-clock budget.
    """
    if isinstance(seconds, bool) or not math.isfinite(float(seconds)) or float(seconds) <= 0:
        raise ValueError("SQL timeout must be a positive finite number")
    if not require_cancel:
        # Ordinary SQL already has the source's configured driver/server timeout
        # (and an isolated short_source_handle for previews). The probe-only
        # cancellation contract must not add privileges or driver requirements.
        yield handle.facade
        return
    seconds = min(float(seconds), float(handle.timeout_s))
    engine, owner_thread = handle.engine, threading.get_ident()
    deadline = time.monotonic() + seconds
    state = {"active": None, "expired": False, "cancel_error": None}
    lock = threading.Lock()
    restorations = []

    def before(connection, cursor, _statement, _params, context, _many):
        if threading.get_ident() != owner_thread:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            state["expired"] = True
            raise TimeoutError("source query deadline expired before execution")
        dbapi = connection.connection.driver_connection
        mode = handle.kd.caps.pause
        query_id = None
        action = getattr(cursor, "cancel", None) or getattr(dbapi, "cancel", None) or getattr(dbapi, "interrupt", None)
        if mode == "kill_query":
            identifier = dbapi.thread_id() if callable(getattr(dbapi, "thread_id", None)) else None
            if identifier is None:
                raise RuntimeError("timed MySQL query requires a cancellable connection id")
            with lock:
                state["active"] = (cursor, dbapi, mode, query_id, context)
            previous = _mysql_budget(dbapi, remaining)
            restorations.append((dbapi, lambda value=previous: _restore_mysql(dbapi, value)))
        elif mode == "query_id":
            client = getattr(cursor, "client", None)
            setter = getattr(client, "set_client_setting", None)
            if not callable(setter):
                raise RuntimeError("timed source query has no cancellable query id")
            query_id = "rubiksql-probe-" + uuid4().hex
            setter("query_id", query_id)
            restorations.append((dbapi, lambda: client.params.pop("query_id", None)))
        elif not callable(action):
            raise RuntimeError("source driver cannot cancel a timed query")
        if hasattr(dbapi, "call_timeout"):
            previous = dbapi.call_timeout
            dbapi.call_timeout = max(1, math.floor(remaining * 1000))
            restorations.append((dbapi, lambda value=previous: setattr(dbapi, "call_timeout", value)))
        transport = getattr(dbapi, "bounded_transport", None)
        if transport is not None:
            previous = transport.timeout
            transport.timeout = remaining
            transport.begin()
            restorations.append((dbapi, lambda value=previous: setattr(transport, "timeout", value)))
        setter = getattr(cursor, "set_query_timeout", None)
        if callable(setter):
            setter(remaining)
        with lock:
            state["active"] = (cursor, dbapi, mode, query_id, context)
        # The timer can expire during server-setting preparation. Never send the
        # source SELECT after it has already performed its cancellation pass.
        if state["expired"]:
            raise TimeoutError("source query deadline expired before execution")

    def cancel():
        # Keep the pool check-in hook blocked until cancellation completes: this
        # connection must never be returned/reused before a late KILL targets it.
        with lock:
            state["expired"] = True
            active = state["active"]
            if active is None:
                return
            cursor, dbapi, mode, query_id, context = active
            if context is not None:
                context._rubik_source_interrupted = True
            try:
                if mode == "kill_query":
                    _kill(engine, f"KILL QUERY {int(dbapi.thread_id())}")
                elif mode == "query_id":
                    _kill(engine, f"KILL QUERY WHERE query_id = '{query_id}' SYNC")
                else:
                    action = getattr(cursor, "cancel", None) or getattr(dbapi, "cancel", None) or getattr(dbapi, "interrupt", None)
                    # Some drivers explicitly expose bounded cancellation
                    # confirmation. Discover that callable capability without
                    # putting source-kind knowledge in the deadline layer.
                    try:
                        wait = signature(action).parameters.get("wait")
                    except (TypeError, ValueError):
                        wait = None
                    if wait is not None and wait.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY):
                        action(wait=True)
                    else:
                        action()
            except Exception as exc:
                state["cancel_error"] = exc

    def checked_in(dbapi, _record):
        with lock:
            active = state["active"]
            if active is None or active[1] is not dbapi:
                return
            if not state["expired"]:
                for owner, restore in reversed(restorations):
                    if owner is dbapi:
                        restore()
            else:
                invalidate = getattr(_record, "invalidate", None)
                if callable(invalidate):
                    invalidate()
                else:
                    dbapi.close()
            restorations[:] = [(owner, restore) for owner, restore in restorations if owner is not dbapi]
            state["active"] = None

    event.listen(engine, "before_cursor_execute", before)
    event.listen(engine, "checkin", checked_in)
    timer = threading.Timer(seconds, cancel)
    timer.daemon = True
    timer.start()
    failed = False
    try:
        yield handle.facade
    except BaseException:
        failed = True
        raise
    finally:
        timer.cancel()
        timer.join()
        event.remove(engine, "before_cursor_execute", before)
        event.remove(engine, "checkin", checked_in)
        if not state["expired"]:
            for _, restore in reversed(restorations):
                restore()
        # Expired sessions are discarded; a late server-setting reset must not
        # send more work or race the operation just cancelled.
        elif state["active"] is not None:
            _, dbapi, _, _, _ = state["active"]
            close = getattr(dbapi, "close", None)
            if callable(close):
                close()
        if state["cancel_error"] is not None:
            raise RuntimeError("source query deadline expired; server cancellation failed") from state["cancel_error"]
        if state["expired"] and not failed:
            raise TimeoutError("source query exceeded its execution deadline and was cancelled")
