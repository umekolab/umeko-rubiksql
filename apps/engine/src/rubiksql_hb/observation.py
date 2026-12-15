"""Optional execution observations. No SQL, result or error is rewritten here."""
import threading
import time
import weakref
from contextlib import contextmanager
from contextvars import ContextVar

OBSERVER = ContextVar("sql_execution_observer", default=None)
STAGE_OBSERVER = ContextVar("sql_stage_observer", default=None)
_SOURCE_RESULT_META = ContextVar("sql_source_result_metadata", default=None)
_INSTALLED = weakref.WeakSet()
_INSTALL_LOCK = threading.Lock()


@contextmanager
def sql_timing_stage(name):
    """Optional monotonic stage observation, independent of the engine host."""
    callback = STAGE_OBSERVER.get()
    if callback is None:
        yield
        return
    started = time.perf_counter()
    try:
        yield
    finally:
        try:
            callback(name, (time.perf_counter() - started) * 1000)
        except Exception:
            pass


def _notify(callback, payload):
    if callback is not None:
        try:
            callback(payload)
        except Exception:
            pass  # Recording must preserve the original result/exception.


@contextmanager
def observed(category, **metadata):
    callback = OBSERVER.get()
    started = time.time()
    try:
        yield
    finally:
        _notify(callback, {"category": category, "started": started, "ended": time.time(), **metadata})


def _install(engine):
    """Install observation once; delegate every original call without alteration."""
    from sqlalchemy import event
    with _INSTALL_LOCK:
        if engine in _INSTALLED:
            return
        connect = engine.connect
        def timed_connect(*args, **kwargs):
            callback = OBSERVER.get()
            started = time.time()
            try:
                with sql_timing_stage("connection"):
                    return connect(*args, **kwargs)
            finally:
                _notify(callback, {"category": "waiting", "started": started, "ended": time.time(),
                                   "operation": "database_connection_acquisition"})
        def before(conn, cursor, statement, params, context, executemany):
            callback = OBSERVER.get()
            if callback is not None:
                context._rubik_run_observation = (callback, time.time())
        def finish(context):
            observation = getattr(context, "_rubik_run_observation", None)
            if observation is not None:
                context._rubik_run_observation = None
                callback, started = observation
                _notify(callback, {"category": "database", "started": started, "ended": time.time(),
                                   "operation": "external_cursor_execute"})
        def after(conn, cursor, statement, params, context, executemany):
            finish(context)
            metadata = _SOURCE_RESULT_META.get()
            if metadata is not None:
                if getattr(engine.dialect, "name", None) == "elasticsearch":
                    # Retain the live driver: later cursor pages may reveal a
                    # missing tail only at EOF, after HB hides CursorResult.
                    metadata["_es_cursor"] = cursor
                    if getattr(cursor, "possibly_truncated", False):
                        metadata.update(possibly_truncated=True, truncation_kind=cursor.truncation_kind,
                                        truncation_limit=cursor.truncation_limit)
                    if getattr(cursor, "value_accuracy", None):
                        metadata["value_accuracy"] = dict(cursor.value_accuracy)
                elif getattr(engine.dialect, "name", None) in ("mysql", "mariadb"):
                    metadata["_mysql_connection"] = getattr(cursor, "connection", None)
        def failed(context):
            finish(context.execution_context)
        event.listen(engine, "before_cursor_execute", before)
        event.listen(engine, "after_cursor_execute", after)
        event.listen(engine, "handle_error", failed)
        engine.connect = timed_connect
        _INSTALLED.add(engine)


def execute_observed(database, *args, **kwargs):
    """Observe the existing connect call and each cursor without rewriting flow."""
    engine = getattr(database, "engine", None)
    if engine is not None and getattr(engine.dialect, "name", None) in ("elasticsearch", "mysql", "mariadb"):
        # HB can hide CursorResult inside a compiled generator. Capture ES
        # bounds at the SQLAlchemy boundary before HB wraps/releases the cursor.
        _install(engine)
        metadata = {}
        token = _SOURCE_RESULT_META.set(metadata)
        try:
            response = _execute_observed(database, *args, **kwargs)
            response._rubiksql_source_result_meta = metadata
            return response
        finally:
            _SOURCE_RESULT_META.reset(token)
    return _execute_observed(database, *args, **kwargs)


def _execute_observed(database, *args, **kwargs):
    callback = OBSERVER.get()
    if callback is None:
        return database.execute(*args, **kwargs)
    if getattr(database, "_rubiksql_observed_execution", False):
        return database.execute(*args, **kwargs)
    engine = getattr(database, "engine", None)
    if engine is None:
        started = time.time()
        try:
            return database.execute(*args, **kwargs)
        finally:
            _notify(callback, {"category": "other", "started": started, "ended": time.time(),
                               "operation": "database_split_unavailable", "unknown_fields": ["database", "waiting", "other"]})
    _install(engine)
    return database.execute(*args, **kwargs)
