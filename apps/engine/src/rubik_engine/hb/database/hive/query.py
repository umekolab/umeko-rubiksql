"""Question-owned metadata facade; each execute owns a lease until its response closes."""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar

from heavenbase import Database
from sqlalchemy import event

from ..query_pool import borrow_query_handle


class _Response:
    def __init__(self, response, finish):
        self._response, self._finish = response, finish

    def __getattr__(self, name):
        try:
            return getattr(self._response, name)
        except AttributeError:
            raise
        except BaseException:
            self.close(failed=True)
            raise

    def __iter__(self):
        try:
            yield from self._response
        except BaseException:
            self.close(failed=True)
            raise

    @property
    def _row_iter(self):
        # Full SQL saving consumes HB's raw iterator to retain every original
        # column. Keep this lease's fetch-error guard on that path as well.
        rows = getattr(self._response, "_row_iter", None)
        if rows is None:
            return None
        def guarded():
            try:
                yield from rows
            except BaseException:
                self.close(failed=True)
                raise
        return guarded()

    def close(self, *, failed=False):
        if self._finish is None:
            return
        finish, self._finish = self._finish, None
        try:
            self._response.close()
        except BaseException:
            failed = True
            raise
        finally:
            finish(failed)


class _Database(Database):
    # Core SQL uses isinstance(Database), dialect, dialect_spec and execute.
    _rubiksql_observed_execution = True
    def __init__(self, owner):
        self._owner = owner

    @property
    def dialect(self):
        return self._owner._metadata.facade.dialect

    @property
    def dialect_spec(self):
        return self._owner._metadata.facade.dialect_spec

    @property
    def _rubiksql_redaction_values(self):
        return self._owner.secrets

    def execute(self, *args, **kwargs):
        return self._owner.execute(*args, **kwargs)

    def _rubiksql_statement_timeout(self, seconds):
        return self._owner.statement_timeout(seconds)


class HiveExecutionHandle:
    """No physical connection is retained while a question waits for its model."""
    def __init__(self, source):
        from ..handle import open_database

        self.source = source
        self._metadata = open_database("hive", source.spec.connection, timeout_s=source.sql_timeout_s,
                                       source_key=source.id, max_connections=1)
        self.sqlglot_dialect = self._metadata.sqlglot_dialect
        self.secrets = self._metadata.secrets
        self.facade = _Database(self)
        self._lock = threading.RLock()
        self._active = set()
        self._short_deadline = ContextVar("hive_value_probe_deadline", default=None)

    @contextmanager
    def statement_timeout(self, seconds):
        """Pass a short core budget to the real per-execute borrowed handle."""
        seconds = float(seconds)
        if not 0 < seconds < float("inf"):
            raise ValueError("SQL timeout must be positive and finite")
        deadline_context = getattr(self, "_short_deadline", None)
        if deadline_context is None:
            deadline_context = self._short_deadline = ContextVar("hive_value_probe_deadline", default=None)
        current = deadline_context.get()
        deadline = time.monotonic() + seconds
        token = deadline_context.set(min(current, deadline) if current is not None else deadline)
        try:
            yield self.facade
        finally:
            deadline_context.reset(token)

    @property
    def source_info(self):
        return self._metadata.source_info

    def ensure_source_info(self):
        return self._metadata.ensure_source_info()

    def cancel(self):
        with self._lock:
            self.source._open_cancelled.set()
            for cursor in self._active:
                cursor.cancel()  # Sets a flag; the SQL thread sends CancelOperation.

    def note_failure(self, error):
        pass  # Each real borrowed handle reports its own connection failure.

    def dispose(self):
        self.cancel()
        self._metadata.dispose()

    def execute(self, *args, **kwargs):
        from rubiksql_hb.observation import execute_observed, observed

        source = self.source
        configured_timeout = float(source.spec.connection.get("query_timeout_s") or source.sql_timeout_s)
        deadline = time.monotonic() + configured_timeout
        deadline_context = getattr(self, "_short_deadline", None)
        short_deadline = deadline_context.get() if deadline_context is not None else None
        if short_deadline is not None:
            deadline = min(deadline, short_deadline)
        timeout = deadline - time.monotonic()
        if timeout <= 0:
            raise TimeoutError("Hive value probe deadline expired before lease acquisition")
        with observed("waiting", operation="hive_lease_acquisition"):
            if source.hive_query_pool:
                from .pool import QUERY_POOL

                # Connection identity uses configured settings; this call's
                # remaining deadline only bounds waiting, opening and renewal.
                lease = QUERY_POOL.borrow(source.id, source.spec.connection,
                    timeout_s=configured_timeout, deadline=deadline, link=source.link,
                    max_connections=source.database_max_connections, idle_s=source.hive_query_pool_idle_s,
                    cancelled=source._open_cancelled)
            else:
                lease = borrow_query_handle("hive", source.spec.connection, source_id=source.id,
                    timeout_s=timeout, link=source.link, max_connections=source.database_max_connections,
                    enabled=False, idle_s=source.hive_query_pool_idle_s,
                    cancelled=source._open_cancelled)
        handle = lease.handle
        cursors = set()

        def before(_conn, cursor, *_):
            with self._lock:
                cursors.add(cursor)
                self._active.add(cursor)
                if source._open_cancelled.is_set():
                    cursor.cancel()
                cursor.transport.execution_deadline = deadline

        def finish(failed=False):
            try:
                if failed or source._open_cancelled.is_set():
                    lease.discard()
                event.remove(handle.engine, "before_cursor_execute", before)
                with self._lock:
                    for cursor in cursors:
                        cursor.transport.execution_deadline = None
                        self._active.discard(cursor)
            finally:
                lease.release()

        event.listen(handle.engine, "before_cursor_execute", before)
        try:
            response = execute_observed(handle.facade, *args, **kwargs)
            if not response.ok:
                lease.discard()
                handle.note_failure(response.exception or response.error_message or "query failed")
            return _Response(response, finish)
        except BaseException:
            finish(True)
            raise
