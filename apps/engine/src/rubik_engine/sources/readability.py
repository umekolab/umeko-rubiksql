"""Bounded source reads shared by discovery and both connection checks."""

from __future__ import annotations

import sqlite3
import time

from ..hb.database.net.errors import driver_error_kind, driver_errors
from ..runs.sql_connection import connection_failure


def retry_source_read(read, timeout_s: float):
    """Retry a transient read if there is remaining time for a short backoff."""
    deadline = time.monotonic() + timeout_s
    for delay in (0.25, 0.5, None):
        try:
            return read()
        except Exception as exc:
            if delay is None or time.monotonic() + delay >= deadline or not _transient(exc):
                raise
            time.sleep(delay)


def _transient(exc: BaseException) -> bool:
    kind = driver_error_kind(exc)
    if kind is not None:
        return kind == "timeout"
    for error in driver_errors(exc):
        if isinstance(error, TimeoutError) or getattr(error, "connection_invalidated", False):
            return True
        code = getattr(error, "sqlite_errorcode", None)
        if isinstance(code, int) and code & 0xFF in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
            return True
        sqlstate = getattr(error, "sqlstate", None) or getattr(error, "pgcode", None)
        if sqlstate and (sqlstate.startswith("08") or sqlstate in {"40001", "40P01", "55P03"}):
            return True
        if type(error).__module__.partition(".")[0] in {"pymysql", "MySQLdb", "mysql"} and error.args:
            if error.args[0] in (1205, 1213, 2006, 2013):
                return True
    return connection_failure(exc) == "transient"


def read_relation(handle, schema: str | None, name: str, *, has_columns: bool) -> None:
    """Request at most one constant row through the usual read-only SQL path."""
    quote = handle.engine.dialect.identifier_preparer.quote_identifier
    relation = ".".join(quote(component) for component in (schema, name) if component is not None)
    limit = "FETCH FIRST 1 ROWS ONLY" if handle.kd.sql.limit_style == "fetch_first" else "LIMIT 1"

    def read():
        # SQLAlchemy text() treats :name as a bind even inside a quoted identifier.
        sql = f"SELECT 1 FROM {relation} {limit}".replace(":", r"\:")
        result = handle.execute(sql, max_rows=1)
        if result.timed_out:
            raise TimeoutError("读取表时超过数据源的查询超时。") from result.error
        if result.error is not None:
            raise result.error

    retry_source_read(read, handle.timeout_s)
    if not has_columns:
        raise ValueError("数据库没有返回任何可读字段。")
