"""engine.db：WAL、短事务。所有 SQL 直接写。

写连接用 RLock 串行化。显式 WAL 读作用域从池中独占借用只读连接，
不等待写锁。
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from sqlalchemy.dialects.sqlite.pysqlite import SQLiteDialect_pysqlite
from sqlalchemy.pool import PoolProxiedConnection, QueuePool

from .request_baselines import register_baseline_functions

_MIGRATIONS = Path(__file__).parent / "migrations"
logger = logging.getLogger(__name__)


def _close_reader(conn: sqlite3.Connection) -> None:
    try:
        conn.close()
    except sqlite3.Error:
        logger.exception("Failed to close SQLite WAL reader")
        raise


class _ReaderDialect(SQLiteDialect_pysqlite):
    def do_close(self, dbapi_connection: Any) -> None:
        _close_reader(dbapi_connection)


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def loads(text: str | None, default: Any = None) -> Any:
    if text is None or text == "":
        return default
    return json.loads(text)


def wal_reads_of(service: Any):
    """Enter thread-local WAL read mode if `service.db` supports it, else no-op."""
    db = getattr(service, "db", None)
    opener = getattr(db, "wal_reads", None)
    return opener() if callable(opener) else nullcontext()


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.RLock()
        self._readers_lock = threading.Lock()
        self._local = threading.local()
        self._closed = False
        self._reader_pool = QueuePool(
            self._open_reader, pool_size=8, max_overflow=-1, use_lifo=True,
            reset_on_return="rollback", dialect=_ReaderDialect(),
        )
        self._write_version = 0
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        register_baseline_functions(self._conn)
        for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "foreign_keys=ON", "busy_timeout=5000"):
            self._conn.execute(f"PRAGMA {pragma}")
        path_text = str(path)
        self._use_wal_readers = bool(path_text and path_text != ":memory:" and ":memory:" not in path_text)
        self.migrate()

    def _open_reader(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        try:
            conn.row_factory = sqlite3.Row
            register_baseline_functions(conn)
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA busy_timeout=5000")
        except BaseException:
            try:
                _close_reader(conn)
            except sqlite3.Error:
                pass  # Already logged. Preserve the setup error.
            raise
        return conn

    @staticmethod
    def _rollback_reader(conn: sqlite3.Connection) -> bool:
        try:
            if conn.in_transaction:
                conn.rollback()
        except sqlite3.Error:
            logger.exception("Failed to reset SQLite WAL reader")
            return False
        return True

    def _reader_conn(self) -> sqlite3.Connection:
        reader = getattr(self._local, "reader", None)
        if reader is None:
            with self._readers_lock:
                if self._closed:
                    raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
                reader = self._reader_pool.connect()
            self._local.reader = reader
        return cast(sqlite3.Connection, reader.dbapi_connection)

    def _return_reader(self, reader: PoolProxiedConnection, *, broken: bool = False) -> None:
        with self._readers_lock:
            conn = cast(sqlite3.Connection, reader.dbapi_connection)
            if broken or not self._rollback_reader(conn) or self._closed:
                reader.invalidate()
            reader.close()

    @contextmanager
    def wal_reads(self) -> Iterator[None]:
        """Opt-in scope for read-only monitoring routes to use concurrent WAL readers
        without blocking behind active write transactions on self._lock."""
        if not self._use_wal_readers or getattr(self._local, "tx_depth", 0):
            yield
            return
        depth = getattr(self._local, "reader_depth", 0)
        self._local.reader_depth = depth + 1
        try:
            yield
        finally:
            self._local.reader_depth = depth
            reader = getattr(self._local, "reader", None)
            if not depth and reader is not None:
                del self._local.reader
                self._return_reader(reader)

    @contextmanager
    def read_snapshot(self) -> Iterator[sqlite3.Connection]:
        """Consistent WAL read snapshot that never contends with writer _lock on disk DBs."""
        if not self._use_wal_readers or getattr(self._local, "tx_depth", 0) > 0:
            with self._lock:
                yield self._conn
            return
        with self.wal_reads():
            conn = self._reader_conn()
            started_tx = not conn.in_transaction
            if not started_tx:
                yield conn
                return
            conn.execute("BEGIN").close()
            try:
                yield conn
                if conn.in_transaction:
                    conn.commit()
            except BaseException:
                if not self._rollback_reader(conn):
                    reader = self._local.reader
                    del self._local.reader
                    self._return_reader(reader, broken=True)
                raise

    def migrate(self) -> None:
        """executescript 会隐式提交，所以迁移不放在 tx() 里。"""
        with self._lock:
            self._conn.execute("CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            self._conn.execute("CREATE TABLE IF NOT EXISTS model_diagnostics(run_id TEXT NOT NULL, step INTEGER NOT NULL, retry INTEGER NOT NULL, created_at TEXT NOT NULL, record_json TEXT NOT NULL, PRIMARY KEY(run_id,step,retry))")
            self._conn.execute("CREATE TABLE IF NOT EXISTS model_raw(run_id TEXT NOT NULL, step INTEGER NOT NULL, retry INTEGER NOT NULL, created_at TEXT NOT NULL, method TEXT NOT NULL, url TEXT NOT NULL, request_headers_json TEXT NOT NULL, request_body BLOB NOT NULL, response_status INTEGER, response_headers_json TEXT NOT NULL, response_text TEXT NOT NULL, PRIMARY KEY(run_id,step,retry))")
            applied = {r["value"] for r in self._conn.execute("SELECT value FROM settings WHERE key LIKE 'migration:%'")}
            for file in sorted(_MIGRATIONS.glob("*.sql")):
                if file.name in applied:
                    continue
                self._conn.executescript(file.read_text(encoding="utf-8"))
                self._conn.execute("INSERT OR REPLACE INTO settings(key, value) VALUES (?, ?)", (f"migration:{file.name}", file.name))

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            depth = getattr(self._local, "tx_depth", 0)
            self._local.tx_depth = depth + 1
            cur = self._conn.cursor()
            try:
                cur.execute("BEGIN IMMEDIATE")
                yield cur
                cur.execute("COMMIT")
                self._write_version += 1
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise
            finally:
                cur.close()
                self._local.tx_depth = depth

    def query(self, sql: str, params: tuple | dict = ()) -> list[sqlite3.Row]:
        if (
            self._use_wal_readers
            and getattr(self._local, "reader_depth", 0) > 0
            and getattr(self._local, "tx_depth", 0) == 0
        ):
            conn = self._reader_conn()
            with closing(conn.execute(sql, params)) as cur:
                return list(cur.fetchall())
        with self._lock:
            return list(self._conn.execute(sql, params).fetchall())

    def one(self, sql: str, params: tuple | dict = ()) -> sqlite3.Row | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def execute(self, sql: str, params: tuple | dict = ()) -> int:
        with self.tx() as cur:
            cur.execute(sql, params)
            return cur.rowcount

    def setting(self, key: str) -> str | None:
        row = self.one("SELECT value FROM settings WHERE key = ?", (key,))
        return row["value"] if row else None

    def set_setting(self, key: str, value: str) -> None:
        self.execute("INSERT OR REPLACE INTO settings(key, value) VALUES (?, ?)", (key, value))

    def close(self) -> None:
        with self._readers_lock:
            if not self._closed:
                self._closed = True
                self._reader_pool.dispose()
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                logger.exception("Failed to close SQLite writer")
                raise


_DB: Database | None = None
_DB_LOCK = threading.Lock()


def get_db(path: Path | None = None) -> Database:
    global _DB
    with _DB_LOCK:
        if _DB is None:
            if path is None:
                from ..settings import get_settings

                path = get_settings().engine_db
            _DB = Database(path)
        return _DB


def close_db() -> None:
    global _DB
    with _DB_LOCK:
        if _DB is not None:
            try:
                _DB.close()
            finally:
                _DB = None
