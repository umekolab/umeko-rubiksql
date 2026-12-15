"""Retain materialized SQLite intermediates for later full-result exports.

Only the already-created session database is copied. Definitions are never
re-evaluated, so random values and overwritten intermediate names stay exact.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
import threading
import time
from uuid import uuid4

SNAPSHOT_RETENTION_S = 7 * 24 * 60 * 60


class SessionSnapshotStore:
    def __init__(self, rootpath):
        self.root = Path(rootpath).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @contextmanager
    def _index(self):
        db = sqlite3.connect(self.root / "index.sqlite3", timeout=30)
        try:
            db.execute("CREATE TABLE IF NOT EXISTS snapshots (run_id TEXT, source_id TEXT, generation INTEGER, session_id TEXT, filename TEXT, created REAL, PRIMARY KEY(run_id,source_id,generation,session_id))")
            db.commit()
            # Also serializes captures/cleanup from different engine processes.
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def _path(self, filename):
        path = (self.root / filename).resolve()
        if path.parent != self.root:
            raise ValueError("session snapshot path is outside its directory")
        return path

    def _cleanup(self, db, now):
        for filename, in db.execute("SELECT filename FROM snapshots WHERE created<?", (now - SNAPSHOT_RETENTION_S,)).fetchall():
            self._path(filename).unlink(missing_ok=True)
            db.execute("DELETE FROM snapshots WHERE filename=?", (filename,))

    def cleanup(self):
        """Delete only expired registered snapshots, serialized with captures."""
        with self._lock, self._index() as db:
            self._cleanup(db, time.time())

    def capture(self, run_id: str, source_id: str, generation: int, session_id: str) -> str:
        """Return one immutable absolute snapshot per run/source/generation/session.

        Caller records generations only after successful save_sql_as_table. File
        and backup errors propagate; no fallback can silently rerun definitions.
        """
        if not session_id or isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            raise ValueError("a session id and nonnegative integer generation are required")
        from rubiksql_hb.tools.sql import _session_path

        key = (run_id, source_id, generation, session_id)
        with self._lock, self._index() as db:
            now = time.time()
            row = db.execute("SELECT filename FROM snapshots WHERE run_id=? AND source_id=? AND generation=? AND session_id=?", key).fetchone()
            if row:
                path = self._path(row[0])
                if not path.is_file():
                    raise FileNotFoundError(f"retained SQL session snapshot is missing: {path.name}")
                return str(path)
            path = self.root / (uuid4().hex + ".sqlite3")
            source = target = None
            try:
                # mode=ro refuses to recreate a missing/deleted session file.
                source = sqlite3.connect(Path(_session_path(session_id)).resolve().as_uri() + "?mode=ro", uri=True)
                target = sqlite3.connect(path)
                source.backup(target)
                target.close()
                target = None
                source.close()
                source = None
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?,?,?)", (*key, path.name, now))
            except BaseException:
                if target is not None:
                    target.close()
                if source is not None:
                    source.close()
                path.unlink(missing_ok=True)
                raise
            return str(path)
