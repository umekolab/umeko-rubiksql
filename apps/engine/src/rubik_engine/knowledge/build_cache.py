"""What a build already paid a model for, kept beside the source's versions.

A build that fails at the description or embedding step used to throw away every answer it had
already received; the next attempt asked for all of them again. Each answer is written here the
moment it arrives, keyed by what was asked (the evidence offered, the text embedded), so a repeat
build over unchanged structure only asks for what is new. The file lives in the source directory,
outside any version, and goes away with the source.
"""
from __future__ import annotations

import array
import hashlib
import json
import sqlite3
import threading
from pathlib import Path

CACHE_FILE = "build-cache.sqlite"


def _digest(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


class BuildCache:
    def __init__(self, source_dir: Path) -> None:
        source_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(source_dir / CACHE_FILE, check_same_thread=False)
        self._db.executescript(
            "PRAGMA journal_mode=WAL;"
            "CREATE TABLE IF NOT EXISTS selections (key TEXT PRIMARY KEY, texts TEXT NOT NULL);"
            "CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, dimension INTEGER NOT NULL, vector BLOB NOT NULL);"
            "CREATE TABLE IF NOT EXISTS names (key TEXT PRIMARY KEY, picked TEXT);"
            "CREATE TABLE IF NOT EXISTS pending_descriptions (kind TEXT NOT NULL, table_name TEXT NOT NULL, column_name TEXT NOT NULL, PRIMARY KEY(kind, table_name, column_name));"
        )

    # ---- description evidence chosen by the model ----

    @staticmethod
    def selection_key(kind: str, table: str, column: str | None, allowed_texts: list[str]) -> str:
        # The offered evidence is the whole question: same texts, same answer. IDs are per-request and not used.
        return _digest("selection", kind, table, column, sorted(allowed_texts))

    def selection(self, key: str) -> list[str] | None:
        with self._lock:
            row = self._db.execute("SELECT texts FROM selections WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def remember_selection(self, key: str, texts: list[str]) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO selections (key, texts) VALUES (?, ?)", (key, json.dumps(texts, ensure_ascii=False)))
            self._db.commit()

    # ---- table / column names the model matched against the database ----

    def description_pending(self, kind: str, table: str, column: str | None) -> bool:
        with self._lock:
            return self._db.execute(
                "SELECT 1 FROM pending_descriptions WHERE kind=? AND table_name=? AND column_name=?",
                (kind, table, column or ""),
            ).fetchone() is not None

    def set_description_pending(self, kind: str, table: str, column: str | None, pending: bool) -> None:
        """Persist retry intent independently of evidence changes and version reuse."""
        with self._lock:
            if pending:
                self._db.execute("INSERT OR IGNORE INTO pending_descriptions VALUES (?, ?, ?)", (kind, table, column or ""))
            else:
                self._db.execute("DELETE FROM pending_descriptions WHERE kind=? AND table_name=? AND column_name=?", (kind, table, column or ""))
            self._db.commit()

    @staticmethod
    def name_key(kind: str, table: str | None, given: str, candidates: list[str], context: str = "") -> str:
        # context 是模型看到的其余材料（说明里的描述、数据库注释 / 类型 / 样例）：材料变了答案可能变，要重新问
        return _digest("name", 2, kind, table, given, candidates, context)

    def name(self, key: str) -> tuple[bool, str | None]:
        """(是否问过, 模型选的名字或 None)。问过且答「没有对应」也算问过，不再重复问。"""
        with self._lock:
            row = self._db.execute("SELECT picked FROM names WHERE key = ?", (key,)).fetchone()
        return (True, row[0]) if row else (False, None)

    def remember_name(self, key: str, picked: str | None) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO names (key, picked) VALUES (?, ?)", (key, picked))
            self._db.commit()

    # ---- embeddings ----

    @staticmethod
    def vector_key(model: str, dimension: int, text: str) -> str:
        return _digest("vector", model, dimension, text)

    def vector(self, key: str, dimension: int) -> list[float] | None:
        with self._lock:
            row = self._db.execute("SELECT vector FROM vectors WHERE key = ? AND dimension = ?", (key, dimension)).fetchone()
        if not row:
            return None
        values = array.array("f")
        values.frombytes(row[0])
        return values.tolist()

    def remember_vector(self, key: str, vector: list[float]) -> None:
        blob = array.array("f", vector).tobytes()
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO vectors (key, dimension, vector) VALUES (?, ?, ?)", (key, len(vector), blob))
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()
