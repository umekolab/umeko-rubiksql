"""Cross-build raw table observations, published only after version activation.

The active knowledge version remains the authority across builds. A continuation
may also reuse its own unpublished candidate. Observation times are retained.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from functools import wraps
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .checkpoint import _decode, _encode, _pack, _unpack


_ORIGIN = "__rubik_table_readings_origin__"
_REFERENCE = "__rubik_table_readings_reference__"
_REFERENCE_PREFIX = '{"' + _REFERENCE + '":'
_CHUNKS = "__rubik_checkpoint_chunks__"
_LOG = logging.getLogger(__name__)
_CACHE_ERRORS = (sqlite3.Error, ValueError, TypeError, KeyError, OverflowError, MemoryError)


def _optional(default=None):
    """Cache I/O may miss, but must not fail the source build."""
    def decorate(operation):
        @wraps(operation)
        def call(*args, **kwargs):
            try:
                return operation(*args, **kwargs)
            except _CACHE_ERRORS as exc:
                _LOG.warning("Table readings cache unavailable (%s)", type(exc).__name__)
                return default() if callable(default) else default
        return call
    return decorate


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=_encode)


def _load(value: str) -> Any:
    return json.loads(value, object_hook=_decode)


def _time(value: Any) -> datetime | None:
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def _complete(readings: dict) -> bool:
    return (readings.get("complete") is True and not readings.get("failed")
            and not readings.get("error") and not readings.get("errors")
            and _time(readings.get("observed_at")) is not None)


def _changed(before: dict, after: dict) -> bool:
    """Every known non-NULL value difference invalidates; missing is diagnostic."""
    old = before.get("values", before)
    new = after.get("values", after)
    if not isinstance(old, dict) or not isinstance(new, dict):
        return False
    ignored = {"missing", "errors", "is_view"}
    for key in old.keys() & new.keys() - ignored:
        left, right = old[key], new[key]
        if left is None or right is None:
            continue
        if left != right:
            return True
    return False


class TableReadings:
    """Source-local cache; this file never changes engine.db/build-cache.sqlite."""

    def __init__(self, source_dir: str | Path):
        self.path = Path(source_dir) / "table-readings.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS table_readings (
                version TEXT NOT NULL, table_name TEXT NOT NULL,
                signature TEXT NOT NULL, signals TEXT NOT NULL, readings TEXT NOT NULL,
                PRIMARY KEY (version, table_name)
            );
            CREATE TABLE IF NOT EXISTS cache_state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS job_intents (
                job_id TEXT PRIMARY KEY, reuse INTEGER NOT NULL, reason TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS table_reading_chunks (
                token TEXT NOT NULL, part INTEGER NOT NULL, value BLOB NOT NULL,
                PRIMARY KEY (token, part)
            );
        """)
        self._db.commit()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        self._db.close()

    def _fetch(self, token):
        return [row[0] for row in self._db.execute(
            "SELECT value FROM table_reading_chunks WHERE token=? ORDER BY part", (token,))]

    def _resolve(self, encoded):
        value = _unpack(encoded, self._fetch)
        return _load(value) if value is not None else None

    def _discard(self, version, table):
        row = self._db.execute("SELECT signals,readings FROM table_readings WHERE version=? AND table_name=?",
                               (version, table)).fetchone()
        if row:
            for encoded in row:
                manifest = json.loads(encoded)
                if isinstance(manifest, dict) and _CHUNKS in manifest:
                    self._db.execute("DELETE FROM table_reading_chunks WHERE token=?", (manifest[_CHUNKS],))
        self._db.execute("DELETE FROM table_readings WHERE version=? AND table_name=?", (version, table))

    def has_published_readings(self, active_version: str | int | None) -> bool:
        """Check for previous activated observations without loading sample blobs."""
        return active_version is not None and self._db.execute(
            "SELECT 1 FROM table_readings WHERE version=? AND EXISTS "
            "(SELECT 1 FROM cache_state WHERE key='promoted_version' AND value=?) LIMIT 1",
            (str(active_version), str(active_version)),
        ).fetchone() is not None

    def _origin(self, version: str, table: str, signature: str) -> dict | None:
        """Find the raw row without transferring its potentially large blob."""
        visited: set[tuple[str, str]] = set()
        while (str(version), table) not in visited:
            version = str(version)
            visited.add((version, table))
            row = self._db.execute(
                "SELECT signature, CASE WHEN substr(readings,1,?)=? THEN readings END AS reference "
                "FROM table_readings WHERE version=? AND table_name=?",
                (len(_REFERENCE_PREFIX), _REFERENCE_PREFIX, version, table),
            ).fetchone()
            if row is None or row["signature"] != signature:
                return None
            if row["reference"] is None:
                return {"version": version, "table": table}
            origin = _load(row["reference"])[_REFERENCE]
            version, table = str(origin["version"]), origin["table"]
        return None

    def _read(self, version: str, table: str, signature: str, encoded: str) -> tuple[dict, dict] | None:
        saved = self._resolve(encoded)
        if not isinstance(saved, dict):
            return None
        if _REFERENCE not in saved:
            return saved, {"version": str(version), "table": table}
        origin = saved[_REFERENCE]
        origin = self._origin(str(origin["version"]), origin["table"], signature)
        if origin is None:
            return None
        row = self._db.execute("SELECT readings FROM table_readings WHERE version=? AND table_name=?",
                               (origin["version"], origin["table"])).fetchone()
        saved = self._resolve(row["readings"]) if row else None
        return (saved, origin) if isinstance(saved, dict) else None

    @_optional()
    def lookup(self, table: str, signature: str, signals: dict, *, active_version: str | None,
               max_age_days: float, now: datetime | None = None, candidate_version: str | int | None = None) -> dict | None:
        if candidate_version is not None:
            cached = self._lookup_version(table, signature, signals, str(candidate_version), max_age_days, now)
            if cached is not None:
                return cached
        if not active_version or signals.get("is_view") or max_age_days < 0:
            return None
        published = self._db.execute("SELECT value FROM cache_state WHERE key='promoted_version'").fetchone()
        if published is None or published["value"] != str(active_version):
            return None
        return self._lookup_version(table, signature, signals, str(active_version), max_age_days, now)

    def _lookup_version(self, table, signature, signals, active_version, max_age_days, now):
        if signals.get("is_view") or max_age_days < 0:
            return None
        row = self._db.execute(
            "SELECT signature,signals,readings FROM table_readings WHERE version=? AND table_name=?",
            (active_version, table),
        ).fetchone()
        if row is None or row["signature"] != signature:
            return None
        resolved = self._read(str(active_version), table, signature, row["readings"])
        if resolved is None:
            return None
        saved, origin = resolved
        previous_signals = self._resolve(row["signals"])
        if not isinstance(previous_signals, dict):
            return None
        if not _complete(saved) or saved.get("is_view") or previous_signals.get("is_view") or _changed(previous_signals, signals):
            return None
        observed, current = _time(saved["observed_at"]), _time(now or datetime.now(timezone.utc))
        if current is None or observed is None or not timedelta(0) <= current - observed <= timedelta(days=max_age_days):
            return None
        # Each call decodes a fresh independent object; consumers may add fields.
        saved["reuse"] = True
        saved[_ORIGIN] = origin
        return saved

    def stage(self, version: str, table: str, signature: str, signals: dict, readings: dict) -> bool:
        try:
            return self._stage(version, table, signature, signals, readings)
        except _CACHE_ERRORS as exc:
            _LOG.warning("Table readings cache unavailable (%s)", type(exc).__name__)
            try:
                with self._db:
                    self._discard(version, table)
            except _CACHE_ERRORS:
                # Legacy oversized inline rows can fail SELECT under a reduced
                # runtime limit. Removing the row itself still invalidates them.
                try:
                    with self._db:
                        self._db.execute("DELETE FROM table_readings WHERE version=? AND table_name=?", (version, table))
                except sqlite3.Error as cleanup:
                    _LOG.warning("Table readings cache unavailable (%s)", type(cleanup).__name__)
            return False

    def _stage(self, version: str, table: str, signature: str, signals: dict, readings: dict) -> bool:
        if not _complete(readings) or readings.get("is_view") or signals.get("is_view"):
            # If a table previously completed within this version is now known to
            # be incomplete, it must not survive as an apparently valid result.
            with self._db:
                self._discard(version, table)
            return False
        origin = readings.get(_ORIGIN) if readings.get("reuse") else None
        if isinstance(origin, dict) and "version" in origin and "table" in origin:
            origin = self._origin(str(origin["version"]), origin["table"], signature)
        else:
            origin = None
        # Re-saving a candidate's own observation must not turn it into a
        # reference to itself, which would lose the only raw copy.
        if origin == {"version": str(version), "table": table}:
            origin = None
        # A reused observation is stored once: each activated version points
        # directly to the original fresh row, never to the preceding reference.
        stored = {_REFERENCE: origin} if origin is not None else {key: value for key, value in readings.items() if key != _ORIGIN}
        if readings.get("reuse"):
            previous = self._db.execute(
                "SELECT signals FROM table_readings WHERE table_name=? AND signature=? "
                "AND version=(SELECT value FROM cache_state WHERE key='promoted_version')",
                (table, signature),
            ).fetchone()
            if previous is not None:
                previous = self._resolve(previous["signals"])
                if not isinstance(previous, dict):
                    raise ValueError("incomplete cached signals")
                old_values, current_values = previous.get("values", previous), signals.get("values", signals)
                if isinstance(old_values, dict) and isinstance(current_values, dict):
                    retained = {key: value for key, value in old_values.items()
                                if value is not None and key not in {"missing", "errors", "is_view", "kind"}}
                    retained.update({key: value for key, value in current_values.items()
                                     if value is not None or key not in retained})
                    # Only known values carry forward; diagnostic fields describe
                    # this attempt, even when the metadata query failed.
                    signals = ({**signals, "values": retained} if "values" in previous or "values" in signals
                               else {**signals, **retained})
        encoded_signals, encoded_readings = _dump(signals), _dump(stored)
        # SQLite limits the whole record, not just each TEXT/BLOB cell.
        limit = self._db.getlimit(sqlite3.SQLITE_LIMIT_LENGTH) // 3
        packed = [_pack(value, limit) for value in (encoded_signals, encoded_readings)]
        with self._db:
            self._discard(version, table)
            for encoded, chunks in packed:
                if chunks:
                    token = json.loads(encoded)[_CHUNKS]
                    self._db.executemany("INSERT INTO table_reading_chunks VALUES (?,?,?)",
                                         ((token, part, chunk) for part, chunk in enumerate(chunks)))
            self._db.execute("INSERT OR REPLACE INTO table_readings VALUES (?,?,?,?,?)",
                             (version, table, signature, packed[0][0], packed[1][0]))
        return True

    @_optional()
    def promote(self, version: str) -> None:
        """Call only after the knowledge catalog successfully activates version."""
        with self._db:
            self._db.execute("INSERT OR REPLACE INTO cache_state VALUES ('promoted_version',?)", (version,))

    def carry_forward(self, previous: int, version: int) -> None:
        """Keep existing observations when only the embedding model changed."""
        if not self.has_published_readings(previous):
            return
        previous, version = str(previous), str(version)
        rows = self._db.execute("SELECT table_name,signature,signals,readings FROM table_readings WHERE version=?", (previous,))
        for row in rows:
            decoded = self._read(previous, row["table_name"], row["signature"], row["readings"])
            signals = self._resolve(row["signals"])
            if decoded is not None and isinstance(signals, dict):
                saved, origin = decoded
                self.stage(version, row["table_name"], row["signature"], signals, {**saved, "reuse": True, _ORIGIN: origin})
        self.promote(version)

    def discard_candidate(self, version: str | int) -> None:
        """Remove unpublished rows and their sample parts, preserving active data."""
        version = str(version)
        active = self._db.execute("SELECT value FROM cache_state WHERE key='promoted_version'").fetchone()
        if active is not None and active["value"] == version:
            return
        with self._db:
            names = self._db.execute("SELECT table_name FROM table_readings WHERE version=?", (version,)).fetchall()
            for row in names:
                self._discard(version, row["table_name"])

    @_optional(0)
    def candidate_bytes(self, version: str | int) -> int:
        """Serialized retained payload bytes, excluding shared SQLite overhead."""
        size = 0
        for row in self._db.execute("SELECT signals,readings FROM table_readings WHERE version=?", (str(version),)):
            for encoded in row:
                size += len(encoded.encode("utf-8"))
                marker = json.loads(encoded)
                if isinstance(marker, dict) and _CHUNKS in marker:
                    size += self._db.execute("SELECT coalesce(sum(length(value)),0) FROM table_reading_chunks WHERE token=?",
                                             (marker[_CHUNKS],)).fetchone()[0]
        return size

    @_optional(dict)
    def table_times(self, version: str) -> dict[str, str]:
        """Observation dates for version metadata, including a version being built."""
        result: dict[str, str] = {}
        for row in self._db.execute("SELECT table_name,signature,readings FROM table_readings WHERE version=?", (version,)):
            resolved = self._read(str(version), row["table_name"], row["signature"], row["readings"])
            if resolved is None:
                continue
            readings, _ = resolved
            if _complete(readings):
                value = readings["observed_at"]
                result[row["table_name"]] = value.isoformat() if isinstance(value, datetime) else value
        return result

    @_optional()
    def set_job_intent(self, job_id: str, reuse: bool, reason: str) -> None:
        """Freeze the original trigger once; recovery cannot silently change it."""
        with self._db:
            self._db.execute("INSERT OR IGNORE INTO job_intents VALUES (?,?,?)", (job_id, int(reuse), reason))

    @_optional()
    def job_intent(self, job_id: str) -> dict | None:
        row = self._db.execute("SELECT reuse,reason FROM job_intents WHERE job_id=?", (job_id,)).fetchone()
        return {"reuse": bool(row["reuse"]), "reason": row["reason"]} if row else None
