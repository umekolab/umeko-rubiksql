"""Durable outputs of one build; committed units survive engine replacement.

Keep this separate from the cross-build model cache: a new build must read the
database again, while a resumed job must reuse its own completed observations.
Connection credentials and live clients are never stored here.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import sqlite3
import uuid
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from ipaddress import IPv4Address, IPv6Address
from uuid import UUID


# Bound individual SQLite records far below SQLITE_MAX_LENGTH. The runtime
# limit may be lower (including tests), so leave half of it for record headers.
CHECKPOINT_CHUNK_BYTES = 8 * 1024 * 1024
_CHUNKS = "__rubik_checkpoint_chunks__"
_CHUNK_PREFIX = "__rubik_checkpoint_part__:"
_LOG = logging.getLogger(__name__)


def _pack(encoded: str, limit: int) -> tuple[str, list[bytes]]:
    raw = encoded.encode("utf-8")
    size = min(CHECKPOINT_CHUNK_BYTES, limit // 2)
    if size < 1:
        raise ValueError("checkpoint record limit too small")
    if len(raw) <= size:
        return encoded, []
    token = uuid.uuid4().hex
    parts = [raw[offset:offset + size] for offset in range(0, len(raw), size)]
    return json.dumps({_CHUNKS: token, "count": len(parts), "sha256": hashlib.sha256(raw).hexdigest()}), parts


def _unpack(encoded: str, fetch) -> str | None:
    if not encoded.startswith('{"' + _CHUNKS + '":'):
        return encoded
    marker = json.loads(encoded)
    # Digest-free markers from earlier builds remain readable. New markers
    # protect against same-count chunk changes as well as incomplete storage.
    if not isinstance(marker, dict) or set(marker) not in ({_CHUNKS, "count"}, {_CHUNKS, "count", "sha256"}):
        return encoded
    parts = fetch(marker[_CHUNKS])
    if len(parts) != marker["count"]:
        return None
    raw = b"".join(parts)
    if "sha256" in marker and hashlib.sha256(raw).hexdigest() != marker["sha256"]:
        return None
    return raw.decode("utf-8")


def _encode(value):
    if isinstance(value, datetime):
        kind, content = "datetime", value.isoformat()
    elif isinstance(value, date):
        kind, content = "date", value.isoformat()
    elif isinstance(value, time):
        kind, content = "time", value.isoformat()
    elif isinstance(value, Decimal):
        kind, content = "decimal", str(value)
    elif isinstance(value, bytes):
        kind, content = "bytes", base64.b64encode(value).decode("ascii")
    elif isinstance(value, timedelta):
        kind, content = "timedelta", [value.days, value.seconds, value.microseconds]
    elif isinstance(value, (UUID, IPv4Address, IPv6Address)):
        kind, content = type(value).__name__, str(value)
    else:
        raise TypeError(f"unsupported checkpoint value: {type(value).__name__}")
    return {"__rubik_checkpoint_type__": kind, "value": content}


def _decode(value):
    if set(value) != {"__rubik_checkpoint_type__", "value"}:
        return value
    kind, content = value["__rubik_checkpoint_type__"], value["value"]
    decoders = {"datetime": datetime.fromisoformat, "date": date.fromisoformat, "time": time.fromisoformat,
                "UUID": UUID, "IPv4Address": IPv4Address, "IPv6Address": IPv6Address,
                "decimal": Decimal, "bytes": base64.b64decode,
                "timedelta": lambda parts: timedelta(days=parts[0], seconds=parts[1], microseconds=parts[2])}
    return decoders[kind](content) if kind in decoders else value


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=_encode).encode()).hexdigest()


class BuildCheckpoint:
    def __init__(self, db, job_id: str, scope: str):
        self.db, self.job_id, self.scope = db, job_id, scope

    def child(self, name: str):
        return BuildCheckpoint(self.db, self.job_id, f"{self.scope}/{name}")

    def get(self, key: str, default=None):
        try:
            # Read manifest and chunks within one atomic WAL read snapshot without
            # blocking writers or holding any DB lock during JSON/SHA-256 decode.
            raw_parts: list[bytes] | None = None
            marker_dict: dict | None = None
            raw_value: str | None = None
            snap_ctx = getattr(self.db, "read_snapshot", None)
            if callable(snap_ctx):
                with snap_ctx() as conn:
                    row = conn.execute(
                        "SELECT value FROM job_checkpoints WHERE job_id=? AND scope=? AND key=?",
                        (self.job_id, self.scope, key),
                    ).fetchone()
                    if row is None:
                        return default
                    raw_value = row["value"]
                    if isinstance(raw_value, str) and raw_value.startswith('{"' + _CHUNKS + '":'):
                        parsed = json.loads(raw_value)
                        if isinstance(parsed, dict) and set(parsed) in ({_CHUNKS, "count"}, {_CHUNKS, "count", "sha256"}):
                            marker_dict = parsed
                            prefix = _CHUNK_PREFIX + marker_dict[_CHUNKS] + ":"
                            raw_parts = [
                                part["value"]
                                for part in conn.execute(
                                    "SELECT value FROM job_checkpoints WHERE job_id=? AND scope=? AND key GLOB ? ORDER BY key",
                                    (self.job_id, self.scope, prefix + "*"),
                                ).fetchall()
                            ]
            else:
                with self.db._lock:
                    row = self.db.one("SELECT value FROM job_checkpoints WHERE job_id=? AND scope=? AND key=?",
                                      (self.job_id, self.scope, key))
                    if row is None:
                        return default
                    raw_value = row["value"]
                    if isinstance(raw_value, str) and raw_value.startswith('{"' + _CHUNKS + '":'):
                        parsed = json.loads(raw_value)
                        if isinstance(parsed, dict) and set(parsed) in ({_CHUNKS, "count"}, {_CHUNKS, "count", "sha256"}):
                            marker_dict = parsed
                            prefix = _CHUNK_PREFIX + marker_dict[_CHUNKS] + ":"
                            raw_parts = [
                                part["value"]
                                for part in self.db.query(
                                    "SELECT value FROM job_checkpoints WHERE job_id=? AND scope=? AND key GLOB ? ORDER BY key",
                                    (self.job_id, self.scope, prefix + "*"),
                                )
                            ]
            if marker_dict is not None:
                if raw_parts is None or len(raw_parts) != marker_dict["count"]:
                    return default
                raw = b"".join(raw_parts)
                if "sha256" in marker_dict and hashlib.sha256(raw).hexdigest() != marker_dict["sha256"]:
                    return default
                encoded = raw.decode("utf-8")
            else:
                encoded = raw_value
            return json.loads(encoded, object_hook=_decode) if encoded is not None else default
        except (sqlite3.Error, ValueError, TypeError, MemoryError):
            _LOG.info("Progress checkpoint unavailable; unit will run again")
            return default

    def set(self, key: str, value) -> bool:
        try:
            encoded = json.dumps(value, ensure_ascii=False, default=_encode)
            with self.db._lock:
                limit = self.db._conn.getlimit(sqlite3.SQLITE_LIMIT_LENGTH)
            # Chunking and SHA-256 hashing run outside the SQLite write lock.
            encoded, parts = _pack(encoded, limit)
            token = json.loads(encoded)[_CHUNKS] if parts else None
            with self.db.tx() as cur:
                old = cur.execute("SELECT value FROM job_checkpoints WHERE job_id=? AND scope=? AND key=?",
                                  (self.job_id, self.scope, key)).fetchone()
                if old:
                    marker = json.loads(old["value"])
                    if isinstance(marker, dict) and _CHUNKS in marker:
                        cur.execute("DELETE FROM job_checkpoints WHERE job_id=? AND scope=? AND key GLOB ?",
                                    (self.job_id, self.scope, _CHUNK_PREFIX + marker[_CHUNKS] + ":*"))
                if parts and token is not None:
                    cur.executemany("INSERT INTO job_checkpoints(job_id,scope,key,value) VALUES (?,?,?,?)",
                        ((self.job_id, self.scope, f"{_CHUNK_PREFIX}{token}:{index:012d}", part)
                         for index, part in enumerate(parts)))
                cur.execute("INSERT OR REPLACE INTO job_checkpoints(job_id,scope,key,value) VALUES (?,?,?,?)",
                            (self.job_id, self.scope, key, encoded))
            return True
        except (sqlite3.Error, ValueError, TypeError, OverflowError, MemoryError):
            # Do not retain an older value as if the new unit had been saved.
            try:
                with self.db.tx() as cur:
                    old = cur.execute("SELECT value FROM job_checkpoints WHERE job_id=? AND scope=? AND key=?",
                                      (self.job_id, self.scope, key)).fetchone()
                    if old:
                        marker = json.loads(old["value"])
                        if isinstance(marker, dict) and _CHUNKS in marker:
                            cur.execute("DELETE FROM job_checkpoints WHERE job_id=? AND scope=? AND key GLOB ?",
                                        (self.job_id, self.scope, _CHUNK_PREFIX + marker[_CHUNKS] + ":*"))
                    cur.execute("DELETE FROM job_checkpoints WHERE job_id=? AND scope=? AND key=?",
                                (self.job_id, self.scope, key))
            except (sqlite3.Error, ValueError, TypeError, MemoryError):
                try:
                    self.db.execute("DELETE FROM job_checkpoints WHERE job_id=? AND scope=? AND key=?",
                                    (self.job_id, self.scope, key))
                except sqlite3.Error:
                    pass
            _LOG.info("Progress checkpoint not saved; unit will run again")
            return False

    def compute(self, key: str, operation):
        missing = object()
        value = self.get(key, missing)
        if value is missing:
            value = operation()
            self.set(key, value)
        return value

    def delete(self, key: str) -> None:
        """Invalidate one completed unit and its stored sample parts."""
        with self.db.tx() as cur:
            row = cur.execute("SELECT value FROM job_checkpoints WHERE job_id=? AND scope=? AND key=?",
                              (self.job_id, self.scope, key)).fetchone()
            if row:
                marker = json.loads(row["value"])
                if isinstance(marker, dict) and _CHUNKS in marker:
                    cur.execute("DELETE FROM job_checkpoints WHERE job_id=? AND scope=? AND key GLOB ?",
                                (self.job_id, self.scope, _CHUNK_PREFIX + marker[_CHUNKS] + ":*"))
            cur.execute("DELETE FROM job_checkpoints WHERE job_id=? AND scope=? AND key=?",
                        (self.job_id, self.scope, key))

    def discard_table(self, table: str) -> None:
        """Forget only this table's source observations after a change signal."""
        for scope in ("sampling", "enums", "statistics"):
            child = self.child(scope)
            rows = self.db.query("SELECT key FROM job_checkpoints WHERE job_id=? AND scope=?",
                                 (self.job_id, child.scope))
            for row in rows:
                key = row["key"]
                if not key.startswith("["):
                    continue
                parts = json.loads(key)
                if isinstance(parts, list) and table in parts[:2]:
                    child.delete(key)
