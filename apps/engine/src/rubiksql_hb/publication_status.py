"""Bounded durable operational evidence beside the authoritative release marker."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import stat
import tempfile
from typing import Any

from filelock import FileLock


def utcnow() -> str:
    """Return a UTC timestamp for nonsecret operation evidence."""
    return datetime.now(timezone.utc).isoformat()


class OperationLog:
    """Store only latest update/cleanup evidence, never a queue or routing authority.

    Args:
        state_file (Path): Authoritative publication marker; evidence uses fixed siblings.

    Notes:
        All writes preserve last-success evidence. Each file remains bounded;
        retention, leases and active routing are owned by Publication, not this log.
    """

    def __init__(self, state_file: Path) -> None:
        self.path = Path(str(state_file) + ".operations.json")
        self.lock = Path(str(state_file) + ".operations.lock")

    def read(self) -> dict[str, Any]:
        """Read atomic evidence without creating files or taking deployment locks."""
        self._check()
        if not self.path.exists():
            return {"format": 1, "last_success_at": None, "update": None, "cleanup": None}
        if self.path.stat().st_size > 32768:
            raise ValueError("publication operation evidence exceeds limit")
        value = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or value.get("format") != 1:
            raise ValueError("invalid publication operation evidence")
        return value

    def write(self, *, section: str = "update", success: bool = False, success_at: str | None = None, **evidence: Any) -> None:
        """Merge sanitized latest evidence, atomically preserving success timestamps.

        Args:
            section (str): ``update`` or ``cleanup``.
            success (bool): Advance last successful update time only after healthy activation.
            success_at (str | None): Original data-ready UTC time; recovery/rollback
                must not make old knowledge appear newly recomputed.
            **evidence (Any): JSON primitives; never pass credentials, SQL or raw exceptions.
        """
        if section not in {"update", "cleanup"}:
            raise ValueError("invalid publication evidence section")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._check()
        with FileLock(str(self.lock)):
            value = self.read()
            value[section] = {**(value.get(section) or {}), **evidence, "observed_at": utcnow()}
            if success:
                if success_at is not None and datetime.fromisoformat(success_at).tzinfo is None:
                    raise ValueError("publication success timestamp must be timezone aware")
                value["last_success_at"] = utcnow() if success_at is None else success_at
            payload = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
            if len(payload) > 32768:
                raise ValueError("publication operation evidence exceeds limit")
            descriptor, temporary = tempfile.mkstemp(prefix=self.path.name + ".", dir=self.path.parent)
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, self.path)
                directory = os.open(self.path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)

    def _check(self) -> None:
        for path in (self.path, self.lock):
            if path.exists() or path.is_symlink():
                metadata = path.lstat()
                if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                    raise ValueError("publication operation evidence must not alias other files")
