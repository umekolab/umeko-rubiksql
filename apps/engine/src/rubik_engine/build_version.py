"""Ordered engine build identity, independent of the package release number.

Images bake a UTC build time beside this module. A source checkout uses its
latest Python source modification time, so restarting unchanged code keeps the
same identity. An explicit deployment override takes precedence over both.
"""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

_BUILD_FILE = Path(__file__).with_name(".build_version")
_SOURCE_ROOT = Path(__file__).parent.parent  # rubik_engine and the bundled rubiksql_hb core
_UTC_VERSION = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z")


@lru_cache(maxsize=1)
def get_build_version() -> str:
    """Return this process's stable identity; never generate a restart time."""
    override = os.environ.get("RUBIK_BUILD_VERSION", "").strip()
    if override:
        return override
    try:
        baked = _BUILD_FILE.read_text(encoding="utf-8").strip()
        if baked:
            return baked
    except OSError:
        pass
    latest = None
    for source in _SOURCE_ROOT.rglob("*.py"):
        if "__pycache__" in source.parts:
            continue
        try:
            modified = source.stat().st_mtime_ns
        except OSError:
            continue
        latest = modified if latest is None else max(latest, modified)
    if latest is None:
        return "unknown"
    return datetime.fromtimestamp(latest / 1_000_000_000, UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _ordered_time(version: str | None) -> datetime | None:
    if not isinstance(version, str) or not _UTC_VERSION.fullmatch(version):
        return None
    try:
        return datetime.fromisoformat(version.replace("Z", "+00:00"))
    except ValueError:
        return None


def is_older_build(recorded: str | None, current: str) -> bool:
    """Legacy missing versions are historical; unordered identities are not."""
    if not recorded:
        return True
    if recorded == current:
        return False
    previous_time, current_time = _ordered_time(recorded), _ordered_time(current)
    return previous_time is not None and current_time is not None and previous_time < current_time
