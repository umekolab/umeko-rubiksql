"""SQLite：本机文件，不走网络；会话中间表只有它有。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .fields import short_path
from .model import AllowlistStyle, Capabilities, FieldDef, KindDef, SqlTraits

__all__ = ["KIND"]

_SUFFIXES = {".sqlite", ".db", ".sqlite3", ".db3", ""}


def _path_valid(value: Any, _label: str) -> str | None:
    path = str(value).strip()
    if "\x00" in path:
        return "SQLite 文件路径不合法"
    if Path(path).suffix.lower() not in _SUFFIXES:
        return "SQLite 文件扩展名应为 .sqlite / .db / .sqlite3"
    return None


KIND = KindDef(
    kind="sqlite",
    label="SQLite",
    family="file",
    remote=False,
    fields=(FieldDef("path", "path", required=True, label="文件路径", valid=_path_valid),),
    sql=SqlTraits(sqlglot_dialect="sqlite", identifier_quote='"', core_identifier_dialect="sqlite", scope_provider="sqlite",
                  case_insensitive_names=True, identifier_case='insensitive', ascii_bare_identifiers=False, limit_style="limit",
                  extract=False),
    caps=Capabilities(schema_levels=1, temp_tables=True, change_signals=True),
    allowlist=AllowlistStyle(levels=1, case_sensitive=False),
    steps=("resolve", "tcp", "handshake", "session", "database", "scope"),
    target=lambda v, _port, _tls: short_path(str(v.get("path") or "")),
    default_name=lambda v: Path(str(v.get("path") or "")).stem or "SQLite 数据库",
)
