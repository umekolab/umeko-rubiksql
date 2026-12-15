"""SQLite：本机文件，只读 URI + CPU 时间预算。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import DatabaseOpenError, text
from ..guard import attach_sqlite, install_guard
from .base import BaseConnector, OpenContext, Prepared

__all__ = ["CONNECTOR"]

_PRAGMAS = ["PRAGMA query_only = ON", "PRAGMA busy_timeout = 6000"]


class SqliteConnector(BaseConnector):
    kind = "sqlite"
    source_info_sql = "SELECT sqlite_version()"
    source_product = "SQLite"
    error_codes = {"timeout": r"(?:^|OperationalError:\s*|\(sqlite3\.OperationalError\)\s*)interrupted\b"}

    def hb_config(self, ctx: OpenContext, p: Prepared) -> dict[str, Any]:
        raw = ctx.sqlite_path or text(ctx.connection, "path", required=True) or ""
        path = Path(raw).expanduser()
        if not path.is_file():
            raise DatabaseOpenError("SQLite 数据库文件不存在")
        path = path.resolve(strict=True)
        # HB 要求 file:// URI（原生路径会被当作数据库名解析）；autocreate=False 保证不会创建文件。
        return {"provider": "sqlite", "database": path.as_uri(), "autocreate": False, "pragmas": list(_PRAGMAS)}

    def install_guard(self, engine: Any, timeout_s: float, p: Prepared) -> Any:
        return install_guard(engine, timeout_s, attach_sqlite)


    def change_signals(self, reader: Any, name: str, schema: str | None) -> None:
        # Whole-file/WAL/schema counters also change for unrelated tables. Keep
        # this table's metadata only; SQLite has no cheap per-table data counter.
        quoted = reader.quote(reader.table_info.schema or "main")
        reader.record("table_metadata", f"SELECT type, rootpage, sql FROM {quoted}.sqlite_schema WHERE name=:name",
                      {"name": name}, ("type", "rootpage", "sql"))
        reader.missing.append("table_data_change_counter")

CONNECTOR = SqliteConnector()
