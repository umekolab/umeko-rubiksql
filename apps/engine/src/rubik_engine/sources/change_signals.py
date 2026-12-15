"""Cheap metadata hints that invalidate cached table readings when they differ.

These are not proofs of unchanged data. Missing/NULL/unsupported metadata is
recorded separately and does not by itself forbid bounded-age reuse. Queries
never count or scan source-table rows or enumerate Hive partitions.
"""

from __future__ import annotations

from typing import Any

import sqlalchemy as sa


class SignalReader:
    """连接器读变化信号用的工具：执行一条元数据查询、按字段记值；不可用的记进 ``missing``，原始错误不外泄。"""

    def __init__(self, handle, connection, table_info, values, missing, errors):
        self.handle = handle
        self.connection = connection
        self.table_info = table_info
        self.values, self.missing, self.errors = values, missing, errors

    def quote(self, name: str) -> str:
        return self.handle.engine.dialect.identifier_preparer.quote(name)

    def query(self, label: str, sql: str, params: dict | None = None, *, max_rows: int = 1) -> list[dict]:
        handle, missing = self.handle, self.missing
        try:
            # DatabaseHandle has no parameters argument. SQLAlchemy's dialect
            # compiler quotes bound literals correctly while keeping its guarded
            # execution/timeout/cancellation path intact.
            statement = sa.text(sql)
            if params:
                statement = statement.bindparams(**params)
                sql = str(statement.compile(dialect=handle.engine.dialect, compile_kwargs={"literal_binds": True}))
            result = handle.execute(sql, max_rows=max_rows)
            if result.error is not None:
                raise result.error
            if result.truncated:
                missing.append(f"{label}:truncated")
            rows = [{str(key).casefold(): value for key, value in row.items()} for row in result.rows]
            if not rows:
                missing.append(f"{label}:no_record")
            return rows
        except Exception as exc:  # noqa: BLE001 —— 元数据不可用是诊断，原始错误可能含凭据
            # A cancellation or pause remains control flow, not missing metadata.
            from ..knowledge.builder import BuildCancelled
            from ..knowledge.pause import BuildInterrupted

            current: BaseException | None = exc
            seen: set[int] = set()
            while current is not None and id(current) not in seen:
                seen.add(id(current))
                if isinstance(current, (BuildCancelled, BuildInterrupted)):
                    raise
                current = getattr(current, "orig", None) or current.__cause__ or current.__context__
            self.errors.append({"signal": label, "error_type": type(exc).__name__})
            missing.append(f"{label}:failed")
            return []

    def record(self, label: str, sql: str, params: dict, fields: tuple[str, ...]) -> None:
        rows = self.query(label, sql, params)
        row = rows[0] if rows else {}
        for key in fields:
            self.values[key] = row.get(key)
            if self.values[key] is None:
                self.missing.append(key)


def read_change_signals(handle, spec, table_info) -> dict[str, Any]:
    """Read only source metadata; preserve no credentials or raw driver errors. 每种类型读什么由连接器决定。"""
    from ..hb.database.connectors import CONNECTORS

    kind = spec.kind
    out: dict[str, Any] = {"kind": kind, "is_view": bool(table_info.is_view),
                           "values": {}, "missing": [], "errors": []}
    if table_info.is_view:
        out["missing"].append("view_always_read")
        return out
    # MySQL TABLES is read once with the structure. Keep the exact same signal
    # fields, NULL diagnostics and serialized values without per-table queries.
    metadata = getattr(table_info, "source_change", None)
    if metadata is not None:
        out["values"] = dict(metadata)
        out["missing"] = [key for key, value in metadata.items() if value is None]
        return out
    schema = table_info.schema or spec.connection.get("database") or spec.connection.get("schema")
    reader = SignalReader(handle, spec.connection, table_info, out["values"], out["missing"], out["errors"])
    CONNECTORS[kind].change_signals(reader, table_info.name, schema)
    return out
