"""Narrow read projection for the product's pinned HB main SQLite backend.

HB public Query.select currently projects after full row decoding. Catalog
reads need only their declared fields, so use the existing backend table and
side-field expressions before decoding, without changing HB or stored data.
Unexpected backends/field routes keep the existing public query behavior.
"""
from __future__ import annotations

from typing import Any


def _json_projection(expression: Any, fields: dict[str, Any], *, wrapped: bool = True) -> Any:
    """Select named object members in SQLite, before HB materializes rich JSON."""
    from sqlalchemy import case, func, select

    root = case((func.json_type(expression) == "text", func.json_extract(expression, "$")), else_=expression) if wrapped else expression
    items = func.json_each(root).table_valued("key", "value", "type").alias()
    encoded = case((items.c.type == "text", func.json_quote(items.c.value)),
                   (items.c.type == "null", "null"), (items.c.type == "true", "true"),
                   (items.c.type == "false", "false"), else_=items.c.value)
    nested = [(items.c.key == key, _json_projection(items.c.value, children, wrapped=False))
              for key, children in fields.items() if children is not None]
    if nested:
        encoded = case(*nested, else_=encoded)
    projected = select(func.json_group_object(items.c.key, func.json(encoded))).where(items.c.key.in_(fields)).scalar_subquery()
    return case((root.is_(None), None), (func.json_type(root) == "null", None), else_=projected)


def _project_object(value: Any, fields: dict[str, Any]) -> Any:
    if not isinstance(value, dict):
        return value
    return {key: _project_object(value[key], children) if children is not None else value[key]
            for key, children in fields.items() if key in value}


def source_rows(workspace: Any, entity: type, source_id: str, fields: list[str], *,
                equal: dict[str, Any] | None = None, members: dict[str, set[str]] | None = None,
                json_fields: dict[str, dict[str, Any]] | None = None,
                defer_profile_descriptions: bool = False, order_by: str | None = None,
                offset: int = 0, limit: int | None = None, search: str = "") -> list[dict[str, Any]]:
    configured = getattr(workspace, "configured_table_names", None)
    if configured is not None:
        if entity.__name__ == "DatabaseEntity" and workspace.configured_restricted:
            return []
        if entity.__name__ in {"TableEntity", "ColumnEntity", "EnumValueEntity", "SynonymEntity"}:
            field = "name" if entity.__name__ == "TableEntity" else "table_name"
            members = dict(members or {})
            members[field] = set(configured) if field not in members else set(configured) & members[field]
    where = {"db_id": {"$eq": source_id}, **{name: {"$eq": value} for name, value in (equal or {}).items()},
             **{name: {"$in": sorted(values)} for name, values in (members or {}).items()}}
    def fallback():
        rows = workspace.rows(entity, where, select=fields)
        if search:
            rows = [row for row in rows if search.casefold() in str(row.get("name", "")).casefold()]
        if order_by:
            rows = sorted(rows, key=lambda row: row.get(order_by) or "")
        rows = rows[offset:offset + limit if limit is not None else None]
        if defer_profile_descriptions:
            rows = [dict(row) for row in rows]
            for row in rows:
                metadata = row.get("knowledge_metadata") or {}
                deferred = (metadata.get("description_source") == "profile_fallback" and not metadata.get("description")
                            and not metadata.get("meaning") and bool(str(row.get("desc") or "").strip()))
                row["_description_deferred"] = deferred
                if deferred:
                    row["desc"] = ""
        return [{**row, **{name: _project_object(row[name], selected) for name, selected in (json_fields or {}).items() if name in row}}
                for row in rows] if json_fields else rows

    raw = getattr(workspace, "_ws", None)
    backend = raw.backends.get("main") if raw is not None else None
    if getattr(backend, "identifier", None) != "sqlite":
        return fallback()

    from sqlalchemy import select
    from heavenbase.backends.sql.base import _side_present_column

    schema = entity.schema()
    with raw.context._lock, raw._lock, backend._lock:
        table = backend.tables.get(schema.entity_id)
        side = backend._side_specs.get(schema.entity_id, {})
        filter_fields = {"db_id", *(equal or {}), *(members or {})}
        if table is None or any(name not in table.c for name in filter_fields) or any(name not in table.c and name not in side for name in fields):
            return fallback()
        expressions = []
        deferred = None
        if defer_profile_descriptions:
            if "desc" not in table.c or "knowledge_metadata" not in table.c:
                return fallback()
            from sqlalchemy import and_, case, func
            metadata = table.c.knowledge_metadata
            metadata = case((func.json_type(metadata) == "text", func.json_extract(metadata, "$")), else_=metadata)
            # Only the builder's explicit copied-profile marker is deferred.
            # Supplied descriptions/meanings and unmarked legacy text stay inline.
            deferred = and_(func.json_extract(metadata, "$.description_source") == "profile_fallback",
                            func.coalesce(func.json_extract(metadata, "$.description"), "") == "",
                            func.coalesce(func.json_extract(metadata, "$.meaning"), "") == "",
                            func.length(func.trim(table.c.desc)) > 0)
            expressions.append(deferred.label("_description_deferred"))
        for name in fields:
            if name in (json_fields or {}):
                if name not in table.c:
                    return fallback()
                expressions.append(_json_projection(table.c[name], json_fields[name]).label(name))
            elif name in side:
                expressions.append(side[name].json_expr(table, backend.db.dialect, resolver=backend.module_resolver))
                present = _side_present_column(name)
                if present in table.c:
                    expressions.append(table.c[present])
            elif name == "desc" and deferred is not None:
                expressions.append(case((deferred, ""), else_=table.c[name]).label(name))
            else:
                expressions.append(table.c[name])
        statement = select(*expressions).where(table.c.db_id == source_id).order_by(table.c[order_by or "object_id"])
        for name, value in (equal or {}).items():
            statement = statement.where(table.c[name] == value)
        for name, values in (members or {}).items():
            statement = statement.where(table.c[name].in_(sorted(values)))
        if search:
            statement = statement.where(table.c.name.icontains(search, autoescape=True))
        if offset:
            statement = statement.offset(offset)
        if limit is not None:
            statement = statement.limit(limit)
        rows = backend.db.orm_execute(statement, readonly=True).to_dicts()
        decoded = []
        for row in rows:
            item = {}
            for name in fields:
                value = row.get(name)
                if name in side:
                    value = None if row.get(_side_present_column(name)) == 0 else side[name].decode(value)
                field = schema.get(name)
                item[name] = value if field is None or (value is None and not field.required) else field.dtype.decode(value)
            if deferred is not None:
                item["_description_deferred"] = bool(row.get("_description_deferred"))
            decoded.append(item)
        return decoded
