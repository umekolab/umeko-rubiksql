"""Server-side directory counts; rich column documents stay on the detail path."""
from __future__ import annotations


def directory_counts(ws, source_id: str, *, search: str = "", table_name: str | None = None):
    from ..hb.projected_rows import source_rows
    raw = getattr(ws, "_ws", None)
    backend = raw.backends.get("main") if raw is not None else None
    if getattr(backend, "identifier", None) == "sqlite":
        from sqlalchemy import and_, case, func, select
        with raw.context._lock, raw._lock, backend._lock:
            tables = backend.tables[ws.entities.Table.schema().entity_id]
            columns = backend.tables[ws.entities.Column.schema().entity_id]
            selected = select(tables.c.name).where(tables.c.db_id == source_id)
            configured = getattr(ws, "configured_table_names", None)
            if configured is not None:
                selected = selected.where(tables.c.name.in_(configured))
            if search:
                selected = selected.where(tables.c.name.icontains(search, autoescape=True))
            if table_name is not None:
                selected = selected.where(tables.c.name == table_name)
            total = backend.db.orm_execute(select(func.count()).select_from(selected.subquery()), readonly=True).to_dicts()[0]
            metadata = columns.c.knowledge_metadata
            metadata = case((func.json_type(metadata) == "text", func.json_extract(metadata, "$")), else_=metadata)
            source = func.coalesce(func.json_extract(metadata, "$.description_source"), "")
            # Same source precedence as source_tables: explicitly supplied meaning
            # wins over a stale llm marker; profile_fallback never counts as human.
            import re
            from ..knowledge.table_descriptions import _GENERATED_PREFIXES, _SAMPLING_LABEL, _RELATION_OBSERVATIONS, _EVIDENCE_PREFIXES
            generated = "(?m)^\\s*(?:" + "|".join(re.escape(prefix) for prefix in (*_GENERATED_PREFIXES, *_EVIDENCE_PREFIXES)) + ")"
            fallback = (source == "profile_fallback") | columns.c.desc.regexp_match(generated) | columns.c.desc.regexp_match("(?m)^\\s*" + _SAMPLING_LABEL.pattern.removeprefix("^")) | columns.c.desc.regexp_match("(?m)^\\s*" + _RELATION_OBSERVATIONS.pattern.removeprefix("^")) | columns.c.desc.regexp_match(r'^Column "[^\n]+"; declared type |^Rows: |^Distinct non-null values: ')
            documented = (func.coalesce(func.json_extract(metadata, "$.description"), "") != "") | (func.coalesce(func.json_extract(metadata, "$.meaning"), "") != "")
            supplied = and_(func.length(func.trim(columns.c.desc)) > 0,
                            (source == "admin_manual") | documented | ((source != "llm") & ~fallback))
            statement = select(columns.c.table_name, func.count().label("columns"),
                               func.sum(case((supplied, 1), else_=0)).label("described"))\
                .where(columns.c.db_id == source_id, columns.c.table_name.in_(selected)).group_by(columns.c.table_name)
            counts = backend.db.orm_execute(statement, readonly=True).to_dicts()
            return next(iter(total.values())), {row["table_name"]: (row["columns"], row["described"]) for row in counts}
    identities = source_rows(ws, ws.entities.Table, source_id, ["name"], search=search,
                             equal={"name": table_name} if table_name is not None else None)
    names = {row["name"] for row in identities}
    counts = {}
    from ..knowledge.table_descriptions import is_fallback_description
    for row in source_rows(ws, ws.entities.Column, source_id, ["table_name", "desc", "knowledge_metadata"], members={"table_name": names}):
        metadata = row.get("knowledge_metadata") or {}
        source = metadata.get("description_source")
        human = bool(str(row.get("desc") or "").strip()) and (source == "admin_manual" or not is_fallback_description(row) and (source != "llm" or metadata.get("description") or metadata.get("meaning")))
        count, described = counts.get(row["table_name"], (0, 0))
        counts[row["table_name"]] = (count + 1, described + int(bool(human)))
    return len(identities), counts
