"""Display-only SQL call metadata; never opens a source or rewrites the query."""

from __future__ import annotations

from typing import Any

import sqlglot
from rubiksql_hb.tools import sql as main_sql
from sqlglot import exp

from ..hb.main_runtime import relation_id
from ..sources.guard import folds_upper
from ..sources.kinds import get as get_kind, local_file
from ..sources.kinds.engine import resolve as resolve_trait
from .scope import Scope

SQL_TOOLS = frozenset({"run_sql", "run_sql_base", "submit_final_sql", "save_sql_as_table"})


def sql_timeout_s(source, name: str) -> float:
    """Use the same source/core limits as SQL execution and timeout guidance."""
    if not local_file(source.kind):
        return float(source.spec.connection.get("query_timeout_s") or source.sql_timeout_s)
    return float(main_sql._SQL_TIMEOUT_SEC)


def _relation_kind(source, tables: list[exp.Table], dialect: str) -> str:
    """Read one matched relation's recorded kind from the existing knowledge catalog."""
    upper = folds_upper(dialect)  # 未加引号的名字折大写（Oracle）
    try:
        matched = {}
        for table in tables:
            if table.catalog:
                return "unknown"
            parts = [part.name.upper() if upper and not part.args.get("quoted") else part.name
                     for part in table.parts]
            candidates = source.match_visible(".".join(parts))
            if len(candidates) != 1:
                return "unknown"
            candidate = candidates[0]
            matched[(candidate.schema, candidate.name)] = candidate
        if len(matched) != 1:
            return "unknown"
        target = next(iter(matched.values()))
        rows = source.ws.rows(source.ws.entities.Table,
                              {"db_id": {"$eq": source.id}, "name": {"$eq": relation_id(target)}},
                              select=["knowledge_metadata"], limit=2)
        if len(rows) == 1:
            is_view = (rows[0].get("knowledge_metadata") or {}).get("statistics", {}).get("is_view")
            if isinstance(is_view, bool):
                return "view" if is_view else "table"
    except Exception:  # Missing/unavailable catalog metadata is only a display limitation.
        pass
    return "unknown"


def _brief(sql: str, dialect: str, source) -> dict[str, Any]:
    statements = [statement for statement in sqlglot.parse(sql, read=dialect) if statement is not None]
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        raise ValueError("not a single query")
    root = statements[0]
    ctes = {cte.alias_or_name.casefold() for cte in root.find_all(exp.CTE)}
    tables = []
    relations = []
    for table in root.find_all(exp.Table):
        if not table.db and table.name.casefold() in ctes:
            continue
        # Identifier positions retain the user's quoting, case and qualification;
        # generating SQL here would normalize spelling in some dialects.
        parts = table.parts
        if not parts or any("start" not in part.meta or "end" not in part.meta for part in parts):
            raise ValueError("table has no source positions")
        start, end = parts[0].meta["start"], parts[-1].meta["end"]
        tables.append((start, sql[start:end + 1]))
        relations.append(table)
    aggregates = list(root.find_all(exp.AggFunc))
    limit = root.args.get("limit")
    count = (limit.args.get("expression") or limit.args.get("count")) if limit is not None else None
    return {
        "tables": list(dict.fromkeys(name for _, name in sorted(tables))),
        "aggregate_count": len(aggregates),
        "has_distinct": any(root.find_all(exp.Distinct)),
        "has_count_distinct": any(isinstance(node, exp.Count) and isinstance(node.this, exp.Distinct) for node in aggregates),
        "has_filter": bool(root.args.get("where") or root.args.get("having")),
        "limit": count.sql(dialect=dialect) if count is not None else None,
        "relation_kind": _relation_kind(source, relations, dialect),
    }


def sql_call_metadata(scope: Scope, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Best-effort SSE fields, independent from tool execution and model history."""
    if name not in SQL_TOOLS:
        return {}
    try:
        source = scope.resolve(args.get("db_id"))
        timeout = sql_timeout_s(source, name)
        if local_file(source.kind):
            timeout = min(timeout, float(source.sql_timeout_s))
        requested = args.get("timeout_s")
        if isinstance(requested, (int, float)) and not isinstance(requested, bool) and 0 < requested < float("inf"):
            timeout = min(timeout, requested)
        elif name == "run_sql" and local_file(source.kind):
            timeout = min(timeout, 20.0)
        metadata = {"timeout_s": timeout}
        if source.kind == "elasticsearch":
            metadata = {"request_timeout_s": timeout, "timeout_scope": "per_request"}
    except Exception:  # Display metadata must not prevent the real tool call.
        return {}
    try:
        handle = source._handle
        dialect = handle.sqlglot_dialect if handle is not None else resolve_trait(get_kind(source.kind).sql.sqlglot_dialect, getattr(getattr(source, "spec", None), "connection", None) or {})
        from .sql_review import probe_target
        if local_file(source.kind) and name != "save_sql_as_table" and probe_target(args["sql"], dialect) is not None:
            metadata["timeout_s"] = min(metadata["timeout_s"], 20.0)
        metadata["sql_brief"] = _brief(args["sql"], dialect, source)
    except Exception:  # Unparseable SQL still follows the original execution path.
        pass
    return metadata
