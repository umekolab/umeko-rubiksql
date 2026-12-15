"""Stored source-column facts for ordinary result presentation, outside model content.

Only an unambiguous SQL projection inherits source facts. Aggregates and numeric
expressions describe new quantities; they must not inherit an input key's role.
"""
from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, build_scope
from .sql_review import type_family


def result_column_metadata(sql: str, dialect: str | None, columns: list[str], source) -> dict[str, dict[str, str]]:
    """Resolve aliases/CTEs using already-visible stored metadata; never query data."""
    try:
        scope = build_scope(sqlglot.parse_one(sql, read=dialect))
        if scope is None:
            return {}
        cache: dict[str, dict[str, dict[str, str]]] = {}

        def physical(table: exp.Table, name: str) -> dict[str, str]:
            ref = ".".join(part.name for part in table.parts)
            if ref not in cache:
                from ..hb.main_runtime import relation_id
                matches = source.match_visible(ref)
                if len(matches) != 1:
                    cache[ref] = {}
                else:
                    rows = source.ws.rows(source.ws.entities.Column,
                                          {"table_name": {"$eq": relation_id(matches[0])}},
                                          select=["name", "datatype_orig", "datatype_anno", "desc", "knowledge_metadata", "is_pk", "fk_ref"])
                    facts = {}
                    for row in rows:
                        knowledge = row.get("knowledge_metadata") or {}
                        if not isinstance(knowledge, dict):
                            knowledge = {}
                        role = knowledge.get("role") or knowledge.get("column_role") or knowledge.get("semantic_role") or ""
                        if row.get("is_pk") or row.get("fk_ref"):
                            role = "identifier"
                        elif not role and row.get("datatype_anno") in {"TEXT", "CATEGORICAL", "BOOLEAN"}:
                            role = str(row["datatype_anno"]).lower()
                        facts[str(row.get("name") or "").casefold()] = {
                            key: value for key, value in {"source_type": row.get("datatype_orig"),
                                "role": role, "description": row.get("desc")}.items() if isinstance(value, str) and value}
                    cache[ref] = facts
            return cache[ref].get(name.casefold(), {})

        def origin(current: Scope, column: exp.Column, seen: frozenset) -> dict[str, str]:
            selected = current.selected_sources
            sources = [value[1] for alias, value in selected.items()
                       if not column.table or alias.casefold() == column.table.casefold()]
            found = []
            for owner in sources:
                fact = output(owner, column.name, None, seen) if isinstance(owner, Scope) else physical(owner, column.name)
                if fact:
                    found.append(fact)
            return found[0] if len(found) == 1 else {}

        def output(current: Scope, name: str, index: int | None, seen: frozenset) -> dict[str, str]:
            identity = (id(current), name.casefold())
            if identity in seen or not isinstance(current.expression, exp.Select):
                return {}
            seen = seen | {identity}
            projections = current.expression.expressions
            if index is not None and len(projections) == len(columns):
                projection = projections[index]
            else:
                matches = [item for item in projections if item.alias_or_name.casefold() == name.casefold()]
                projection = matches[0] if len(matches) == 1 else None
                if projection is None and any(item.is_star for item in projections):
                    return origin(current, exp.column(name), seen)
            if projection is None:
                return {}
            expression = projection.unalias()
            if isinstance(expression, exp.Column) and not expression.is_star:
                return origin(current, expression, seen)
            # MIN/MAX retain the selected value's type/meaning, unlike COUNT/SUM.
            if isinstance(expression, (exp.Min, exp.Max)) and isinstance(expression.this, exp.Column):
                return origin(current, expression.this, seen)
            if expression.find(exp.AggFunc) or isinstance(expression, (exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Mod)):
                return {"role": "quantity"}
            if isinstance(expression, exp.Cast):
                target = expression.args["to"].sql()
                if isinstance(expression.this, exp.Column):
                    return {**origin(current, expression.this, seen), "source_type": target}
                if type_family(target) == "数值":
                    return {"source_type": target, "role": "quantity"}
                return {"source_type": target}
            return {}

        return {name: facts for index, name in enumerate(columns) if (facts := output(scope, name, index, frozenset()))}
    except Exception:
        # Missing legacy metadata or unsupported SQL cannot fail a valid query.
        return {}
