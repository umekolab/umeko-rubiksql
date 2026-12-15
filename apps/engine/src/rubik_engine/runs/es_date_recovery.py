"""Offer the model a scoped way to count timestamped ES documents."""

from __future__ import annotations

import re
from typing import Any

import sqlglot
from sqlglot import exp

from .tool_schemas import ES_DATE_COUNT as ES_DATE_COUNT


_DAY_EXPRESSIONS = (exp.TimeToStr, exp.Date, exp.DateTrunc, exp.TimestampTrunc)
_DATE_LITERAL = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]|$)")


def visible_date_field(source: Any, table: str, field: str) -> Any | None:
    if source.kind != "elasticsearch" or not isinstance(table, str) or not isinstance(field, str):
        return None
    if not table or table in {"_all", "es._all"} or not field or any(character in table for character in "*?,/<>"):
        return None
    visible = [item for item in source.visible_tables if table in (item.name, f"{item.schema}.{item.name}")]
    if len(visible) != 1:
        return None
    relation = visible[0]
    kind = source.column_type(f"{relation.schema}.{relation.name}", field)
    return relation if isinstance(kind, str) and re.match(r"^(?:DATE(?:TIME(?:64)?|_NANOS)?|TIMESTAMP)\b", kind, re.I) else None


def can_offer_date_count(sql: str, dialect: str) -> bool:
    """Recognize a potential date count alternative without changing submitted SQL."""
    if not isinstance(sql, str):
        return False
    try:
        statements = sqlglot.parse(sql, read=dialect)
    except (sqlglot.errors.SqlglotError, ValueError):
        return False
    if len(statements) != 1 or not isinstance(query := statements[0], exp.Select):
        return False
    if any(query.args.get(key) for key in ("joins", "distinct", "having", "qualify", "offset", "with_")):
        return False
    if len(list(query.find_all(exp.Table))) != 1 or len(list(query.find_all(exp.Select))) != 1:
        return False
    where = query.args.get("where")
    if where is None:
        return False
    output = [expr.unalias() for expr in query.expressions]
    if not any(isinstance(expr, exp.Count) and isinstance(expr.this, exp.Star) for expr in output):
        return False
    group = query.args.get("group")
    if len(output) == 1 and group is None:
        return not query.args.get("limit") and _half_open_date_range(where.this)
    if len(output) != 2 or group is None or len(group.expressions) != 1:
        return False
    return any(
        isinstance(expr, _DAY_EXPRESSIONS)
        or isinstance(expr, exp.Anonymous) and expr.name.upper() == "DATE_FORMAT"
        or isinstance(expr, exp.Cast) and expr.to == exp.DataType.build("DATE")
        for expr in output
    )


def _half_open_date_range(condition: exp.Expression) -> bool:
    if not isinstance(condition, exp.And):
        return False
    lower, upper = condition.this, condition.expression
    if isinstance(lower, exp.LT):
        lower, upper = upper, lower
    return (isinstance(lower, exp.GTE) and isinstance(upper, exp.LT)
            and isinstance(lower.this, exp.Column) and lower.this == upper.this
            and _is_date_literal(lower.expression) and _is_date_literal(upper.expression))


def _is_date_literal(bound: exp.Expression) -> bool:
    if isinstance(bound, exp.Timestamp) and not bound.args.get("zone"):
        bound = bound.this
    elif isinstance(bound, exp.Anonymous) and bound.name.upper() == "TIMESTAMP" and len(bound.expressions) == 1:
        bound = bound.expressions[0]
    return isinstance(bound, exp.Literal) and bound.is_string and bool(_DATE_LITERAL.match(bound.this))
