"""Detailed, unsealed source observations for maintenance-window knowledge setup."""

from __future__ import annotations

__all__ = ["enrich_source_knowledge"]

from collections import Counter, deque
from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from ipaddress import IPv4Address, IPv6Address
import json
import copy
import math
import logging
import re
import sqlite3
from typing import Any
from uuid import UUID

import heavenbase as hb
import sqlalchemy as sa

from .database_concurrency import timed_out
from .dialect_traits import traits_for
from .identifiers import RelationIdentifier, normalize_identifier
from .profile_sources import HiveProfiler, OracleProfiler, ProfileColumn
from .publication_retry import retry_source_read
from .redaction import public_error_text
from .register import ENUM_VALUE_MAX_CHARS, SourceSchema, _safe_id
from .schema import EnumValueEntity
from .schema_relations import incoming_foreign_keys
from .table_tasks import map_tables


_VALUE_LIMIT = 30
_VALUE_CHARS = 200
_ENUM_PROBE_LIMIT = 201
_TEXT_CHARS = 24_000
_MISSING = object()
_LOGGER = logging.getLogger(__name__)
_FAILURE_NOTES = {
    "timeout": "统计查询超时。可稍后重新构建；若仍超时，请管理员检查统计查询耗时和数据库超时设置。",
    "table_timeout": "统计查询超时，本表其余字段不再查询。可稍后重新构建；若仍超时，请管理员检查统计查询耗时和数据库超时设置。",
    "unsupported": "数据源未接受本次统计查询。请管理员检查字段类型、聚合能力和统计查询后重新构建。",
    "permission": "当前账号没有读取权限。请管理员核对该对象的读取权限后重新构建。",
    "invalid_view": "视图依赖的表、字段或函数可能已失效，也可能是当前账号或视图定义者没有访问权限。请管理员核对视图定义和权限。",
    "no_columns": "本次构建没有读到可用于查询的字段。请管理员核对表结构和字段权限。",
    "query_failed": "数据源未能完成本次统计读取。可稍后重新构建；若仍失败，请管理员查看构建日志和数据库状态。",
    "unavailable": "未能采集字段统计。可稍后重新构建；若仍失败，请管理员查看构建日志。",
}


class _ProfileFailure(Exception):
    """A classified public reason, distinct from arbitrary exception messages."""

    def __init__(self, code: str):
        self.code = code if code in _FAILURE_NOTES else "unavailable"
        super().__init__(_FAILURE_NOTES[self.code])


def _restored_failure(metrics: Mapping[str, Any]) -> _ProfileFailure:
    code = metrics.get("observation_error_code")
    if code not in _FAILURE_NOTES:
        # Old checkpoints contain strings, not trusted public-reason objects.
        # Recover a known category without republishing the old driver message.
        note = str(metrics.get("observation_error", ""))
        code = next((key for key, value in _FAILURE_NOTES.items() if note == value), None)
        code = code or ("table_timeout" if "本表其余字段不再查询" in note and timed_out(RuntimeError(note))
                        else _failure_code(RuntimeError(note)))
        if code == "unavailable" and any(marker in note for marker in ("ProgrammingError", "NotSupportedError")):
            code = "unsupported"
    return _ProfileFailure(code)


def _log_failure(exc: BaseException, context: str = "statistics") -> str | None:
    """Log the redacted technical diagnosis and return it for admin-only records."""
    if not isinstance(exc, _ProfileFailure):
        text = f"{type(exc).__name__}: {exc}"
        detail = public_error_text(text, max_chars=len(text) or 1)
        _LOGGER.warning("%s failed: %s", context, detail)
        return detail


def _record_count_failure(exc: BaseException, table: str, on_count_failure) -> None:
    detail = _log_failure(exc, f"{table} count")
    if detail is not None:
        on_count_failure(table, detail)


def _driver_errors(exc):
    pending, seen = [exc], set()
    while pending:
        error = pending.pop()
        if not isinstance(error, BaseException) or id(error) in seen:
            continue
        seen.add(id(error))
        yield error
        pending.extend((error.__context__, error.__cause__, getattr(error, "orig", None)))


def _elasticsearch_diagnostic(exc: BaseException) -> str | None:
    for error in _driver_errors(exc):
        summary = getattr(error, "diagnostic", None)
        if isinstance(summary, str) and summary.startswith("Elasticsearch "):
            return summary
    return None


def _failure_code(exc: BaseException) -> str:
    errors = tuple(_driver_errors(exc))
    for error in errors:
        if isinstance(error, _ProfileFailure):
            return error.code
        driver_code = error.args[0] if error.args else None
        if driver_code == 1356:
            return "invalid_view"
        if (isinstance(error, PermissionError) or driver_code in (1044, 1045, 1142, 1143, 1370)
                or (getattr(error, "sqlstate", None) or getattr(error, "pgcode", None)) == "42501"
                or getattr(error, "error_name", None) in {"PERMISSION_DENIED", "ACCESS_DENIED"}
                or getattr(driver_code, "code", None) == 1031
                or (type(error).__module__.startswith("clickhouse_connect.")
                    and (getattr(error, "code", None) == 497 or re.search(r"\bCode: 497\b", str(error))))):
            return "permission"
    if timed_out(exc):
        return "timeout"
    if any(isinstance(error, (sa.exc.ProgrammingError, sa.exc.NotSupportedError)) for error in errors):
        return "unsupported"
    return "query_failed" if any(isinstance(error, sa.exc.DBAPIError) for error in errors) else "unavailable"


_FORMATS = {
    "YYYY-MM-DD": r"\d{4}-\d{2}-\d{2}",
    "YYYY-MM-DD HH:MM:SS": r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?",
    "ISO8601 timestamp": r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?",
    "YYYYMMDD": r"\d{8}",
    "YYYYMM": r"\d{6}",
    "YYYY": r"\d{4}",
    "HH:MM:SS": r"\d{2}:\d{2}:\d{2}(?:\.\d+)?",
}


def _json_value(value: object) -> object:
    """Preserve scalar evidence in JSON without non-finite numbers or driver objects."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"non_finite": str(value)}
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, (timedelta, UUID, IPv4Address, IPv6Address)):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"hex": bytes(value)[:_VALUE_CHARS // 2].hex()}
    raise TypeError(f"unsupported source aggregate value type: {type(value).__name__}")


def _capabilities(dtype: str, dialect: str) -> tuple[set[str], bool, bool]:
    """Use the source-owned Oracle/Hive contracts, and SQLite's scalar storage rules."""
    normalized = " ".join(dtype.upper().split())
    text = bool(re.match(r"^(?:CHAR|NCHAR|VARCHAR2?|NVARCHAR2?|TEXT|STRING)(?:\W|$)", normalized))
    binary = bool(re.match(r"^(?:BLOB|BINARY|VARBINARY|RAW)(?:\W|$)", normalized))
    if dialect in {"oracle", "trino", "hive"}:
        profiler = OracleProfiler() if dialect == "oracle" else HiveProfiler()
        contract = profiler.contract(ProfileColumn("value", dtype))
        supported = {metric.name for metric in contract.metrics if metric.status == "exact"}
    elif dialect == "sqlite":
        supported = {"non_null_count", "null_count", "distinct_count", "min", "max", "top_k"}
    elif dialect in {"mysql", "postgresql"}:
        # Product driver adapter: use the same main aggregate/observation path.
        # Types without portable equality/ordering keep unsupported markers.
        supported = {"non_null_count", "null_count"}
        if dialect == "mysql":
            # MySQL's sized text types and ENUM/SET compare, order and measure like VARCHAR.
            text = text or bool(re.match(r"^(?:TINYTEXT|MEDIUMTEXT|LONGTEXT|ENUM|SET)(?:\W|$)", normalized))
        scalar = text or bool(re.match(r"^(?:INT|INTEGER|BIGINT|SMALLINT|TINYINT|MEDIUMINT|NUMERIC|DECIMAL|FLOAT|DOUBLE|REAL|DATE|DATETIME|TIMESTAMP|TIME|YEAR|BOOL|BOOLEAN)(?:\W|$)", normalized))
        if scalar:
            supported |= {"distinct_count", "top_k"}
            if not normalized.startswith(("BOOL", "BOOLEAN")):
                supported |= {"min", "max"}
    elif dialect == "clickhousedb":
        # ClickHouse wraps the value type: Nullable(T), LowCardinality(T), LowCardinality(Nullable(T)).
        inner = normalized
        while (wrapped := re.match(r"^(?:NULLABLE|LOWCARDINALITY)\((.*)\)$", inner)):
            inner = wrapped.group(1).strip()
        text = bool(re.match(r"^(?:STRING|FIXEDSTRING)(?:\W|$)", inner))
        binary = False
        supported = {"non_null_count", "null_count"}
        # Array / Map / Tuple / JSON / AggregateFunction have no portable ordering contract.
        scalar = text or bool(re.match(r"^(?:U?INT(?:8|16|32|64|128|256)|FLOAT(?:32|64)|BFLOAT16|DECIMAL(?:32|64|128|256)?|DATE|DATE32|DATETIME|DATETIME64|BOOL|UUID|IPV4|IPV6|ENUM(?:8|16)?)(?:\W|$)", inner))
        if scalar:
            supported |= {"distinct_count", "top_k"}
            if inner != "BOOL":
                supported |= {"min", "max"}
    elif (traits := traits_for(dialect)) is not None and traits.profile_capabilities is not None:
        return traits.profile_capabilities(dtype)
    else:
        raise ValueError(f"maintenance profiling does not support source dialect {dialect!r}")
    return supported, text, binary


def _display(value: Any, *, text: bool, binary: bool, dialect: str) -> Any:
    if dialect == "sqlite":
        return sa.case((sa.func.typeof(value) == "text", sa.func.substr(value, 1, _VALUE_CHARS)),
                       (sa.func.typeof(value) == "blob", sa.func.substr(value, 1, _VALUE_CHARS // 2)), else_=value)
    if binary and dialect == "oracle":
        return sa.func.UTL_RAW.SUBSTR(value, 1, _VALUE_CHARS // 2)
    if binary:
        return sa.func.substr(value, 1, _VALUE_CHARS // 2)
    return sa.func.substr(value, 1, _VALUE_CHARS) if text else value


def _length(value: Any, *, binary: bool, dialect: str) -> Any:
    return sa.func.UTL_RAW.LENGTH(value) if binary and dialect == "oracle" else sa.func.length(value)


def _profile_column(row: Mapping[str, Any], dialect: str) -> Any:
    column = sa.column(sa.sql.quoted_name(row["name"], True))
    signature = row.get("_profile_type_signature") or ""
    if dialect == "postgresql" and signature.startswith("sqlalchemy.dialects.postgresql.named_types.ENUM:"):
        return sa.cast(column, sa.Text)
    return column


def _column_queries(table: Any, row: Mapping[str, Any], dialect: str) -> tuple[sa.Select, sa.Select | None, set[str], bool]:
    """Build scalar facts and bounded grouped values without discovering other objects."""
    column = _profile_column(row, dialect)
    supported, text, binary = _capabilities(row.get("datatype_orig") or "unknown", dialect)
    bounded_text = text or bool(re.match(r"^(?:U?ROWID)(?:\W|$)", row.get("datatype_orig") or "", re.I))
    expressions = [sa.func.count().label("row_count"),
                   sa.func.count(sa.case((column.is_not(None), 1))).label("non_null_count")]
    if "distinct_count" in supported:
        expressions.append(sa.func.count(sa.distinct(column)).label("distinct_count"))
    for name in ("min", "max"):
        if name in supported:
            extreme = getattr(sa.func, name)(column)
            expressions.append(_display(extreme, text=bounded_text, binary=binary, dialect=dialect).label(name))
            if bounded_text or binary or dialect == "sqlite":
                expressions.append(_length(extreme, binary=binary, dialect=dialect).label(name + "_length"))
    if text:
        if dialect != "oracle":
            expressions.append(sa.func.count(sa.case((column == "", 1))).label("empty_string_count"))
        expressions.extend((sa.func.min(sa.func.length(column)).label("length_min"),
                            sa.func.max(sa.func.length(column)).label("length_max"),
                            sa.func.avg(sa.func.length(column)).label("length_avg")))
    aggregate = sa.select(*expressions).select_from(table)
    top = None
    if "top_k" in supported:
        values = [_display(column, text=bounded_text, binary=binary, dialect=dialect).label("value"), sa.func.count().label("count")]
        if bounded_text or binary or dialect == "sqlite":
            values.append(_length(column, binary=binary, dialect=dialect).label("value_length"))
        top = (sa.select(*values).select_from(table).where(column.is_not(None))
               .group_by(column).order_by(sa.func.count().desc(), column.asc()).limit(_VALUE_LIMIT + 1))
    return aggregate, top, supported, text


def _enum_candidate(row):
    # Registration chooses candidates from the reflected physical type before
    # documentation can override datatype_anno; preserve that same boundary.
    dtype = (row.get("datatype_orig") or "").upper()
    return (not row.get("is_pk")
            and not dtype.startswith(("ARRAY", "MAP", "STRUCT", "UNIONTYPE", "TUPLE", "NESTED"))
            and any(token in dtype for token in ("TEXT", "VARCHAR", "CHAR", "STRING")))


def _grouped_query(table, row, dialect, include_enum_values):
    """Keep the original display/order, retaining raw enum values in a separate slot."""
    if dialect in {"elasticsearch", "es"} and row.get("_es_group_field"):
        row = {**row, "name": row["_es_group_field"]}
    _, top, _, _ = _column_queries(table, row, dialect)
    if include_enum_values and _enum_candidate(row):
        column = _profile_column(row, dialect)
        if top is None:
            top = (sa.select(column.label("value"), sa.func.count().label("count"))
                   .select_from(table).where(column.is_not(None)).group_by(column)
                   .order_by(sa.func.count().desc(), column.asc()))
        # Legacy ES SQL rejects the same grouped expression under two aliases.
        # Reuse the returned field only when the display projection is already raw.
        if dialect not in {"elasticsearch", "es"} or not top.selected_columns["value"].element.compare(column):
            top = top.add_columns(column.label("_enum_value"))
        top = top.limit(_ENUM_PROBE_LIMIT)
    return top


def _read_grouped_values(connection, table, row, dialect, include_enum_values):
    query = _grouped_query(table, row, dialect, include_enum_values)
    if query is None:
        return None
    rows = [dict(item) for item in connection.execute(query).mappings()]
    if include_enum_values and _enum_candidate(row) and "_enum_value" not in query.selected_columns:
        for item in rows:
            item["_enum_value"] = item["value"]
    return rows


class _GroupedKeys(list):
    """Keep column field names compatible while recording shared SQL slots."""

    def __init__(self, names, slots):
        super().__init__(names)
        self.slots = slots


def _grouped_slot(owner, name, signature, have_signatures):
    if name == "count" and have_signatures:
        return ("count",)
    if signature is not None:
        return ("physical", signature, name)
    return ("column", owner, name)


def _combined_grouped_query(table, rows, dialect, *, include_enum_values=True, physical_type_signatures=None):
    """UNION independent groups without coercing values from different columns.

    Complete, identical physical type signatures share result slots. Unknown
    types retain independent slots; bare datatype strings never establish
    compatibility. Database row numbers retain the original count/value order.
    """
    tops = [_grouped_query(table, row, dialect, include_enum_values) for row in rows]
    names_by_column = [None if top is None else list(top.selected_columns.keys()) for top in tops]
    slots, lanes, by_signature = {}, [], {}
    for owner, (row, names) in enumerate(zip(rows, names_by_column)):
        signature = (physical_type_signatures or {}).get(row["name"])
        for name in names or ():
            # COUNT(*) has the same output type for every input column. Other
            # expressions share only a complete reflected physical signature,
            # which includes precision, charset, collation, and dialect flags.
            key = _grouped_slot(owner, name, signature, physical_type_signatures is not None)
            if key not in by_signature:
                alias = f"g{owner}_{name}"
                by_signature[key] = alias
                lanes.append((alias, owner, name))
            slots[owner, name] = by_signature[key]
    keys = _GroupedKeys(names_by_column, slots)
    empty_slots = {}
    if dialect == "postgresql":
        # PostgreSQL resolves UNION types pairwise: two leading bare NULLs
        # become TEXT before a later numeric/date branch can supply its type.
        # Empty scalar projections carry the source expression's exact database
        # type without converting values or scanning any source rows.
        for alias, owner, name in lanes:
            empty_slots[alias] = (
                sa.select(tops[owner].selected_columns[name]).select_from(table).where(sa.false()).scalar_subquery()
                if name in {"value", "_enum_value"} else sa.cast(sa.null(), sa.BigInteger))
    branches = []
    for index, (row, top) in enumerate(zip(rows, tops)):
        if top is None:
            continue
        column = _profile_column(row, dialect)
        ranked = top.add_columns(sa.func.row_number().over(
            order_by=(sa.func.count().desc(), column.asc())).label("_rank")).subquery(f"rubik_groups_{index}")
        selected = [sa.literal(index).label("_column"), ranked.c._rank]
        for alias, owner, name in lanes:
            own_slot = name in keys[index] and slots[index, name] == alias
            selected.append((ranked.c[name] if own_slot else empty_slots.get(alias, sa.null())).label(alias))
        branches.append(sa.select(*selected))
    if not branches:
        return None, keys
    groups = sa.union_all(*branches).subquery("rubik_grouped_values")
    return sa.select(groups).order_by(groups.c._column, groups.c._rank), keys


def _combined_grouped_values(connection, table, rows, dialect, *, include_enum_values=True, physical_type_signatures=None):
    query, keys = _combined_grouped_query(table, rows, dialect, include_enum_values=include_enum_values,
                                        physical_type_signatures=physical_type_signatures)
    groups = [None if names is None else [] for names in keys]
    if query is not None:
        for record in connection.execute(query).mappings():
            index = int(record["_column"])
            groups[index].append({name: record[keys.slots[index, name]] for name in keys[index]})
    return groups


def _enum_observations(batch, grouped, sampling, table_readings):
    """Render the registration enum contract from this build's grouped values."""
    for row in batch.columns:
        if not _enum_candidate(row):
            continue
        name, column = row["table_name"], row["name"]
        sample = sampling.get(name) if sampling is not None else None
        reading = table_readings.get(name) if table_readings is not None else None
        if sample is not None and (sample["metadata"].get("skipped") or
                                   column in sample["metadata"].get("denied_columns", ())):
            continue
        if reading is not None and reading.get("reuse"):
            values = copy.deepcopy(reading.get("enums", {}).get("columns", {}).get(column, []))
        elif sample is not None and sample["rows"] is not None:
            position = sample["columns"].index(column)
            values = list(dict.fromkeys(record[position] for record in sample["rows"] if record[position] is not None))[:_ENUM_PROBE_LIMIT]
        elif column in grouped.get(name, {}):
            values = [record["_enum_value"] for record in grouped[name][column] or []]
        else:
            if reading is not None:
                reading["complete"] = False
            continue
        if reading is not None and not reading.get("reuse"):
            reading.setdefault("enums", {"columns": {}}).setdefault("columns", {})[column] = copy.deepcopy(values)
        if len(values) > 100 or any(len(str(value)) > ENUM_VALUE_MAX_CHARS for value in values):
            continue
        common = (sample["metadata"].get("database_statistics", {}).get(column, {}).get("most_common_values", [])
                  if sample is not None and sample["metadata"].get("sampled") else [])
        sample_values = {str(value) for value in values}
        values = list(values) + [item["value"] for item in common if str(item["value"]) not in sample_values]
        from_sample = bool(sample and sample["metadata"].get("sampled"))
        for value in sorted(values, key=str):
            enum = EnumValueEntity.from_dict({
                "object_id": _safe_id(batch.source_id, name, column, value), "db_id": batch.source_id,
                "table_name": name, "col_name": column, "value": str(value),
            }).to_dict()
            enum["from_sample"] = from_sample
            batch.enum_values.append(enum)
        if values and from_sample:
            metadata = row.setdefault("knowledge_metadata", {})
            metadata["enum_from_sample"] = True
            if common:
                metadata["enum_database_statistics"] = {str(item["value"]): item["frequency"] for item in common}


def _representation_family(value: str) -> str | None:
    """Recognize declared type families and documented written forms, without casting data."""
    normalized = " ".join(value.upper().split())
    if value in _FORMATS:
        return "time" if value == "HH:MM:SS" else "timestamp" if "SS" in value or "timestamp" in value else "date"
    for family, pattern in (
        ("text", r"^(?:CHAR|NCHAR|VARCHAR2?|NVARCHAR2?|TEXT|STRING)(?:\W|$)"),
        ("integer", r"^(?:INTEGER|INT|BIGINT|SMALLINT|TINYINT)(?:\W|$)"),
        ("number", r"^(?:NUMBER|NUMERIC|DECIMAL|DEC|FLOAT|DOUBLE|REAL|BINARY_FLOAT|BINARY_DOUBLE)(?:\W|$)"),
        ("boolean", r"^(?:BOOL|BOOLEAN)(?:\W|$)"),
        ("timestamp", r"^(?:TIMESTAMP|DATETIME)(?:\W|$)"),
        ("date", r"^DATE(?:\W|$)"),
        ("time", r"^TIME(?:\W|$)"),
        ("binary", r"^(?:BLOB|BINARY|VARBINARY|RAW)(?:\W|$)"),
    ):
        if re.match(pattern, normalized):
            return family
    return None


def _representation_checks(row: Mapping[str, Any], metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Keep semantic claims separate from physical representations and storage observations."""
    metadata = row.get("knowledge_metadata") or {}
    declared = row.get("datatype_orig") or "unknown"
    declared_family = _representation_family(declared)
    storage = [item["type"] for item in metrics.get("storage_types", []) if item["type"] != "null"]
    observed = {_representation_family(value) for value in storage}
    evidence = []
    for field in ("semantic_type", "data_format"):
        documented = metadata.get(field)
        family = _representation_family(documented) if isinstance(documented, str) else None
        if family is None:
            continue
        compatible = {family} | ({"integer", "number"} if family in {"integer", "number"} else set())
        declared_difference = declared_family is not None and declared_family not in compatible
        # SQLite real storage is not integer storage, even under an INTEGER declaration.
        observed_compatible = {"integer"} if family == "integer" else compatible
        observed_difference = bool(observed - observed_compatible)
        status = "representation_difference" if declared_difference or observed_difference else (
            "compatible_representation" if declared_family is not None or storage else "unresolved"
        )
        evidence.append({
            "field": field, "documented": documented, "documented_family": family,
            "declared_type": declared, "declared_family": declared_family,
            "observed_storage_types": storage, "status": status,
            "note": ("Representation difference requires conversion or review for the intended operation; it does not prove the business documentation false."
                     if status == "representation_difference" else
                     "Type-family comparison only; semantic meaning, valid numeric ranges, and conversion safety are not established."),
        })
    return evidence


def _expected_values(row):
    """Validate documented equality probes identically in combined and legacy paths."""
    metadata = row.get("knowledge_metadata") or {}
    if not isinstance(metadata, Mapping):
        raise TypeError("column knowledge_metadata must be a JSON object")
    expected = metadata.get("expected_values")
    if expected is not None:
        if not isinstance(expected, list) or len(expected) > 100:
            raise ValueError("documented expected_values must be a list of at most 100 scalars")
        if any(not isinstance(value, (str, int, float, bool, type(None))) for value in expected):
            raise TypeError("documented expected_values must contain JSON scalars")
        if any(isinstance(value, float) and not math.isfinite(value) for value in expected):
            raise ValueError("documented expected_values cannot contain non-finite numbers")
    return expected


def _expected_expressions(column, expected, dialect):
    return [sa.func.count(sa.case((column.is_(None) if value is None or (dialect == "oracle" and value == "") else column == value, 1)))
            .label(f"v{index}") for index, value in enumerate(expected)]


def _documentation_checks(
    connection: sa.Connection, table: Any, row: Mapping[str, Any], metrics: dict[str, Any], supported: set[str], dialect: str,
    *, expected_counts=None,
) -> dict[str, Any]:
    """Probe explicitly documented values; compare recognized formats to bounded evidence."""
    metadata = row.get("knowledge_metadata") or {}
    if not isinstance(metadata, Mapping):
        raise TypeError("column knowledge_metadata must be a JSON object")
    result: dict[str, Any] = {}
    expected = _expected_values(row)
    if expected is not None:
        if "distinct_count" not in supported:
            result["expected_values"] = {"status": "unsupported", "reason": "source type has no scalar equality contract"}
        else:
            column = _profile_column(row, dialect)
            expressions = _expected_expressions(column, expected, dialect)
            counts = (expected_counts if expected_counts is not None else
                      connection.execute(sa.select(*expressions).select_from(table)).one() if expressions else ())
            evidence = [{"value": value, "count": int(count)} for value, count in zip(expected, counts)]
            result["expected_values"] = {"status": "observed", "values": evidence,
                                         "absent": [item["value"] for item in evidence if item["count"] == 0]}
            if dialect == "oracle" and "" in expected:
                result["expected_values"]["source_semantics"] = "Oracle treats a documented empty string as NULL; their counts cannot be distinguished."
            if metrics.get("values_complete"):
                result["expected_values"]["observed_unlisted"] = [
                    item for item in metrics["top_values"] if item["value"] not in expected
                ]
    documented_format = metadata.get("data_format")
    if documented_format:
        if not isinstance(documented_format, str):
            raise TypeError("documented data_format must be a string")
        pattern = _FORMATS.get(documented_format)
        sample = [item["value"] for item in metrics.get("top_values", [])
                  if isinstance(item["value"], str) and item["value"] and not item["truncated"]]
        if pattern is None:
            result["data_format"] = {
                "documented": documented_format,
                "status": "representation_only" if _representation_family(documented_format) else "unsupported",
                "reason": "type-family comparison only" if _representation_family(documented_format) else "unrecognized format notation",
            }
        else:
            result["data_format"] = {
                "documented": documented_format, "status": "sampled" if sample else "no_evidence",
                "sample_distinct_values": len(sample),
                "matching_values": sum(re.fullmatch(pattern, value) is not None for value in sample),
                "counterexamples": [value for value in sample if re.fullmatch(pattern, value) is None],
                "scope": "bounded top-frequency non-empty text values; shape only, not calendar validity",
            }
    representation = _representation_checks(row, metrics)
    if representation:
        result["representation"] = representation
    if metadata.get("conflicts"):
        result["merge_conflicts"] = metadata["conflicts"]
    return result


def _observe(connection: sa.Connection, table: Any, row: Mapping[str, Any], dialect: str, observed_at: str, *, aggregate_facts=None,
             grouped_values=_MISSING) -> dict[str, Any]:
    aggregate, top, supported, text = _column_queries(table, row, dialect)
    facts = dict(connection.execute(aggregate).mappings().one() if aggregate_facts is None else aggregate_facts)
    expected_counts = facts.pop("_expected_counts", None)
    count = int(facts.pop("row_count"))
    non_null = int(facts.pop("non_null_count"))
    metrics: dict[str, Any] = {
        "version": 1, "observation": "maintenance_unsealed", "observed_at": observed_at,
        "row_count": count, "non_null_count": non_null, "null_count": count - non_null,
        "value_limit": _VALUE_LIMIT, "value_character_limit": _VALUE_CHARS,
        "unsupported": sorted({"distinct_count", "min", "max", "top_k"} - supported),
    }
    for key, value in facts.items():
        metrics[key] = _json_value(value)
    for name in ("min", "max"):
        if name + "_length" in facts:
            limit = _VALUE_CHARS // 2 if isinstance(facts.get(name), (bytes, bytearray, memoryview)) else _VALUE_CHARS
            metrics[name + "_truncated"] = (facts[name + "_length"] or 0) > limit
    if top is not None:
        grouped = ([dict(item) for item in connection.execute(top).mappings()]
                   if grouped_values is _MISSING else grouped_values)
        values = grouped[:_VALUE_LIMIT]
        metrics["top_values"] = [{"value": _json_value(item["value"]), "count": int(item["count"]),
                                  "truncated": (item.get("value_length") or 0) > (
                                      _VALUE_CHARS // 2 if isinstance(item["value"], (bytes, bytearray, memoryview)) else _VALUE_CHARS
                                  )} for item in values]
        metrics["values_complete"] = (
            len(grouped) <= _VALUE_LIMIT
            and len(values) == metrics.get("distinct_count")
            and sum(item["count"] for item in values) == non_null
            and not any(item["truncated"] for item in metrics["top_values"])
        )
    else:
        metrics["values_complete"] = False
    if dialect == "sqlite":
        column = sa.column(sa.sql.quoted_name(row["name"], True))
        storage = sa.func.typeof(column)
        metrics["storage_types"] = [dict(item) for item in connection.execute(
            sa.select(storage.label("type"), sa.func.count().label("count")).select_from(table)
            .group_by(storage).order_by(storage)
        ).mappings()]
    if text:
        metrics["text_length"] = {key: metrics.pop("length_" + key) for key in ("min", "max", "avg")}
    else:
        metrics["unsupported"].extend(("text_length", "empty_string_count", "inferred_format"))
    return _derive_observation(connection, table, row, metrics, dialect, expected_counts=expected_counts)


def _derive_observation(connection, table, row, metrics, dialect, *, expected_counts=None):
    """Render current documentation against detached physical observations."""
    supported, text, _ = _capabilities(row.get("datatype_orig") or "unknown", dialect)
    count, non_null = metrics.get("row_count"), metrics.get("non_null_count")
    if text:
        sample = [item["value"] for item in metrics.get("top_values", [])
                  if isinstance(item["value"], str) and item["value"] and not item["truncated"]]
        matches = [name for name, pattern in _FORMATS.items() if sample and all(re.fullmatch(pattern, value) for value in sample)]
        metrics["inferred_format"] = {
            "kind": matches[0] if matches else None, "inferred": True,
            "sample_distinct_values": len(sample),
            "scope": "bounded top-frequency non-empty text values; shape only, not calendar validity",
        }
        if dialect == "oracle":
            metrics["empty_string_count"] = None
            metrics["empty_string_semantics"] = "Oracle treats empty strings as NULL; separate empty-string counts are unavailable."
    metrics["documentation_checks"] = _documentation_checks(connection, table, row, metrics, supported, dialect,
                                                           expected_counts=expected_counts)
    notes = ["Use IS NULL / IS NOT NULL for SQL null filtering."]
    if text:
        notes.append("Use bound text literals with the observed spelling; numeric-looking text remains text.")
    elif re.match(r"^(?:NUMBER|NUMERIC|DECIMAL|INTEGER|INT|BIGINT|SMALLINT|FLOAT|DOUBLE|REAL)", row.get("datatype_orig") or "", re.I):
        notes.append("Use typed numeric bind values for numeric comparisons.")
    else:
        notes.append("Bind values using the declared source type; display encodings are not SQL literal syntax.")
    if metrics.get("inferred_format", {}).get("kind"):
        notes.append("The inferred format describes sampled text shapes; verify other values before applying a conversion to the whole column.")
    differences = [item for item in metrics["documentation_checks"].get("representation", []) if item["status"] == "representation_difference"]
    if differences:
        notes.append("Documented semantics and physical representation differ; review conversion requirements before comparing or calculating.")
    metrics["usage_notes"] = notes
    anomalies = []
    if count and not non_null:
        anomalies.append({"kind": "all_null", "evidence": {"row_count": count, "null_count": count}})
    if metrics.get("distinct_count") == 1:
        anomalies.append({"kind": "constant_non_null", "evidence": {"distinct_count": 1, "non_null_count": non_null}})
    claims = metrics["documentation_checks"].get("expected_values", {})
    if claims.get("absent") or claims.get("observed_unlisted"):
        anomalies.append({"kind": "documented_domain_difference", "evidence": claims})
    format_check = metrics["documentation_checks"].get("data_format", {})
    if format_check.get("counterexamples"):
        anomalies.append({"kind": "documented_format_counterexample", "evidence": format_check})
    if differences:
        anomalies.append({"kind": "documented_representation_difference", "evidence": differences})
    metrics["anomalies"] = anomalies
    return metrics


def _raw_observation(metrics):
    """Keep measured facts and equality counts, never previously rendered claims."""
    derived = {"documentation_checks", "inferred_format", "usage_notes", "anomalies", "same_name_comparisons"}
    raw = copy.deepcopy({key: value for key, value in metrics.items() if key not in derived})
    expected = metrics.get("documentation_checks", {}).get("expected_values", {})
    if expected.get("status") == "observed":
        raw["_expected_counts"] = [item["count"] for item in expected["values"]]
    return raw


def _reuse_observation(raw, row, dialect):
    metrics = copy.deepcopy(raw)
    expected_counts = metrics.pop("_expected_counts", None)
    if "observation_error" in metrics:
        failure = _restored_failure(metrics)
        return {**_unobserved(metrics["observed_at"], failure), **metrics,
                "observation_error": _failure_note(failure), "observation_error_code": failure.code}
    if metrics.get("sampling", {}).get("sampled") and not metrics["sampling"].get("exact", False):
        # Fresh checks are derived before public full-table completeness is
        # suppressed. Restore that sample-local input, then scope it again below.
        metrics["values_complete"] = metrics.get("values_complete_within_sample", metrics.get("values_complete", False))
    metrics = _derive_observation(None, _observation_table(row["table_name"]), row, metrics, dialect,
                                  expected_counts=expected_counts)
    if metrics.get("sampling", {}).get("sampled"):
        _scope_sample_metrics(metrics, metrics["sampling"])
    return metrics


def _failure_note(exc: BaseException) -> str:
    """Render classified public prose without republishing driver text."""
    return _elasticsearch_diagnostic(exc) or _FAILURE_NOTES[_failure_code(exc)]


def _unobserved(observed_at: str, exc: BaseException) -> dict[str, Any]:
    """Metrics for a column whose statistics query failed: nothing is asserted about its values."""
    _log_failure(exc)
    return {
        "version": 1, "observation": "maintenance_unsealed", "observed_at": observed_at,
        "observation_error": _failure_note(exc), "observation_error_code": _failure_code(exc),
        **({"workload_limited": True} if _heavy_source_error(exc) else {}),
        "unsupported": [], "documentation_checks": {}, "anomalies": [],
        "usage_notes": ["Statistics could not be collected for this column; verify its values with a query before relying on them.",
                        "Use IS NULL / IS NOT NULL for SQL null filtering."],
    }


def _heavy_source_error(exc: BaseException) -> bool:
    """Recognize a concrete ES workload refusal through SQLAlchemy wrappers."""
    from rubik_engine.hb.database.elasticsearch.errors import EsError, is_heavy_query_error

    return any(isinstance(error, EsError) and is_heavy_query_error(error) for error in _driver_errors(exc))


def _fixed_source_unit_error(exc: BaseException) -> bool:
    """Use native causes, never display text, to avoid replaying fixed ES units."""
    from rubik_engine.hb.database.elasticsearch.errors import (
        EsError, is_deterministic_sql_error, is_permission_denied,
    )

    return any(isinstance(error, PermissionError) or isinstance(error, EsError) and (
        is_deterministic_sql_error(error) or is_permission_denied(error)) for error in _driver_errors(exc))


def _render_column(row: Mapping[str, Any], metrics: dict[str, Any]) -> str:
    """Render attributed observations with literal evidence and explicit inference limits."""
    lines = ["Maintenance observations (unsealed; separate reads may observe source changes).",
             f"Column {json.dumps(row['name'], ensure_ascii=False)}; declared type {json.dumps(row.get('datatype_orig'))}."]
    if metrics.get("sampling", {}).get("sampled"):
        lines.insert(0, metrics["sampling"]["label"])
        from .database_statistics import statistics_lines
        lines[1:1] = statistics_lines(metrics.get("database_statistics", {}))
    if (row.get("knowledge_metadata") or {}).get("enum_from_sample"):
        lines.append("枚举来自样本（from sample）；样本之外可能存在其他取值。")
        distinct = metrics.get("database_statistics", {}).get("distinct_count")
        if distinct is not None and distinct > metrics.get("distinct_count", distinct):
            lines.append(f"样本只见到 {metrics['distinct_count']} 个取值，数据库统计显示全表约 {distinct:g} 个不同值；查询前先用 SQL 探测实际取值。")
    if metrics.get("observation_error"):
        lines.append("Statistics unavailable: the observation query failed (" + metrics["observation_error"] + ").")
    else:
        lines.append(f"Rows: {metrics['row_count']}; non-null: {metrics['non_null_count']}; NULL: {metrics['null_count']}.")
    metadata = row.get("knowledge_metadata") or {}
    for field in ("description", "meaning", "semantic_type", "value_descriptions"):
        if metadata.get(field):
            lines.append(f"Documented {field} (business claim): " + json.dumps(metadata[field], ensure_ascii=False))
    if "distinct_count" in metrics:
        lines.append(f"Distinct non-null values: {metrics['distinct_count']}.")
    if "top_values" in metrics:
        label = ("complete non-null domain within the sample" if metrics.get("sampling", {}).get("sampled") else
                 "complete non-null domain in grouped-value read") if metrics["values_complete"] else "bounded values; completeness not established"
        lines.append(f"Values ({label}): " + json.dumps(metrics["top_values"], ensure_ascii=False))
    lines.extend("Usage: " + note for note in metrics["usage_notes"])
    for key in ("min", "max", "storage_types", "text_length", "empty_string_count", "empty_string_semantics", "inferred_format", "documentation_checks", "anomalies", "same_name_comparisons"):
        if key in metrics and metrics[key] not in ({}, []):
            suffix = " (display truncated)" if metrics.get(key + "_truncated") else ""
            lines.append(f"{key}{suffix}: " + json.dumps(metrics[key], ensure_ascii=False))
    if metrics["unsupported"]:
        lines.append("Unsupported metrics for the declared source type: " + ", ".join(metrics["unsupported"]) + ".")
    text = "\n".join(lines)
    return text if len(text) <= _TEXT_CHARS else text[:_TEXT_CHARS - 80] + "\nProfile display truncated; structured profile_metrics retains the evidence."


def _compose_text(previous: str | None, observed: str) -> str:
    """Bound model-facing prose while preserving attributed text and structured evidence."""
    prior = previous or ""
    if len(prior) > 4_000:
        prior = prior[:3_940] + "\n[Earlier narrative display truncated; see knowledge_metadata.]"
    text = "\n".join(part for part in (prior, observed) if part)
    return text if len(text) <= _TEXT_CHARS else text[:_TEXT_CHARS - 80] + "\n[Profile display truncated; structured metadata retains the evidence.]"


def enrich_source_knowledge(batch: SourceSchema, database: hb.Database, *, max_workers=1,
                            combine_aggregates=False, check_cancelled=lambda: None,
                            progress=lambda done, total: None,
                            on_aggregate_fallback=lambda table, error: None, checkpoint=None, concurrency=None,
                            share_view_results=True, on_shared_view=lambda table, fields, batches: None,
                            sampling=None, table_readings: dict[str, dict] | None = None,
                            include_enum_values=False, combine_grouped_values=False,
                            physical_type_signatures=None, on_count_failure=lambda table, detail: None,
                            read_results=None, on_unit_retry=lambda table, field: None) -> list[str]:
    """Add detailed observations and grounded narratives to a reflected source batch.

    Args:
        batch (SourceSchema): Detached source batch. Only its listed relations and
            columns are queried. Existing attributed annotation text is preserved.
        database (hb.Database): Caller-owned source facade with a read-only engine.
            Supported dialects are SQLite, Oracle, HiveServer2, and Trino-Hive. Connection
            timeouts and credentials remain the source owner's responsibility.
        max_workers: Shared concurrency for table aggregates and individual column
            observations. SQL tasks own their connections; one allows only one
            task at a time. Joining detached results does not acquire a connection.
        table_readings: Optional caller-owned physical observations. Reused entries
            render current documentation without source SQL or refreshed timestamps.
        combine_aggregates: Share exact scalar and documented-value expressions.
            Split rejected groups, retaining successful groups. Grouped values
            run independently in the same pool; all original observations remain.
        check_cancelled: Checked before dispatch and between column observations.
        progress: Completed and total table counts, reported by the coordinator.
        on_aggregate_fallback: Called by the worker coordinator with the relation and
            original exception when a combined query needs splitting/fallback.
        on_count_failure: Receives the relation and redacted count diagnosis for an
            admin-only record; never include this detail in public observations.
        share_view_results: Reuse one materialized projection per statistics batch
            for deterministic complex MySQL 8 views. Other sources keep their path.
        on_shared_view: Reports the number of fields and shared SQL batches.
        include_enum_values: Derive registration enums from the same grouped
            values used for statistics, using the existing 100-value promotion
            and 200-character limits. A 201st group excludes larger domains.
        combine_grouped_values: Combine statistics grouped values even when
            registration already collected enums. This retains the original
            31-group bounds and does not collect or append enum values.
        physical_type_signatures: Optional first-pass physical type signatures
            by relation and column. Identical complete signatures share grouped
            result slots; missing signatures keep their independent value slots.

    Returns:
        list[str]: One note per relation or column whose observation query failed
            (``relation.column: reason``). Such a column keeps an explicit
            "statistics unavailable" profile instead of sinking the whole source;
            a relation whose count fails keeps ``n_rows`` unset. Updates column
            `profile_metrics` / `profile_desc`, table `n_rows` / `profile_desc`,
            and the batch overview.

    Raises:
        TypeError: Batch, source facade, or documented claims have invalid types.
        ValueError: Source scope is ambiguous or a dialect is unsupported.

    Notes:
        Run in an approved maintenance window. Exact aggregates can scan full
        relations. One extra group proves whether the displayed domain of at
        most 30 groups of 200 characters is complete. These are independent
        observations, not a sealed snapshot or
        active exact-profile publication. No LLM, embedding, or knowledge write
        occurs here. Inferred formats describe sampled shapes only.
    """
    if not isinstance(batch, SourceSchema) or not isinstance(database, hb.Database):
        raise TypeError("knowledge enrichment requires SourceSchema and HeavenBase Database")
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        raise ValueError("statistics concurrency must be a positive integer")
    tables = {row["name"]: row for row in batch.tables}
    if len(tables) != len(batch.tables):
        raise ValueError("source batch contains duplicate relations")
    columns: dict[str, list[dict[str, Any]]] = {name: [] for name in tables}
    seen: set[tuple[str, str]] = set()
    for row in (*batch.tables, *batch.columns):
        if row.get("db_id") != batch.source_id:
            raise ValueError("source batch contains a row from another source")
    for row in batch.columns:
        identity = (row["table_name"], normalize_identifier(row["name"], field="column name"))
        if identity[0] not in tables or identity in seen:
            raise ValueError("source batch column escapes its relation scope or is duplicated")
        seen.add(identity)
        signature = (physical_type_signatures or {}).get(identity[0], {}).get(identity[1])
        if signature:
            # Keep source-only type information out of persisted knowledge rows.
            row = {**row, "_profile_type_signature": signature}
        columns[identity[0]].append(row)
    engine = database.engine
    dialect = engine.dialect.name
    if dialect in {"elasticsearch", "es"}:
        for name, rows in columns.items():
            reflected = {row["name"]: row for row in rows}
            for index, row in enumerate(rows):
                keyword = row["name"] + ".keyword"
                # Only use a subfield actually returned by this account's
                # reflection. Never invent .keyword for a text-only field.
                if "TEXT" in str(row.get("datatype_orig", "")).upper() and keyword in reflected:
                    rows[index] = {**row, "_es_group_field": keyword}
    if dialect not in {"sqlite", "oracle", "trino", "hive", "mysql", "postgresql", "clickhousedb"} and (
            (traits := traits_for(dialect)) is None or traits.profile_capabilities is None):
        raise ValueError(f"maintenance profiling does not support source dialect {dialect!r}")
    observed_at = (checkpoint.compute("observed_at", lambda: datetime.now(timezone.utc).isoformat())
                   if checkpoint else datetime.now(timezone.utc).isoformat())
    profiles: list[tuple[dict[str, Any], dict[str, Any]]] = []
    summaries: dict[str, tuple[int | None, str]] = {}
    failures: list[str] = []
    enum_groups = {}
    def one_table(item):
        name, table_row = item
        check_cancelled()
        with ExitStack() as connections:
            connection = connections.enter_context(engine.connect())
            return _table_observations(connection, name, columns[name], dialect, observed_at,
                                       combine_aggregates, check_cancelled,
                                       reconnect=lambda: connections.enter_context(engine.connect()),
                                       on_aggregate_fallback=on_aggregate_fallback, on_count_failure=on_count_failure)

    samples = {name: sample for name in tables if sampling is not None
               and (sample := sampling.get(name)) is not None
               and (sample["rows"] is not None or sample["metadata"].get("skipped"))}
    reused = {name for name in tables if table_readings is not None
              and table_readings.get(name, {}).get("reuse")}
    exact_columns = {name: rows for name, rows in columns.items() if name not in samples and name not in reused}
    if include_enum_values:
        # Sample metadata must precede profile rendering, as in registration.
        _enum_observations(batch, {}, sampling, {name: reading for name, reading in (table_readings or {}).items()
                                               if name in samples or name in reused})
    sampled_results = {}
    for name, sample in samples.items():
        if name in reused:
            continue
        check_cancelled()
        saved_fallback = checkpoint.get(json.dumps(["bounded_fallback", name])) if checkpoint else None
        if saved_fallback and all(row["name"] in saved_fallback["columns"] for row in columns[name]):
            sampled_results[name] = (saved_fallback["count"], [(row, saved_fallback["columns"][row["name"]])
                                                               for row in columns[name]], saved_fallback["failures"])
        else:
            sampled_results[name] = _sample_observations(sample, name, columns[name], dialect, observed_at, check_cancelled,
                                                        on_count_failure=on_count_failure, checkpoint=checkpoint)
        progress(len(sampled_results), len(tables))
    exact_progress = lambda done, total: progress(done + len(samples), len(tables))
    if max_workers == 1 and checkpoint is None and not combine_aggregates and not include_enum_values and not combine_grouped_values:
        exact_results = map_tables(one_table, [(name, tables[name]) for name in exact_columns], workers=1,
                             check_cancelled=check_cancelled, progress=exact_progress)
    else:
        pending_names = list(exact_columns)
        if checkpoint:
            pending_names = [name for name, rows in exact_columns.items() if any(
                (saved := checkpoint.get(json.dumps(["column", name, n]), _MISSING)) is _MISSING or saved[1] is not None
                for n in range(len(rows)))]
        shared = (_mysql_shared_relations(engine, pending_names)
                  if combine_aggregates and share_view_results and not (include_enum_values or combine_grouped_values) else set())
        exact_results = _parallel_observations(engine, exact_columns, dialect, observed_at,
                                         combine_aggregates, max_workers, check_cancelled,
                                         exact_progress, on_aggregate_fallback, checkpoint, concurrency, shared, on_shared_view,
                                         include_enum_values=include_enum_values, enum_groups=enum_groups,
                                         combine_grouped_values=combine_grouped_values,
                                         physical_type_signatures=physical_type_signatures,
                                         on_count_failure=on_count_failure, on_unit_retry=on_unit_retry)
    if dialect in {"elasticsearch", "es"} and sampling is not None:
        for index, (name, rows) in enumerate(exact_columns.items()):
            count, original_profiles, original_failures = exact_results[index]
            limited_fields = {row["name"] for row, metrics in original_profiles if metrics.get("workload_limited")}
            if not limited_fields:
                continue
            check_cancelled()
            sample = sampling.force_sample(name, [row["name"] for row in rows],
                reason="服务端拒绝全量聚合的工作量，改用有界样本统计；样本之外的数据未统计")
            if sample["metadata"].get("skipped"):
                on_unit_retry(name, None)
                sample = sampling.retry_failed(name, [row["name"] for row in rows])
            if sample["metadata"].get("skipped"):
                continue  # Keep the actual failed-query evidence; no fabricated values.
            samples[name] = sample
            limited_rows = [row for row in rows if row["name"] in limited_fields]
            sampled_count, sample_profiles, sample_failures = _sample_observations(
                sample, name, limited_rows, dialect, observed_at, check_cancelled,
                on_count_failure=on_count_failure, checkpoint=checkpoint)
            sampled_by_name = {row["name"]: metrics for row, metrics in sample_profiles}
            merged = [(row, sampled_by_name.get(row["name"], metrics))
                      for row, metrics in original_profiles]
            kept_exact = [row["name"] for row, metrics in original_profiles if not metrics.get("observation_error")]
            if kept_exact:
                sample = sampling.annotate_metadata(name, exact_fields_retained=kept_exact,
                    label=sample["metadata"]["label"] + " 部分字段沿用已成功的全量统计。标为样本的字段仅描述本次样本。")
                samples[name] = sample
            sampled_prefixes = tuple(f"{name}.{column}: " for column in limited_fields)
            merged_failures = [failure for failure in original_failures if not failure.startswith(sampled_prefixes)]
            merged_failures.extend(sample_failures)
            exact_count = count if count is not None else sampled_count
            exact_results[index] = exact_count, merged, merged_failures
            if checkpoint:
                checkpoint.set(json.dumps(["bounded_fallback", name]), {"count": exact_count,
                    "columns": {row["name"]: metrics for row, metrics in merged}, "failures": merged_failures})
            if include_enum_values:
                sampled_batch = SourceSchema(batch.source_id, columns=[row for row in batch.columns if row["table_name"] == name])
                _enum_observations(sampled_batch, {}, sampling, {})
                batch.enum_values.extend(sampled_batch.enum_values)
    if include_enum_values:
        # Exact groups are detached; enum construction causes no source reads.
        exact_batch = SourceSchema(batch.source_id, columns=[row for row in batch.columns if row["table_name"] in exact_columns and row["table_name"] not in samples])
        _enum_observations(exact_batch, enum_groups, None, table_readings)
        batch.enum_values.extend(exact_batch.enum_values)
        column_order = {(row["table_name"], row["name"]): n for n, row in enumerate(batch.columns)}
        batch.enum_values.sort(key=lambda row: (column_order[row["table_name"], row["col_name"]], row["value"]))
    reused_results = {}
    for name in reused:
        reading = table_readings[name]
        raw = reading["statistics"]
        reused_results[name] = (raw["row_count"], [(row, _reuse_observation(raw["columns"][row["name"]], row, dialect))
                                                   for row in columns[name]], list(raw["failures"]))
    results_by_name = {**dict(zip(exact_columns, exact_results)), **sampled_results, **reused_results}
    results = [results_by_name[name] for name in tables]
    if read_results is not None:
        for name, (count, table_profiles, _) in zip(tables, results):
            sample = sampling.get(name) if sampling is not None else None
            metadata = sample["metadata"] if sample is not None else {}
            codes = {row["name"]: metrics.get("observation_error_code") for row, metrics in table_profiles}
            denied = [column for column, code in codes.items() if code == "permission"]
            skip_code = metadata.get("skip_reason_code")
            if codes and len(denied) == len(codes):
                skip_code = "permission"
            elif codes and all(code == "invalid_view" for code in codes.values()):
                skip_code = "invalid_view"
            read_results[name] = {
                "read": name not in reused and (count is not None or metadata.get("data_read") is True),
                "codes": codes, "skip_code": skip_code, "denied": denied,
            }
    visible_columns = batch.columns if read_results is None else [
        row for row in batch.columns
        if read_results[row["table_name"]]["skip_code"] not in {"permission", "invalid_view", "no_columns"}
        and row["name"] not in read_results[row["table_name"]]["denied"]
    ]
    for (name, table_row), (count, table_profiles, table_failures) in zip(tables.items(), results):
        if table_readings is not None and name not in reused:
            reading = table_readings.get(name)
            if reading is not None:
                if include_enum_values:
                    reading.setdefault("enums", {"columns": {}})["row_count"] = count
                reading["statistics"] = {"row_count": count, "columns": {row["name"]: _raw_observation(metrics)
                                                                         for row, metrics in table_profiles},
                                         "failures": list(table_failures)}
                reading.setdefault("observed_at", observed_at)
                if count is None or table_failures:
                    reading["complete"] = False
        failures.extend(table_failures)
        access = read_results[name] if read_results is not None else {}
        if access.get("skip_code") in {"permission", "invalid_view", "no_columns"}:
            continue
        denied = set(access.get("denied", ()))
        visible = [row for row in columns[name] if row["name"] not in denied]
        profiles.extend((row, metrics) for row, metrics in table_profiles if row["name"] not in denied)
        if name in samples:
            sample_metadata = samples[name]["metadata"]
            observed = ("unavailable statistics (" + sample_metadata.get("skip_reason", "sample read skipped") + ")"
                        if sample_metadata.get("skipped") else
                        f"{count} observed sample rows; table row count is recorded separately")
        else:
            observed = f"{count} observed rows" if count is not None else "an unknown number of rows (the count query failed)"
        summary = (f"Maintenance observations (unsealed): relation {json.dumps(name, ensure_ascii=False)} has {observed} "
                   f"and {len(visible)} reflected columns. Declared primary-key columns: "
                   + json.dumps([] if denied.intersection(table_row.get("pks") or ())
                                else table_row.get("pks") or [], ensure_ascii=False)
                   + ". Counts describe independent reads; they do not establish business grain or joins.")
        declared_fks = {row["name"]: row["fk_ref"] for row in visible if row.get("fk_ref")}
        if declared_fks:
            summary += " Declared foreign-key references: " + json.dumps(declared_fks, ensure_ascii=False) + "."
        incoming = incoming_foreign_keys(name, visible_columns)
        if incoming:
            references = {f"{row['table_name']}.{row['name']}": row["fk_ref"] for row in incoming}
            summary += " Declared foreign-key incoming references (referenced by): " + json.dumps(references, ensure_ascii=False) + "."
        metadata = table_row.get("knowledge_metadata") or {}
        if name in samples:
            from .sampling import normalized_sampling_metadata
            sample_metadata = normalized_sampling_metadata(samples[name]["metadata"])
            metadata["statistics"] = sample_metadata
            table_row["knowledge_metadata"] = metadata
            summary = sample_metadata["label"] + "\n" + summary
            count = sample_metadata.get("row_count")
            if count is None and sample_metadata["exact"]:
                count = sample_metadata["sample_rows"]
                sample_metadata.update(row_count=count, row_count_is_estimate=False, row_count_source="完整返回的样本行数")
        elif "statistics" in metadata:
            metadata["statistics"].update(exact=count is not None, row_count=count,
                                          row_count_is_estimate=False, row_count_source="全量统计 COUNT(*)")
        statistics = metadata.get("statistics") or {}
        if count is not None:
            metadata["n_rows_provenance"] = {
                "scope": "table", "source": statistics.get("row_count_source", "全量统计 COUNT(*)"),
                "is_estimate": bool(statistics.get("row_count_is_estimate", False)),
            }
            table_row["knowledge_metadata"] = metadata
        for field in ("description", "meaning", "grain", "relationships"):
            if metadata.get(field):
                summary += f" Documented {field} (not empirically verified): " + json.dumps(metadata[field], ensure_ascii=False) + "."
        if metadata.get("conflicts"):
            summary += " Documentation merge conflicts (retained provenance): " + json.dumps(metadata["conflicts"], ensure_ascii=False) + "."
        summaries[name] = count, summary
    same_names: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for row, metrics in profiles:
        same_names.setdefault(row["name"].casefold(), []).append((row, metrics))
    for group in same_names.values():
        for row, metrics in group:
            comparisons = [{"relation": other["table_name"], "column": other["name"], "declared_type": other.get("datatype_orig"),
                            "observations": {key: facts[key] for key in ("row_count", "null_count", "distinct_count", "min", "max", "min_truncated", "max_truncated") if key in facts}}
                           for other, facts in group if other["table_name"] != row["table_name"]]
            if comparisons:
                metrics["same_name_comparisons"] = {
                    "scope": "separate column observations; no joined-row agreement, semantic equivalence, or relationship inferred",
                    "columns": comparisons[:10], "truncated": len(comparisons) > 10,
                }
    originals = {(row["table_name"], row["name"]): row for row in batch.columns}
    for row, metrics in profiles:
        original = originals[row["table_name"], row["name"]]
        if row.get("_es_group_field") and not metrics.get("sampling", {}).get("sampled"):
            metrics["grouped_value_field"] = row["_es_group_field"]
            metrics.setdefault("usage_notes", []).append(
                f"Grouped values were read from reflected keyword subfield {row['_es_group_field']}; its indexing rules may omit some parent values.")
        original["profile_metrics"] = metrics
        original["profile_desc"] = _compose_text(original.get("profile_desc") if table_readings is None else None,
                                                  _render_column(row, metrics))
    for name, (count, summary) in summaries.items():
        row = tables[name]
        if count is not None:
            row["n_rows"] = count
        row["profile_desc"] = _compose_text(row.get("profile_desc") if table_readings is None else None, summary)
    overview = f"Maintenance observations for source {json.dumps(batch.source_id)}: {len(summaries)} scoped relations, {len(visible_columns)} columns.\n"
    for field in ("description", "meaning"):
        if batch.knowledge_metadata.get(field):
            overview += f"Documented source {field} (business claim): " + json.dumps(batch.knowledge_metadata[field], ensure_ascii=False) + ".\n"
    if batch.knowledge_metadata.get("legacy_summary"):
        overview += "Legacy summary (unverified historical knowledge): " + json.dumps(batch.knowledge_metadata["legacy_summary"], ensure_ascii=False) + ".\n"
    if batch.knowledge_metadata.get("conflicts"):
        overview += "Documentation merge conflicts (retained provenance): " + json.dumps(batch.knowledge_metadata["conflicts"], ensure_ascii=False) + ".\n"
    overview += "\n".join(summary for _, summary in summaries.values())
    batch.overview = _compose_text(batch.overview if table_readings is None else None, overview)
    return failures


def _sample_observations(sample, name, rows, dialect, observed_at, check_cancelled,
                         *, on_count_failure=lambda table, detail: None, checkpoint=None):
    """Compute observations from the single fetched sample; never query the source."""
    metadata = sample["metadata"]
    profiles = []
    if metadata.get("skipped"):
        # The sample could not be read: nothing is asserted about these columns,
        # and they are never profiled against the full table instead.
        from .sampling import normalized_sampling_metadata
        metadata = normalized_sampling_metadata(metadata)
        error = _restored_failure({"observation_error": metadata["skip_reason"],
                                   "observation_error_code": metadata.get("skip_reason_code")})
        profiles = [(row, _unobserved(observed_at, error)) for row in rows]
        for _, metrics in profiles:
            _scope_sample_metrics(metrics, metadata)
        return None, profiles, [f"{name}: {metadata['skip_reason']}"]
    if dialect == "sqlite":
        # SQLite's dynamic value types and ordering are preserved by using its
        # existing observation queries against an isolated, in-memory copy.
        local = sa.create_engine("sqlite:///:memory:")
        try:
            with local.connect() as connection:
                quote = connection.dialect.identifier_preparer.quote_identifier
                connection.exec_driver_sql("CREATE TABLE rubik_sample (" + ",".join(quote(column) for column in sample["columns"]) + ")")
                if sample["rows"]:
                    connection.exec_driver_sql("INSERT INTO rubik_sample VALUES (" + ",".join("?" for _ in sample["columns"]) + ")",
                                               [tuple(record) for record in sample["rows"]])
                _, profiles, failures = _table_observations(connection, "rubik_sample", rows, "sqlite", observed_at,
                    True, check_cancelled, reconnect=lambda: connection, on_aggregate_fallback=lambda *_: None,
                    on_count_failure=lambda _table, detail: on_count_failure(name, detail))
        finally:
            local.dispose()
    else:
        failures = []
        for row in rows:
            check_cancelled()
            try:
                if row["name"] in metadata.get("denied_columns", ()):
                    raise _ProfileFailure("permission")
                key = json.dumps(["sample_column", name, row["name"]])
                metrics = checkpoint.get(key, _MISSING) if checkpoint else _MISSING
                if metrics is _MISSING:
                    metrics = _sample_column(sample, name, row, dialect, observed_at)
                    if checkpoint:
                        checkpoint.set(key, metrics)
            except Exception as exc:
                # One column's facts (mixed value types, a column missing from a
                # resumed sample, oversized documented values) must not fail the build.
                check_cancelled()
                metrics = _unobserved(observed_at, exc)
                failures.append(f"{name}.{row['name']}: {_failure_note(exc)}")
            profiles.append((row, metrics))
    for row, metrics in profiles:
        _scope_sample_metrics(metrics, metadata)
        database_statistics = metadata.get("database_statistics", {}).get(row["name"])
        if database_statistics:
            metrics["database_statistics"] = dict(database_statistics)
        if (row.get("knowledge_metadata") or {}).get("enum_from_sample"):
            metrics["enum_from_sample"] = True
    return len(sample["rows"]), profiles, failures


def _scope_sample_metrics(metrics, metadata):
    """Keep numeric fields compatible while qualifying each sampled observation."""
    from .sampling import normalized_sampling_metadata
    metadata = normalized_sampling_metadata(metadata)
    from_sample = bool(metadata.get("sampled")) and not metadata.get("exact", False)
    scope = "sample" if from_sample else "table"
    provenance = {"scope": scope, "from_sample": from_sample}
    metrics.update(provenance)
    metrics["sampling"] = {key: value for key, value in metadata.items()
                           if key not in {"database_statistics", "database_statistics_missing_columns", "catalog_statistics"}}
    fields = ("row_count", "non_null_count", "null_count", "distinct_count", "min", "max", "min_length", "max_length",
              "text_length", "empty_string_count", "storage_types", "top_values", "inferred_format", "anomalies")
    metrics["metric_provenance"] = {key: dict(provenance) for key in fields if key in metrics}
    metrics["values_scope"] = scope
    metrics["values_from_sample"] = from_sample
    if from_sample:
        metrics["values_complete_within_sample"] = metrics.get("values_complete_within_sample", metrics.get("values_complete", False))
        metrics["values_complete"] = False
        metrics["statistics_guidance"] = (
            "These are sample statistics. To answer full-table extremes, distinct counts, totals, or absence, "
            "you must query the source with SQL MIN/MAX, COUNT(DISTINCT ...), COUNT(*), or a filtered existence query. "
            "Values absent from the sample may exist elsewhere in the table.")
        notes = metrics.setdefault("usage_notes", [])
        if metrics["statistics_guidance"] not in notes:
            notes.append(metrics["statistics_guidance"])
    for anomaly in metrics.get("anomalies", []):
        anomaly.update(provenance)
    for check in metrics.get("documentation_checks", {}).values():
        if isinstance(check, dict):
            check.update(provenance)


def _sample_column(sample, name, row, dialect, observed_at):
    position = sample["columns"].index(row["name"])
    values = [record[position] for record in sample["rows"]]
    supported, text, binary = _capabilities(row.get("datatype_orig") or "unknown", dialect)
    # Oracle's driver already returns empty source VARCHARs as NULL.
    non_null = [value for value in values if value is not None]
    facts = {"row_count": len(values), "non_null_count": len(non_null)}
    groups = Counter(non_null) if "distinct_count" in supported or "top_k" in supported else None
    if "distinct_count" in supported:
        facts["distinct_count"] = len(groups)
    def bounded(value):
        return value[:_VALUE_CHARS // 2] if binary and isinstance(value, bytes) else value[:_VALUE_CHARS] if text else value
    for metric in ("min", "max"):
        if metric in supported:
            extreme = getattr(__import__("builtins"), metric)(non_null) if non_null else None
            facts[metric] = bounded(extreme) if extreme is not None else None
            if text or binary:
                facts[metric + "_length"] = len(extreme) if extreme is not None else None
    if text:
        lengths = [len(value) for value in non_null]
        facts.update(length_min=min(lengths) if lengths else None, length_max=max(lengths) if lengths else None,
                     length_avg=sum(lengths) / len(lengths) if lengths else None)
        if dialect != "oracle":
            facts["empty_string_count"] = sum(value == "" for value in non_null)
    expected = _expected_values(row)
    if expected is not None and "distinct_count" in supported:
        facts["_expected_counts"] = [sum(value == claim for value in non_null) for claim in expected]
    grouped = None
    if "top_k" in supported:
        ordered = sorted(groups.items(), key=lambda item: (-item[1], item[0]))[:_VALUE_LIMIT + 1]
        grouped = [{"value": bounded(value), "count": count,
                    **({"value_length": len(value)} if text or binary else {})} for value, count in ordered]
    return _observe(None, _observation_table(name), row, dialect, observed_at,
                    aggregate_facts=facts, grouped_values=grouped)


def _observation_table(name):
    relation = RelationIdentifier.from_stable_id(name)
    return sa.table(sa.sql.quoted_name(relation.relation, True),
                    schema=None if relation.schema is None else sa.sql.quoted_name(relation.schema, True))


def _column_aggregate_expressions(table, row, dialect):
    aggregate, _, supported, _ = _column_queries(table, row, dialect)
    facts = [expression for expression in aggregate.selected_columns if expression.name != "row_count"]
    expected = _expected_values(row)
    checks = (_expected_expressions(_profile_column(row, dialect), expected, dialect)
              if expected is not None and "distinct_count" in supported else None)
    return facts, checks


def _result_column_limit(dialect):
    if dialect == "sqlite":
        from contextlib import closing
        with closing(sqlite3.connect(":memory:")) as connection:
            return connection.getlimit(sqlite3.SQLITE_LIMIT_COLUMN)
    # PostgreSQL Appendix K and the Oracle SQL SELECT-list limit.
    return {"postgresql": 1664, "oracle": 1000}.get(dialect)


def _aggregate_batches(table, rows, dialect, indices, limit):
    # A column generates at most 110 expressions, including 100 documented values.
    if limit is None or len(indices) * 110 + 1 <= limit:
        return [indices]
    batches, batch, width = [], [], 1  # one common COUNT(*)
    for index in indices:
        try:
            facts, checks = _column_aggregate_expressions(table, rows[index], dialect)
            size = len(facts) + len(checks or ())
        except Exception:
            # The existing runtime fallback reports the generation error for this column.
            size = limit
        if batch and width + size > limit:
            batches.append(tuple(batch))
            batch, width = [], 1
        batch.append(index)
        width += size
    if batch:
        batches.append(tuple(batch))
    return batches


def _grouped_batches(table, rows, dialect, indices, limit, include_enum_values, signatures, branch_limit):
    if limit is None or (len(indices) <= branch_limit and len(indices) * 4 + 2 <= limit):
        return [indices]
    batches, batch, slots = [], [], set()
    for index in indices:
        row = rows[index]
        try:
            top = _grouped_query(table, row, dialect, include_enum_values)
        except Exception:
            if batch:
                batches.append(tuple(batch))
            batches.append((index,))
            batch, slots = [], set()
            continue
        signature = (signatures or {}).get(row["name"])
        keys = {_grouped_slot(index, name, signature, signatures is not None)
                for name in top.selected_columns.keys()} if top is not None else set()
        if batch and (len(batch) >= branch_limit or len(slots | keys) + 2 > limit):
            batches.append(tuple(batch))
            batch, slots = [], set()
        batch.append(index)
        slots.update(keys)
    if batch:
        batches.append(tuple(batch))
    return batches


def _combined_query(table, rows, dialect):
    """The same scalar expressions as individual observations, with unique aliases."""
    expressions = [sa.func.count().label("row_count")]
    keys = []
    expected_keys = []
    for index, row in enumerate(rows):
        facts, checks = _column_aggregate_expressions(table, row, dialect)
        keys.append([expression.name for expression in facts])
        expressions.extend(expression.label(f"c{index}_{expression.name}") for expression in facts)
        expected_keys.append(None if checks is None else [f"c{index}_expected_{i}" for i in range(len(checks))])
        if checks:
            expressions.extend(expression.label(key) for expression, key in zip(checks, expected_keys[-1]))
    return sa.select(*expressions).select_from(table), keys, expected_keys


def _unpack_facts(combined, keys, expected_keys):
    result = [{"row_count": combined["row_count"], **{key: combined[f"c{index}_{key}"] for key in names}}
              for index, names in enumerate(keys)]
    for facts, names in zip(result, expected_keys):
        if names is not None:
            facts["_expected_counts"] = [combined[key] for key in names]
    return result


def _combined_facts(connection, table, rows, dialect):
    query, keys, expected_keys = _combined_query(table, rows, dialect)
    stage = "execute"
    try:
        response = connection.execute(query)
        stage = "decode"
        combined = response.mappings().one()
        return _unpack_facts(combined, keys, expected_keys)
    except Exception as exc:
        exc.aggregate_stage = stage
        exc.aggregate_columns = len(rows)
        raise


def _mysql_shared_query(table, rows, *, include_facts=True):
    """Materialize a view projection once for independent, type-preserving scans.

    Each column's top-K stays in its own typed result columns. SQL ROW_NUMBER
    carries the original database ordering; no JSON/UNION coercion is involved.
    MySQL permits 61 tables per query block: ranks + facts + at most 59 top-Ks.
    """
    source = sa.select(*(sa.column(sa.sql.quoted_name(row["name"], True)) for row in rows)).select_from(table).cte("rubik_source")
    hint = "/*+ NO_MERGE(rubik_source) */"
    ranks = sa.union_all(*(sa.select(sa.literal(n).label("_rank")) for n in range(1, _VALUE_LIMIT + 2))).cte("rubik_ranks")
    selected = [ranks.c._rank]
    joined = ranks
    keys = expected_keys = None
    if include_facts:
        aggregate, keys, expected_keys = _combined_query(source, rows, "mysql")
        facts = aggregate.prefix_with(hint).cte("rubik_facts")
        selected.extend(facts.c)
        joined = joined.join(facts, sa.true())
    grouped_keys = []
    for index, row in enumerate(rows):
        _, top, _, _ = _column_queries(source, row, "mysql")
        if top is None:
            grouped_keys.append(None)
            continue
        names = [expression.name for expression in top.selected_columns]
        rank = sa.func.row_number().over(order_by=(sa.func.count().desc(),
            sa.column(sa.sql.quoted_name(row["name"], True)).asc())).label("_rank")
        group = top.add_columns(rank).prefix_with(hint).cte(f"rubik_top_{index}")
        joined = joined.outerjoin(group, group.c._rank == ranks.c._rank)
        selected.extend(group.c[name].label(f"g{index}_{name}") for name in names)
        grouped_keys.append(names)
    query = sa.select(*selected).select_from(joined).order_by(ranks.c._rank)
    return query, keys, expected_keys, grouped_keys


def _mysql_shared_observations(connection, table, rows, *, include_facts=True):
    query, keys, expected_keys, grouped_keys = _mysql_shared_query(table, rows, include_facts=include_facts)
    stage = "execute"
    try:
        response = connection.execute(query)
        stage = "decode"
        records = list(response.mappings())
        facts = _unpack_facts(records[0], keys, expected_keys) if include_facts else None
        groups = [None if names is None else [
            {name: record[f"g{index}_{name}"] for name in names}
            for record in records if record[f"g{index}_count"] is not None]
            for index, names in enumerate(grouped_keys)]
        return facts, groups
    except Exception as exc:
        exc.aggregate_stage = stage
        exc.aggregate_columns = len(rows)
        raise


def _mysql_shared_relations(engine, names):
    """Limit sharing to supported, complex views; never enumerate other schemas."""
    if engine.dialect.name != "mysql" or not names:
        return set()
    import sqlglot
    from sqlglot import exp

    selected = set()
    try:
        with engine.connect() as connection:
            if getattr(connection.dialect, "is_mariadb", False) or (connection.dialect.server_version_info or ()) < (8, 0):
                return selected
            inspector = sa.inspect(connection)
            by_schema = {}
            for name in names:
                relation = RelationIdentifier.from_stable_id(name)
                by_schema.setdefault(relation.schema, {})[relation.relation] = name
            for schema, relations in by_schema.items():
                views = set(inspector.get_view_names(schema=schema))
                for view in views & relations.keys():
                    try:
                        definition = inspector.get_view_definition(view, schema=schema)
                        tree = sqlglot.parse_one(definition, read="mysql")
                        if tree.find(exp.Join, exp.Union, exp.Group, exp.Window) is None:
                            continue
                        body = tree.expression if isinstance(tree, exp.Create) else tree
                        # A nested/cross-schema view can hide volatile expressions.
                        # Keep its original reads rather than assume determinism
                        # from only the selected view's outer definition.
                        if any((ref.db and ref.db != schema) or ref.name in views
                               for ref in body.find_all(exp.Table)):
                            continue
                        volatile = {"RAND", "RANDOM", "UUID", "UUID_SHORT", "CURRENT_DATE", "CURRENT_TIME",
                                    "CURRENT_TIMESTAMP", "NOW", "SYSDATE", "UTC_TIMESTAMP", "SLEEP", "BENCHMARK"}
                        if any(isinstance(fn, exp.Anonymous) or fn.sql_name().upper() in volatile for fn in tree.find_all(exp.Func)):
                            continue
                        selected.add(relations[view])
                    except (sa.exc.SQLAlchemyError, sqlglot.errors.SqlglotError):
                        continue  # Missing SHOW VIEW or an unknown dialect keeps the original SQL.
    except sa.exc.SQLAlchemyError:
        return set()
    return selected


def _shared_batches(indices, workers):
    if not indices:
        return []
    # Keep enough independent batches to use the caller's existing budget. The
    # 59-column ceiling follows MySQL's 61-table join limit (ranks + facts).
    size = min(59, max(1, math.ceil(len(indices) / max(1, workers))))
    return [tuple(indices[start:start + size]) for start in range(0, len(indices), size)]


@dataclass
class _TableObservations:
    name: str
    rows: list
    table: Any
    pending_columns: int
    profiles: list
    facts: list | None = None
    count: int | None = None
    failures: list[str] = field(default_factory=list)
    fact_ready: set = field(default_factory=set)
    values: dict = field(default_factory=dict)
    scheduled: set = field(default_factory=set)
    reported_fallback: bool = False
    #: Set by a worker when any of this table's statements timed out.
    timeout_note: str | None = None
    abandoned: bool = False


def _parallel_observations(engine, columns, dialect, observed_at, combine, workers,
                           check_cancelled, progress, on_aggregate_fallback, checkpoint=None, concurrency=None,
                           shared_relations=(), on_shared_view=lambda table, fields, batches: None,
                           *, include_enum_values=False, enum_groups=None, combine_grouped_values=False,
                           physical_type_signatures=None, on_count_failure=lambda table, detail: None,
                           on_unit_retry=lambda table, field: None):
    """One pool for aggregates, independent grouped values, and final observations.

    Failed aggregate groups split without discarding successful groups. Completed
    columns and successful SQL units survive restart; failed observations do not.
    """
    states = [_TableObservations(name, rows, _observation_table(name), len(rows), [None] * len(rows))
              for name, rows in columns.items()]
    ready = deque()
    deferred = deque()
    retried = set()
    fixed_failures = set()
    pending = {}
    completed = 0
    finished = set()

    def key_for(task):
        kind, index, unit = task
        if include_enum_values and kind == "values":
            kind = "enum_grouped_values"
        return json.dumps([kind, states[index].name, unit])

    def reusable(kind, result):
        if result is _MISSING:
            return False
        if kind == "aggregate":
            return result[1] is not None
        if kind in {"shared", "shared_values", "merged_values"}:
            return result[2] is None
        if kind in {"column", "values"}:
            return result[1] is None
        return not result[2]

    # Restore completed columns before scheduling: they need no aggregate or top-K.
    result_limit = _result_column_limit(dialect)
    grouped_branch_limit = 500 if dialect == "sqlite" else math.inf
    for index, st in enumerate(states):
        st.facts = [None] * len(st.rows)
        for n in range(len(st.rows)):
            if include_enum_values:
                saved_values = checkpoint.get(key_for(("values", index, n)), _MISSING) if checkpoint else _MISSING
                if reusable("values", saved_values):
                    st.values[n] = saved_values[0]
            saved = checkpoint.get(key_for(("column", index, n)), _MISSING) if checkpoint else _MISSING
            if reusable("column", saved):
                st.profiles[n] = saved
                st.pending_columns -= 1
                st.count = saved[0].get("row_count", st.count)
        missing_enums = include_enum_values and any(_enum_candidate(row) and n not in st.values
                                                    for n, row in enumerate(st.rows))
        if st.rows and st.pending_columns == 0 and not missing_enums:
            completed += 1
            finished.add(index)
            progress(completed, len(states))
            continue
        note = checkpoint.get(json.dumps(["abandoned", st.name])) if checkpoint and dialect not in {"elasticsearch", "es"} else None
        if note:
            # A resumed build does not rerun a table whose statistics timed out.
            st.abandoned = True
            for n, result in enumerate(st.profiles):
                if result is None:
                    failure = _restored_failure({"observation_error": note})
                    note = _failure_note(failure)
                    st.profiles[n] = (_unobserved(observed_at, failure), f"{st.name}.{st.rows[n]['name']}: {note}")
                    st.pending_columns -= 1
            completed += 1
            finished.add(index)
            progress(completed, len(states))
            continue
        remaining = tuple(n for n, result in enumerate(st.profiles) if result is None)
        for n in remaining:
            fact = checkpoint.get(key_for(("facts", index, n)), _MISSING) if checkpoint else _MISSING
            if fact is not _MISSING:
                st.facts[n] = fact
                st.fact_ready.add(n)
                st.count = fact["row_count"]
            saved_values = checkpoint.get(key_for(("values", index, n)), _MISSING) if checkpoint else _MISSING
            if reusable("values", saved_values):
                st.values[n] = saved_values[0]
        # Reuse successful pre-upgrade aggregate checkpoints, but not cached fallbacks.
        old = checkpoint.get(key_for(("aggregate", index, tuple(range(len(st.rows))))), _MISSING) if checkpoint else _MISSING
        if not reusable("aggregate", old):
            old = checkpoint.get(json.dumps(["aggregate", st.name, None]), _MISSING) if checkpoint else _MISSING
        if combine and reusable("aggregate", old):
            st.count, st.facts = old[0], old[1]
            st.fact_ready.update(remaining)
        missing_facts = tuple(n for n in remaining if n not in st.fact_ready)
        if st.name in shared_relations:
            capacity = concurrency.current if concurrency else workers
            both = [n for n in missing_facts if n not in st.values]
            values_only = [n for n in remaining if n in st.fact_ready and n not in st.values]
            batches = _shared_batches(both, capacity)
            value_batches = _shared_batches(values_only, capacity)
            ready.extend(("shared", index, group) for group in batches)
            ready.extend(("shared_values", index, group) for group in value_batches)
            missing_facts = tuple(n for n in missing_facts if n in st.values)
            if batches or value_batches:
                on_shared_view(st.name, len(both) + len(values_only), len(batches) + len(value_batches))
        if missing_facts and combine:
            ready.extend(("aggregate", index, group) for group in
                         _aggregate_batches(st.table, st.rows, dialect, missing_facts, result_limit))
        elif missing_facts or not st.rows:
            ready.append(("aggregate", index, missing_facts))
    for index, st in enumerate(states):
        if st.name not in shared_relations and not st.abandoned:
            needed = tuple(n for n, result in enumerate(st.profiles) if n not in st.values and (
                result is None or (include_enum_values and _enum_candidate(st.rows[n]))))
            if (combine_grouped_values or include_enum_values) and dialect not in {"elasticsearch", "es"} and needed:
                groups = _grouped_batches(st.table, st.rows, dialect, needed, result_limit, include_enum_values,
                                          (physical_type_signatures or {}).get(st.name), grouped_branch_limit)
                ready.extend(("merged_values", index, group) for group in groups)
            else:
                ready.extend(("values", index, n) for n in needed)

    def execute(task):
        check_cancelled()
        kind = task[0]
        key = key_for(task)
        saved = checkpoint.get(key, _MISSING) if checkpoint else _MISSING
        if reusable(kind, saved):
            return saved
        fixed_failures.discard(task)
        result = query(task)
        if checkpoint and reusable(kind, result):
            checkpoint.set(key, result)
            if kind == "aggregate":
                # Persist successful facts independently of grouped values. A
                # restart must not rescan an expensive aggregate just because its
                # column's top-K was still in flight.
                for n, fact in zip(task[2], result[1], strict=True):
                    checkpoint.set(key_for(("facts", task[1], n)), fact)
            elif kind in {"shared", "shared_values", "merged_values"}:
                facts, groups, _ = result
                for position, n in enumerate(task[2]):
                    if facts is not None:
                        checkpoint.set(key_for(("facts", task[1], n)), facts[position])
                    checkpoint.set(key_for(("values", task[1], n)), (groups[position], None))
        return result

    def query(task):
        kind, index, column_index = task
        st = states[index]
        dtype = (st.rows[column_index].get("datatype_orig", "") if kind in {"column", "values"} else
                 len(column_index) if kind in {"shared", "shared_values", "merged_values"} else "")
        # Pure result assembly must not teach the limiter that database work is cheap.
        observes_sql = kind != "column" or st.facts[column_index] is None or dialect == "sqlite"
        with concurrency.measure((st.name, kind, dtype)) if concurrency and observes_sql else nullcontext():
            return retry_source_read(lambda retry: query_on_connection(task, retry), check_cancelled)

    def query_on_connection(task, retry):
        kind, index, column_index = task
        st = states[index]
        check_cancelled()
        try:
            connection = engine.connect()
        except (sa.exc.DBAPIError, sa.exc.TimeoutError) as exc:
            if dialect in {"elasticsearch", "es"} and _fixed_source_unit_error(exc):
                fixed_failures.add(task)
            # A new connection can fail during the server handshake, before the
            # statement-specific handlers exist. Keep the same task result
            # protocol so combined reads can fall back and failed column units
            # remain retryable instead of aborting all completed observations.
            if concurrency:
                concurrency.failed(exc)
            retry(exc)
            check_cancelled()
            if kind == "count" or (kind == "aggregate" and (not combine or not st.rows)):
                _record_count_failure(exc, st.name, on_count_failure)
            elif kind != "column":
                _log_failure(exc, f"{st.name} {kind} connection")
            if kind in {"shared", "shared_values", "merged_values"}:
                return None, None, exc
            if kind == "values":
                return None, exc
            if kind == "column":
                note = f"{st.name}.{st.rows[column_index]['name']}: {_failure_note(exc)}"
                return _unobserved(observed_at, exc), note
            return None, None, ([exc] if kind == "aggregate" and combine and st.rows
                                else [f"{st.name}: {_failure_note(exc)}"])
        with connection:
            def recover():
                try:
                    connection.rollback()
                except Exception:
                    pass

            if kind == "merged_values":
                try:
                    groups = _combined_grouped_values(connection, st.table, [st.rows[n] for n in column_index], dialect,
                        include_enum_values=include_enum_values,
                        physical_type_signatures=(physical_type_signatures or {}).get(st.name))
                    return None, groups, None
                except Exception as exc:
                    if concurrency:
                        concurrency.failed(exc)
                    recover()
                    connection.invalidate()
                    retry(exc)
                    check_cancelled()
                    # A rejected/expired combined statement has its own fresh
                    # per-column fallback. Only a column timeout abandons a table.
                    return None, None, exc

            if kind in {"shared", "shared_values"}:
                try:
                    facts, groups = _mysql_shared_observations(connection, st.table, [st.rows[n] for n in column_index],
                                                             include_facts=kind == "shared")
                    return facts, groups, None
                except Exception as exc:
                    if concurrency:
                        concurrency.failed(exc)
                    recover()
                    connection.invalidate()
                    retry(exc)
                    check_cancelled()
                    if timed_out(exc):
                        _log_failure(exc, f"{st.name} shared statistics timeout")
                        st.timeout_note = _failure_note(exc)
                    return None, None, exc

            if kind == "column":
                row = st.rows[column_index]
                try:
                    metrics = _observe(connection, st.table, row, dialect, observed_at,
                                       aggregate_facts=st.facts[column_index], grouped_values=st.values[column_index])
                    return metrics, None
                except Exception as exc:
                    if dialect in {"elasticsearch", "es"} and _fixed_source_unit_error(exc):
                        fixed_failures.add(task)
                    if concurrency:
                        # The observation contract records failed columns instead
                        # of raising; still feed congestion to the controller.
                        concurrency.failed(exc)
                    recover()
                    retry(exc)
                    if timed_out(exc):
                        st.timeout_note = _failure_note(exc)
                    return _unobserved(observed_at, exc), f"{st.name}.{row['name']}: {_failure_note(exc)}"
            if kind == "values":
                try:
                    return _read_grouped_values(connection, st.table, st.rows[column_index], dialect, include_enum_values), None
                except Exception as exc:
                    if dialect in {"elasticsearch", "es"} and _fixed_source_unit_error(exc):
                        fixed_failures.add(task)
                    _log_failure(exc, f"{st.name}.{st.rows[column_index]['name']} values")
                    if concurrency:
                        concurrency.failed(exc)
                    recover()
                    retry(exc)
                    if timed_out(exc):
                        st.timeout_note = _failure_note(exc)
                    return None, exc
            if kind == "aggregate" and combine and st.rows:
                try:
                    facts = _combined_facts(connection, st.table, [st.rows[n] for n in column_index], dialect)
                    return int(facts[0]["row_count"]), facts, []
                except Exception as exc:
                    if dialect in {"elasticsearch", "es"} and _fixed_source_unit_error(exc):
                        fixed_failures.add(task)
                    _log_failure(exc, f"{st.name} aggregate")
                    if concurrency:
                        concurrency.failed(exc)
                    recover()
                    # No column reuses a connection discarded by Hive or another driver.
                    connection.invalidate()
                    retry(exc)
                    check_cancelled()
                    if timed_out(exc):
                        st.timeout_note = _failure_note(exc)
                    return None, None, [exc]
            try:
                count = int(connection.execute(sa.select(sa.func.count()).select_from(st.table)).scalar_one())
                return count, None, []
            except Exception as exc:
                if dialect in {"elasticsearch", "es"} and _fixed_source_unit_error(exc):
                    fixed_failures.add(task)
                _record_count_failure(exc, st.name, on_count_failure)
                if concurrency:
                    concurrency.failed(exc)
                recover()
                retry(exc)
                return None, None, [f"{st.name}: {_failure_note(exc)}"]

    def finish_table(index):
        nonlocal completed
        if index in finished:
            return
        finished.add(index)
        completed += 1
        progress(completed, len(states))

    def abandon(index):
        """Stop a table after a timeout: halving and retrying its column groups
        would rerun the same full scans until each one times out again."""
        st = states[index]
        st.abandoned = True
        failure = _ProfileFailure("table_timeout")
        note = _failure_note(failure)
        kept = [task for task in ready if task[1] != index]
        ready.clear()
        ready.extend(kept)
        for n, result in enumerate(st.profiles):
            if result is None:
                st.profiles[n] = (_unobserved(observed_at, failure), f"{st.name}.{st.rows[n]['name']}: {note}")
                st.pending_columns -= 1
        if checkpoint:
            checkpoint.set(json.dumps(["abandoned", st.name]), note)
        finish_table(index)

    def release_columns(index):
        st = states[index]
        for n in st.fact_ready:
            if n in st.values and n not in st.scheduled and st.profiles[n] is None:
                st.scheduled.add(n)
                facts = st.facts[n]
                row = st.rows[n]
                metadata = row.get("knowledge_metadata") or {}
                expected = metadata.get("expected_values") if isinstance(metadata, Mapping) else _MISSING
                supported, _, _ = _capabilities(row.get("datatype_orig") or "unknown", dialect)
                if dialect != "sqlite" and facts is not None and (
                        expected is None or "_expected_counts" in facts or "distinct_count" not in supported):
                    # No SQL remains: don't queue a new task or acquire a connection
                    # merely to join two detached results and format their evidence.
                    try:
                        result = (_observe(None, st.table, row, dialect, observed_at,
                                           aggregate_facts=facts, grouped_values=st.values[n]), None)
                    except Exception as exc:
                        result = (_unobserved(observed_at, exc), f"{st.name}.{row['name']}: {_failure_note(exc)}")
                    if checkpoint and reusable("column", result):
                        checkpoint.set(key_for(("column", index, n)), result)
                    st.profiles[n] = result
                    st.pending_columns -= 1
                    if st.pending_columns == 0:
                        finish_table(index)
                else:
                    ready.appendleft(("column", index, n))

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="source-statistics")
    try:
        for index in range(len(states)):
            release_columns(index)
        while ready or pending or deferred:
            check_cancelled()
            if not ready and not pending and deferred:
                ready.extend(deferred)
                deferred.clear()
            if concurrency:
                concurrency.demand(len(ready) + len(pending))
            while ready and len(pending) < (concurrency.current if concurrency else workers):
                check_cancelled()
                task = ready.popleft()
                pending[pool.submit(execute, task)] = task
            done, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
            check_cancelled()
            for future in done:
                kind, index, column_index = pending.pop(future)
                st = states[index]
                result = future.result()
                if st.abandoned:
                    continue
                if dialect in {"elasticsearch", "es"}:
                    task = (kind, index, column_index)
                    # First exhaust healthy peers; retry an individual failed
                    # field once. Aggregate groups split into smaller units by
                    # the existing scheduler instead of replaying a heavy group.
                    failed = (result[1] is not None if kind in {"column", "values"} else
                              bool(result[2]) if kind in {"aggregate", "count"} else False)
                    st.timeout_note = None
                    if failed and task not in fixed_failures and task not in retried and (kind != "aggregate" or len(column_index) <= 1):
                        retried.add(task)
                        deferred.append(task)
                        field_name = (st.rows[column_index]["name"] if kind in {"column", "values"} else
                                      st.rows[column_index[0]]["name"] if kind == "aggregate" and len(column_index) == 1 else None)
                        on_unit_retry(st.name, field_name)
                        continue
                elif st.timeout_note:
                    abandon(index)
                    continue
                if kind in {"shared", "shared_values", "merged_values"}:
                    facts, groups, error = result
                    if error is None:
                        for position, n in enumerate(column_index):
                            if facts is not None:
                                st.facts[n] = facts[position]
                                st.fact_ready.add(n)
                                st.count = facts[position]["row_count"]
                            st.values[n] = groups[position]
                        release_columns(index)
                        if st.pending_columns == 0:
                            finish_table(index)
                    else:
                        if not st.reported_fallback:
                            st.reported_fallback = True
                            on_aggregate_fallback(st.name, error)
                        if kind == "merged_values":
                            ready.extendleft(("values", index, n) for n in reversed(column_index) if n not in st.values)
                        elif len(column_index) > 1:
                            middle = len(column_index) // 2
                            ready.appendleft((kind, index, column_index[middle:]))
                            ready.appendleft((kind, index, column_index[:middle]))
                        else:
                            n = column_index[0]
                            if n not in st.fact_ready:
                                ready.appendleft(("aggregate", index, column_index))
                            if n not in st.values:
                                ready.appendleft(("values", index, n))
                elif kind == "aggregate":
                    count, facts, errors = result
                    if count is not None:
                        st.count = count
                    if facts is not None:
                        for n, fact in zip(column_index, facts, strict=True):
                            st.facts[n] = fact
                        st.fact_ready.update(column_index)
                    elif combine and st.rows:
                        if errors and not st.reported_fallback:
                            st.reported_fallback = True
                            on_aggregate_fallback(st.name, errors[0])
                        unfinished = tuple(n for n in column_index if st.profiles[n] is None)
                        if unfinished != column_index:
                            # A parallel top-K may already have identified the bad
                            # column. The remaining group has never failed by itself.
                            if unfinished:
                                ready.appendleft(("aggregate", index, unfinished))
                        elif len(column_index) > 1:
                            middle = len(column_index) // 2
                            ready.appendleft(("aggregate", index, column_index[middle:]))
                            ready.appendleft(("aggregate", index, column_index[:middle]))
                        else:
                            st.fact_ready.update(column_index)
                    else:
                        st.failures.extend(errors)
                        st.fact_ready.update(column_index)
                    release_columns(index)
                    if not st.rows:
                        finish_table(index)
                elif kind == "values":
                    groups, error = result
                    if error is not None:
                        # Deferred retries have finished. Scope the refusal to this field.
                        note = _failure_note(error)
                        failure = _restored_failure({"observation_error": note})
                        metrics = _unobserved(observed_at, failure)
                        if _heavy_source_error(error):
                            metrics["workload_limited"] = True
                        st.profiles[column_index] = (metrics, f"{st.name}.{st.rows[column_index]['name']}: {note}")
                        st.pending_columns -= 1
                        if st.pending_columns == 0:
                            if st.count is None and combine:
                                ready.append(("count", index, None))
                            else:
                                finish_table(index)
                    else:
                        st.values[column_index] = groups
                        release_columns(index)
                        if st.pending_columns == 0:
                            finish_table(index)
                elif kind == "column":
                    st.profiles[column_index] = result
                    st.pending_columns -= 1
                    if st.pending_columns == 0:
                        if st.count is None and combine:
                            # Preserve the first successful column in schema order, not arrival order.
                            st.count = next((metrics["row_count"] for metrics, _ in st.profiles
                                             if "row_count" in metrics), None)
                            if st.count is None:
                                ready.append(("count", index, None))
                                continue
                        finish_table(index)
                else:  # All columns failed: retain the original final row-count attempt.
                    st.count, _, failures = result
                    st.failures.extend(failures)
                    finish_table(index)
    finally:
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)

    results = []
    for st in states:
        if enum_groups is not None:
            enum_groups[st.name] = {st.rows[n]["name"]: groups for n, groups in st.values.items()
                                    if _enum_candidate(st.rows[n]) and groups is not None}
        profiles = [(row, metrics) for row, (metrics, _) in zip(st.rows, st.profiles, strict=True)]
        column_failures = [note for _, note in st.profiles if note]
        # With combined aggregates, the standalone count is only attempted last.
        failures = column_failures + st.failures if combine and st.rows else st.failures + column_failures
        results.append((st.count, profiles, failures))
    return results


def _table_observations(connection, name, rows, dialect, observed_at, combine, check_cancelled, *, reconnect,
                        on_aggregate_fallback, on_count_failure=lambda table, detail: None):
    """Share exact scalar aggregates, retaining all original grouped/metadata queries.

    A rejected combined statement falls back once to the original column queries;
    successful results are rendered by the same observation code as before.
    """
    table = _observation_table(name)
    profiles, failures = [], []
    facts = None

    def recover():
        try:
            connection.rollback()
        except Exception:
            pass

    if combine and rows:
        check_cancelled()
        try:
            batches = _aggregate_batches(table, rows, dialect, tuple(range(len(rows))), _result_column_limit(dialect))
            facts = [fact for batch in batches for fact in
                     _combined_facts(connection, table, [rows[n] for n in batch], dialect)]
        except Exception as exc:
            recover()
            # Hive closes its transport on a rejected operation. A fresh checkout
            # also resets the statement guard before the original queries resume.
            connection.invalidate()
            connection.close()
            check_cancelled()
            on_aggregate_fallback(name, exc)
            connection = reconnect()
    count = int(facts[0]["row_count"]) if facts else None
    if not combine or not rows:
        check_cancelled()
        try:
            count = int(connection.execute(sa.select(sa.func.count()).select_from(table)).scalar_one())
        except Exception as exc:
            _record_count_failure(exc, name, on_count_failure)
            recover()
            failures.append(f"{name}: {_failure_note(exc)}")
    for index, row in enumerate(rows):
        check_cancelled()
        try:
            metrics = (_observe(connection, table, row, dialect, observed_at, aggregate_facts=facts[index])
                       if facts is not None else _observe(connection, table, row, dialect, observed_at))
            profiles.append((row, metrics))
            if count is None and combine:
                count = metrics["row_count"]
        except Exception as exc:
            recover()
            profiles.append((row, _unobserved(observed_at, exc)))
            failures.append(f"{name}.{row['name']}: {_failure_note(exc)}")
    if count is None and combine and rows:
        check_cancelled()
        try:
            count = int(connection.execute(sa.select(sa.func.count()).select_from(table)).scalar_one())
        except Exception as exc:
            _record_count_failure(exc, name, on_count_failure)
            recover()
            failures.append(f"{name}: {_failure_note(exc)}")
    return count, profiles, failures
