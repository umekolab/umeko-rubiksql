"""Conservatively verify grouped JDBC Top-N against one native composite page.

Only the documented OpenDistro v1.13.0.0 Project/Limit/Sort/IndexScan
explain shape is accepted. Unknown plans, incomplete pages and unequal results
are unverified. This module performs no I/O and never replaces JDBC rows.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from functools import cmp_to_key
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .pseudo_schema import WireSql

_NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*\Z")
_INDEX = re.compile(r"[a-z0-9][a-z0-9_.-]*\Z")
_METRIC = re.compile(r"(SUM|AVG|MIN|MAX)\(([A-Za-z_][A-Za-z_0-9]*)\)\Z", re.I)


def _integer(value: Any) -> bool:
    return type(value) is int and value >= 0


def _scalar(value: Any) -> bool:
    return value is None or type(value) in (str, int) or (
        type(value) is float and math.isfinite(value)
    )


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = value
    return out


def top_n_search(explain: Mapping[str, Any], index: str, wire: WireSql) -> dict[str, Any] | None:
    """Return {index, body, columns, expressions, sorts, limit, page_size} or None.

    ``wire.sort_columns`` must come from the existing SQL parser, preserving
    SQL priority; the explain sortList object does not preserve that priority.
    Caller sends body to exactly index/_search with partial results disabled.
    """
    try:
        return _top_n_search(explain, index, wire)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        return None


def _top_n_search(explain: Mapping[str, Any], index: str, wire: WireSql) -> dict[str, Any] | None:
    if not _INDEX.fullmatch(index) or wire.relations != (index,) or wire.from_subquery:
        return None
    limit = wire.requested_limit
    sorts = getattr(wire, "sort_columns", ())
    if not _integer(limit) or limit == 0 or not sorts or not wire.group_depth:
        return None
    if wire.distinct_rewritten or wire.capped_limit is not None:
        return None
    node = explain["root"]
    descriptions = []
    for name in ("ProjectOperator", "LimitOperator", "SortOperator", "ElasticsearchIndexScan"):
        if not isinstance(node, Mapping) or set(node) != {"name", "description", "children"}:
            return None
        if node["name"] != name or not isinstance(node["description"], Mapping):
            return None
        descriptions.append(node["description"])
        children = node["children"]
        if name == "ElasticsearchIndexScan":
            if children != []:
                return None
        else:
            if not isinstance(children, list) or len(children) != 1:
                return None
            node = children[0]
    project, bound, order, scan = descriptions
    if set(project) != {"fields"} or set(bound) != {"limit", "offset"}:
        return None
    if bound["limit"] != limit or type(bound["limit"]) is not int or type(bound["offset"]) is not int or bound["offset"] != 0:
        return None
    if set(order) != {"sortList"} or set(scan) != {"request"}:
        return None
    request = scan["request"]
    prefix = f"ElasticsearchQueryRequest(indexName={index}, sourceBuilder="
    if not isinstance(request, str) or not request.startswith(prefix):
        return None
    body, end = json.JSONDecoder(object_pairs_hook=_object_pairs).raw_decode(request[len(prefix):])
    if request[len(prefix) + end:] != ", searchDone=false)":
        return None
    if not isinstance(body, dict) or set(body) - {"from", "size", "timeout", "aggregations"}:
        return None
    if type(body.get("from")) is not int or body["from"] != 0 or type(body.get("size")) is not int or body["size"] != 0:
        return None
    if "timeout" in body and not re.fullmatch(r"[1-9][0-9]*(?:ms|s|m)", str(body["timeout"])):
        return None
    aggregations = body["aggregations"]
    if not isinstance(aggregations, dict) or set(aggregations) != {"composite_buckets"}:
        return None
    buckets = aggregations["composite_buckets"]
    if not isinstance(buckets, dict) or set(buckets) - {"composite", "aggregations"}:
        return None
    composite = buckets["composite"]
    if not isinstance(composite, dict) or set(composite) != {"size", "sources"}:
        return None
    page_size = composite["size"]
    # Bound work to the source plan's first page; never enlarge it.
    if not _integer(page_size) or not 0 < page_size <= 1000:
        return None
    sources = composite["sources"]
    if not isinstance(sources, list) or len(sources) != wire.group_depth:
        return None
    group_names: list[str] = []
    for source in sources:
        if not isinstance(source, dict) or len(source) != 1:
            return None
        name, spec = next(iter(source.items()))
        if not _NAME.fullmatch(name) or name in group_names or set(spec) != {"terms"}:
            return None
        terms = spec["terms"]
        if not isinstance(terms, dict) or set(terms) != {"field", "missing_bucket", "order"}:
            return None
        if terms["field"] not in (name, name + ".keyword") or terms["missing_bucket"] is not True or terms["order"] not in ("asc", "desc"):
            return None
        group_names.append(name)
    metrics = buckets.get("aggregations", {})
    if not isinstance(metrics, dict):
        return None
    expressions: list[str] = []
    columns: list[str] = []
    selectors: list[tuple[str, str]] = []
    used_metrics: set[str] = set()
    for projection in wire.projections:
        if not _NAME.fullmatch(projection.name) or projection.name in columns:
            return None
        if projection.kind == "group":
            i = projection.group_index
            if type(i) is not int or not 0 <= i < len(group_names) or projection.path != group_names[i]:
                return None
            expression = group_names[i]
            selector = ("key", expression)
        elif projection.kind == "agg" and projection.value_accuracy is None:
            if projection.count_star:
                expression = "COUNT(*)"
                if any(key.casefold() == expression.casefold() for key in metrics):
                    return None  # Unmeasured explicit count metric shape.
                selector = ("count", "doc_count")
            else:
                candidates = [key for key in metrics if key in projection.agg_keys]
                if len(candidates) != 1:
                    return None
                expression = candidates[0]
                match = _METRIC.fullmatch(expression)
                if match is None:
                    return None
                function, field = match.groups()
                if metrics[expression] != {function.lower(): {"field": field}}:
                    return None
                used_metrics.add(expression)
                selector = ("metric", expression)
        else:
            return None
        expressions.append(expression)
        columns.append(projection.name)
        selectors.append(selector)
    if set(metrics) != used_metrics or len(expressions) != len(set(expressions)):
        return None
    fields = project["fields"]
    if not isinstance(fields, str) or not fields.startswith("[") or not fields.endswith("]"):
        return None
    items = fields[1:-1].split(", ")
    if len(items) != len(columns):
        return None
    for item, expression, column in zip(items, expressions, columns):
        if item.casefold() not in {expression.casefold(), column.casefold(), f"{expression} AS {column}".casefold()}:
            return None
    sort_list = order["sortList"]
    if not isinstance(sort_list, dict) or len(sort_list) != len(sorts):
        return None
    resolved_sorts = []
    used_sorts: set[str] = set()
    for column, descending in sorts:
        if type(descending) is not bool or column not in columns:
            return None
        position = columns.index(column)
        expression = expressions[position]
        matches = [key for key in sort_list if key.casefold() == expression.casefold()]
        if len(matches) != 1:
            return None
        if matches[0] in used_sorts:
            return None
        used_sorts.add(matches[0])
        spec = sort_list[matches[0]]
        if not isinstance(spec, dict) or set(spec) != {"sortOrder", "nullOrder"}:
            return None
        if spec["sortOrder"] != ("DESC" if descending else "ASC") or spec["nullOrder"] not in ("NULL_FIRST", "NULL_LAST"):
            return None
        resolved_sorts.append((position, descending, spec["nullOrder"] == "NULL_FIRST"))
    if used_sorts != set(sort_list):
        return None
    # Require an explicit total order: every composite group key is a tie-breaker.
    if not set(group_names).issubset({expressions[position] for position, _, _ in resolved_sorts}):
        return None
    return {"index": index, "body": body, "columns": columns, "expressions": expressions,
            "selectors": selectors, "sorts": resolved_sorts, "limit": limit,
            "page_size": page_size, "group_names": group_names}


def verified_top_n(plan: Mapping[str, Any], raw: Mapping[str, Any], jdbc: Mapping[str, Any]) -> bool:
    """True only for complete, bounded native data equal to the JDBC ordered rows."""
    try:
        return _verified_top_n(plan, raw, jdbc)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        return False


def _verified_top_n(plan: Mapping[str, Any], raw: Mapping[str, Any], jdbc: Mapping[str, Any]) -> bool:
    shards = raw["_shards"]
    if raw.get("timed_out") is not False or raw.get("terminated_early", False) is not False or "error" in raw:
        return False
    if not isinstance(shards, Mapping) or not _integer(shards.get("total")) or shards["total"] == 0:
        return False
    if shards.get("failed") != 0 or shards.get("successful") != shards["total"] or shards.get("failures"):
        return False
    aggregation = raw["aggregations"]
    if not isinstance(aggregation, Mapping) or set(aggregation) != {"composite_buckets"}:
        return False
    composite = aggregation["composite_buckets"]
    if not isinstance(composite, Mapping) or set(composite) - {"buckets", "after_key"}:
        return False
    buckets = composite["buckets"]
    if not isinstance(buckets, list) or len(buckets) >= plan["page_size"]:
        return False  # A full first page cannot prove that later buckets do not exist.
    rows = []
    seen = set()
    for bucket in buckets:
        if not isinstance(bucket, Mapping):
            return False
        keys = bucket["key"]
        if not isinstance(keys, Mapping) or set(keys) != set(plan["group_names"]):
            return False
        identity = tuple(keys[name] for name in plan["group_names"])
        if not all(_scalar(value) and (not isinstance(value, str) or value.isascii()) for value in identity) or identity in seen:
            return False
        seen.add(identity)
        if not _integer(bucket.get("doc_count")):
            return False
        expected_keys = {"key", "doc_count"} | {name for kind, name in plan["selectors"] if kind == "metric"}
        if set(bucket) != expected_keys:
            return False
        row = []
        for kind, name in plan["selectors"]:
            if kind == "key":
                value = keys[name]
            elif kind == "count":
                value = bucket["doc_count"]
            else:
                metric = bucket[name]
                if not isinstance(metric, Mapping) or set(metric) != {"value"}:
                    return False
                value = metric["value"]
                if value is not None and type(value) not in (int, float):
                    return False
            if not _scalar(value):
                return False
            row.append(value)
        rows.append(row)

    def compare(left: list[Any], right: list[Any]) -> int:
        for position, descending, null_first in plan["sorts"]:
            a, b = left[position], right[position]
            if a == b:
                continue
            if a is None or b is None:
                return (-1 if null_first else 1) if a is None else (1 if null_first else -1)
            if isinstance(a, str) != isinstance(b, str):
                raise ValueError("mixed incomparable sort values")
            result = (a > b) - (a < b)
            return -result if descending else result
        return 0

    rows.sort(key=cmp_to_key(compare))
    schema = jdbc["schema"]
    if not isinstance(schema, list) or len(schema) != len(plan["columns"]):
        return False
    names = [item.get("alias") or item.get("name") for item in schema if isinstance(item, Mapping)]
    if names != plan["columns"] or jdbc.get("status", 200) != 200 or "cursor" in jdbc:
        return False
    actual = jdbc["datarows"]
    if not isinstance(actual, list) or not all(
        isinstance(row, list) and all(_scalar(value) for value in row) for row in actual
    ):
        return False
    return actual == rows[:plan["limit"]]
