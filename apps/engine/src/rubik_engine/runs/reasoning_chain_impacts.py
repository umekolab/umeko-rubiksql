"""Measure a bounded set of B choices through the injected product SQL path.

``execute(sql, *, source_query_id)`` must apply the current user's normal SQL
permissions, read-only guard and limits. It returns ``{ok, result, error,
frame_id}``, where result is the product's columns/rows/count/elapsed payload.
This module never opens a database or alters the answer or original SQL nodes.
It records measured values only; it writes no explanation sentence.
"""
from __future__ import annotations

from copy import deepcopy
import re
from time import perf_counter

import sqlglot
from sqlglot import exp


SAMPLE_ROWS = 5
IMPACT_VERSION = 2


def _unmeasured(alternative, reason):
    alternative["measurement"] = {"status": "unmeasured", "reason": reason}
    alternative.pop("measurement_display", None)


def _select_measurement_columns(alternative, data):
    columns = data["columns"]
    label = alternative.get("measurement_label")
    exact = [index for index, column in enumerate(columns) if label and column == label]
    try:
        query = sqlglot.parse_one(data.get("sql", ""))
    except (sqlglot.errors.SqlglotError, ValueError, TypeError):
        query = None
    projections = query.expressions if isinstance(query, exp.Select) and len(query.expressions) == len(columns) else None
    bodies = [projection.this if isinstance(projection, exp.Alias) else projection for projection in projections] if projections else []
    if len(exact) == 1:
        metric, basis = exact[0], "exact_measurement_label"
    elif bodies:
        non_counts, counts, arithmetic = [], [], []
        for index, body in enumerate(bodies):
            if body.find(exp.Subquery):
                continue
            aggregates = list(body.find_all(exp.AggFunc))
            if any(not isinstance(aggregate, exp.Count) for aggregate in aggregates):
                non_counts.append(index)
                if any(body.find(kind) for kind in (exp.Div, exp.Mul, exp.Add, exp.Sub, exp.Mod, exp.Pow)):
                    arithmetic.append(index)
            elif aggregates:
                counts.append(index)
        if len(non_counts) == 1:
            metric, basis = non_counts[0], "unique_non_count_aggregate"
        elif len(non_counts) > 1 and len(arithmetic) == 1:
            metric, basis = arithmetic[0], "unique_arithmetic_aggregate"
        elif not non_counts and len(counts) == 1:
            metric, basis = counts[0], "unique_count_aggregate"
        else:
            return None, [], "ambiguous_measurement_column"
    else:
        return None, [], "unparsed_or_mismatched_projection"
    grouped = []
    if bodies and query.args.get("group"):
        for key in query.args["group"].expressions:
            for index, (projection, body) in enumerate(zip(projections, bodies)):
                # A constant month is context, not a measured quantity or a
                # real varying grouping key. Keep it in the saved SQL only.
                if index == metric or not body.find(exp.Column):
                    continue
                ordinal = isinstance(key, exp.Literal) and not key.is_string and key.this == str(index + 1)
                alias = isinstance(key, exp.Column) and not key.table and projection.alias and key.name == projection.alias
                if ordinal or alias or key.sql() == body.sql():
                    grouped.append(index)
    return metric, sorted(set(grouped)), basis


def _chinese_field_name(value):
    return isinstance(value, str) and re.search(r"[\u3400-\u9fff]", value) and not re.search(r"[()*/+\-\r\n]", value)


def _expression_key(text):
    if not isinstance(text, str):
        return None
    try:
        statements = sqlglot.parse(text)
        if len(statements) != 1 or statements[0] is None:
            return None
        expression = statements[0]
        if isinstance(expression, exp.Alias):
            expression = expression.this
        return expression.sql(normalize=True)
    except (sqlglot.errors.SqlglotError, ValueError, TypeError):
        return None


def _source_projection_labels(source_sql):
    """Map only identical SQL expressions to their recorded Chinese aliases."""
    try:
        statements = sqlglot.parse(source_sql)
        query = statements[0] if len(statements) == 1 else None
        if not isinstance(query, exp.Select):
            return {}
        labels = {}
        for projection in query.expressions:
            if not isinstance(projection, exp.Alias) or not _chinese_field_name(projection.alias):
                continue
            key = _expression_key(projection.this.sql())
            if key is not None:
                labels.setdefault(key, set()).add(projection.alias)
        return {key: next(iter(names)) for key, names in labels.items() if len(names) == 1}
    except (sqlglot.errors.SqlglotError, ValueError, TypeError, AttributeError):
        return {}


def _alternative_projection_keys(sql):
    """Resolve returned aliases to bodies without borrowing source positions."""
    try:
        statements = sqlglot.parse(sql)
        query = statements[0] if len(statements) == 1 else None
        if not isinstance(query, exp.Select):
            return {}
        keys = {}
        for projection in query.expressions:
            body = projection.this if isinstance(projection, exp.Alias) else projection
            key = _expression_key(body.sql())
            name = projection.alias or key
            if name is not None and key is not None:
                keys.setdefault(name, []).append(key)
        return {name: bodies[0] for name, bodies in keys.items() if len(bodies) == 1}
    except (sqlglot.errors.SqlglotError, ValueError, TypeError, AttributeError):
        return {}


def _all_columns_display(data, fact_id, basis, source_sql):
    columns = data["columns"]
    source_labels = _source_projection_labels(source_sql)
    alternative_keys = _alternative_projection_keys(data.get("sql"))
    labels = []
    for index, column in enumerate(columns):
        key = alternative_keys.get(column)
        if key is None:
            key = alternative_keys.get(_expression_key(column), _expression_key(column))
        labels.append(column if _chinese_field_name(column) else source_labels.get(key, f"第{index + 1}个返回字段"))
    values = [[row.get(column) for column in columns] if isinstance(row, dict) else list(row)
              for row in data["rows"][:3]]
    refs = [{"fact_id": fact_id, "row_index": row_index, "column_index": index, "value": value}
            for row_index, row in enumerate(values) for index, value in enumerate(row)]
    return {"fact_id": fact_id, "values": values, "refs": refs,
            "column_indices": list(range(len(columns))), "field_labels": labels,
            "selection_basis": basis, "display_basis": "all_returned_fields",
            "sample_only": True, "source": "chain_separate_measurement"}


def _measurement_display(alternative, data, fact_id, source_sql=None):
    """Show business-labelled values, with positions in the separate fact."""
    columns = data["columns"]
    metric, groups, basis = _select_measurement_columns(alternative, data)
    if metric is None:
        return _all_columns_display(data, fact_id, basis, source_sql)
    indices = groups + [metric]
    rows = data["rows"][:3]
    values = [[row.get(columns[index]) if isinstance(row, dict) else row[index] for index in indices] for row in rows]
    refs = [{"fact_id": fact_id, "row_index": row_index, "column_index": column_index, "value": row[index]}
            for row_index, row in enumerate(values) for index, column_index in enumerate(indices)]
    labels = [columns[index] for index in indices]
    scalar = len(values) == 1 and not groups and data["row_count_exact"] and data["row_count"] == 1
    return {"fact_id": fact_id, "values": values, "refs": refs, "field_labels": labels,
            "column_indices": indices, "selection_basis": basis,
            "sample_only": not scalar, "source": "chain_separate_measurement"}


def refresh_impact_display(chain):
    """Refresh only presentation from saved measurement facts; execute nothing."""
    result = deepcopy(chain)
    records = result.get("impact_measurements", {}).get("facts", [])
    facts = {record["id"]: record.get("data", {}) for record in records if isinstance(record, dict) and record.get("id")}
    source_sql = {}
    for node in result.get("nodes", []):
        if not isinstance(node, dict) or not node.get("id"):
            continue
        node_data = node.get("data")
        sql = node_data.get("sql") if isinstance(node_data, dict) else None
        source_sql[node["id"]] = sql if isinstance(sql, str) else node.get("sql")
    for item in result.get("assumptions", []):
        if not isinstance(item, dict):
            continue
        item.pop("measurement_display", None)
        item["impact_basis"] = {"type": "unmeasured"}
        for alternative in item.get("alternatives", []):
            if not isinstance(alternative, dict):
                continue
            fact_id = alternative.get("measurement", {}).get("fact_id")
            data = facts.get(fact_id, {})
            alternative.pop("measurement_display", None)
            if data.get("status") != "measured":
                continue
            display = _measurement_display(alternative, data, fact_id, source_sql.get(data.get("source_query_id")))
            alternative["measurement_display"] = display
            if item["impact_basis"]["type"] != "measured":
                item["impact_basis"] = {"type": "measured", "fact_id": fact_id}
    return result


async def evaluate_chain_impacts(chain, execute, *, max_items, repair=None):
    """Measure every SQL-bearing alternative, through the authorized executor.

    An optional explicit N counts top-level choices, including choices without
    runnable SQL. None measures all choices. Queries run serially through execute.
    Saved rows are a bounded sample; returned counts retain their exactness.
    A successful query is an observation, never proof that the answer changes.
    """
    if max_items is not None and (isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 0):
        raise ValueError("max_items must be a nonnegative integer or None")
    result = deepcopy(chain)
    records = []
    attempts = 0
    measured = 0
    started = perf_counter()
    items = result.get("assumptions", [])
    if not isinstance(items, list):
        items = []
    # Each executable alternative is an observation. Flatten the work list,
    # while keeping the original item index for explicit configured limits.
    work = []
    pending = 0
    for item_index, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        item["impact_basis"] = {"type": "unmeasured"}
        item.pop("measurement_display", None)
        alternatives = item.get("alternatives", [])
        if not isinstance(alternatives, list):
            continue
        for alt_index, alternative in enumerate(alternatives):
            if not isinstance(alternative, dict):
                continue
            in_scope = max_items is None or item_index < max_items
            _unmeasured(alternative, "no_measurement_sql" if in_scope else "outside_item_limit")
            sql = alternative.get("measurement_sql")
            source_query_id = alternative.get("source_query_id")
            if isinstance(sql, str) and sql.strip():
                if not in_scope:
                    pending += 1
                elif isinstance(source_query_id, str) and source_query_id.strip():
                    work.append((item_index, item, alt_index, alternative, sql, source_query_id))
                else:
                    alternative["measurement"]["reason"] = "missing_source_query_id"
                    pending += 1
    for item_index, item, alt_index, alternative, sql, source_query_id in work:
        attempts += 1
        fact_id = f"impact-measurement:{item.get('id') or item_index}:{alt_index}"
        query_started = perf_counter()
        try:
            outcome = await execute(sql, source_query_id=source_query_id)
        except Exception as exc:
            # Cancellation is a BaseException and deliberately propagates.
            outcome = {"ok": False, "error": type(exc).__name__}
        executions = 1
        repair_error = None
        initial_payload = outcome.get("result") if isinstance(outcome, dict) else None
        execution_error = (outcome.get("error") or (initial_payload.get("error") if isinstance(initial_payload, dict) else None)
                           or "invalid_sql_result") if isinstance(outcome, dict) else "invalid_sql_result"
        failed = not (isinstance(outcome, dict) and outcome.get("ok") is True and isinstance(initial_payload, dict)
                      and not initial_payload.get("error"))
        if (repair is not None and failed
                and not any(word in str(execution_error).lower() for word in ("permission", "forbidden", "unauthorized", "measurement_unavailable"))):
            try:
                corrected = await repair(sql, source_query_id=source_query_id, error=execution_error, alternative=alternative)
                if isinstance(corrected, str) and corrected.strip() and corrected.strip() != sql.strip():
                    original_sql = sql
                    sql = corrected
                    attempts += 1
                    executions += 1
                    outcome = await execute(sql, source_query_id=source_query_id)
                    alternative["measurement_sql"] = sql
                    alternative["measurement_sql_before_repair"] = original_sql
            except Exception as exc:
                repair_error = type(exc).__name__
        elapsed_ms = max(0, round((perf_counter() - query_started) * 1000))
        payload = outcome.get("result") if isinstance(outcome, dict) else None
        ok = isinstance(outcome, dict) and outcome.get("ok") is True and isinstance(payload, dict) and not payload.get("error")
        rows = payload.get("rows") if ok else None
        columns = payload.get("columns") if ok else None
        ok = ok and isinstance(rows, list) and isinstance(columns, list)
        data = {"item_id": item.get("id"), "alternative_index": alt_index,
                "source_query_id": source_query_id, "sql": sql,
                "execution_count": executions, "elapsed_ms": elapsed_ms,
                "status": "measured" if ok else "unmeasured"}
        if ok:
            count = payload.get("row_count")
            exact = payload.get("row_count_exact", not any(payload.get(key) for key in (
                "truncated", "rows_truncated", "possibly_truncated", "row_limit_reached", "payload_limit_reached")))
            # A missing total is only the observed preview size, not a total.
            count_valid = isinstance(count, int) and not isinstance(count, bool) and count >= 0
            exact = bool(exact) and count_valid
            data.update(columns=deepcopy(columns), rows=deepcopy(rows[:SAMPLE_ROWS]),
                        row_count=count if count_valid else None, row_count_exact=exact,
                        observed_row_count=payload.get("observed_row_count", len(rows)),
                        preview_row_count=min(len(rows), SAMPLE_ROWS),
                        rows_truncated=bool(payload.get("rows_truncated")) or len(rows) > SAMPLE_ROWS,
                        truncated=bool(payload.get("truncated")) or len(rows) > SAMPLE_ROWS)
            for key in ("row_count_lower_bound", "count_status", "possibly_truncated", "row_limit_reached", "payload_limit_reached", "completeness"):
                if key in payload:
                    data[key] = deepcopy(payload[key])
            product_elapsed = payload.get("elapsed_ms")
            if isinstance(product_elapsed, (int, float)) and not isinstance(product_elapsed, bool) and 0 <= product_elapsed < float("inf"):
                data["elapsed_ms"] = product_elapsed
            if outcome.get("frame_id"):
                data["frame_id"] = outcome["frame_id"]
            measured += 1
        else:
            data["error"] = str(outcome.get("error") or (payload.get("error") if isinstance(payload, dict) else None) or "invalid_sql_result") if isinstance(outcome, dict) else "invalid_sql_result"
            if repair_error:
                data["repair_error"] = repair_error
        record = {"id": fact_id, "kind": "impact_measurement", "data": data}
        records.append(record)
        alternative["measurement"] = {"status": data["status"], "fact_id": fact_id,
                                      "elapsed_ms": data["elapsed_ms"], "execution_count": executions}
        if not ok:
            alternative["measurement"]["reason"] = data["error"]
    # These facts are separate from original execution nodes and query records.
    context = result.get("model_led_context", [])
    if isinstance(context, dict):
        context = [record for group in context.values() if isinstance(group, list) for record in group]
    if not isinstance(context, list):
        context = []
    context = [record for record in context if not (isinstance(record, dict) and record.get("kind") == "impact_measurement")]
    result["model_led_context"] = context + records
    result["impact_measurements"] = {"version": IMPACT_VERSION, "max_items": max_items,
                                     "execution_count": attempts, "measured_count": measured,
                                     "unmeasured_count": pending + len(work) - measured,
                                     "elapsed_ms": max(0, round((perf_counter() - started) * 1000)),
                                     "facts": records}
    return refresh_impact_display(result)
