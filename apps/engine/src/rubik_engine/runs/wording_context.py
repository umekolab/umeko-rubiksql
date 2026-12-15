"""Select referenced result columns for the wording request, without replaying tools."""
from __future__ import annotations

import json
import re
from typing import Any


def frame_messages(frame: Any) -> list[dict[str, Any]]:
    """The selected UI result supplies wording data, without replaying the turn."""
    if frame is None:
        return []
    body = {"columns": frame.columns, "rows": frame.rows}
    for key in ("row_count", "truncated", "rows_truncated", "row_count_exact", "count_status"):
        if hasattr(frame, key):
            body[key] = getattr(frame, key)
    return [{"role": "assistant", "tool_calls": [{"id": "wording-result", "function": {
        "name": "result_columns", "arguments": {"sql": frame.sql}}}]},
        {"role": "tool", "tool_call_id": "wording-result", "content": json.dumps(body, ensure_ascii=False, default=str)}]


def rewrite_context(messages: list[dict[str, Any]] | None, text: str, found: list[str]) -> tuple[list[dict[str, Any]], set[str]]:
    """Use explicit column references, or the latest result for a named relation.

    Values remain source data. SQL, unrelated result fields and unrelated tool
    outputs are never appended to the rewrite. Large selected columns use the
    existing auxiliary pager and its wording-specific continuation limit.
    """
    tokens = {value.casefold() for value in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)}
    names = {value.casefold() for name in found for value in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", name)}
    calls: dict[str, Any] = {}
    results = []
    for message in messages or ():
        calls.update({call["id"]: call.get("function", {}) for call in message.get("tool_calls", ()) if call.get("id")})
        if message.get("role") != "tool":
            continue
        try:
            body = json.loads(message.get("content") or "{}")
        except (TypeError, ValueError):
            continue
        if not isinstance(body, dict) or not isinstance(body.get("columns"), list) or not isinstance(body.get("rows"), list):
            continue
        function = calls.get(message.get("tool_call_id"), {})
        try:
            args = function.get("arguments") or {}
            args = json.loads(args) if isinstance(args, str) else args
        except (TypeError, ValueError):
            args = {}
        sql = str(args.get("sql") or body.get("sql") or "") if isinstance(args, dict) else ""
        sql_names = {value.casefold() for value in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", sql)}
        relation_matches = any(name in sql_names or name.split(".")[-1] in sql_names for name in names)
        selected = [(i, name) for i, name in enumerate(body["columns"]) if isinstance(name, str) and name.casefold() in tokens]
        results.append((body, selected, relation_matches, sql))
    latest_relation = next((index for index in range(len(results) - 1, -1, -1) if results[index][2]), None)
    selected_columns: dict[str, dict[str, Any]] = {}
    relations: set[str] = set()
    for index, (body, selected, _, sql) in enumerate(results):
        if not selected and index == latest_relation:
            selected = [(i, name) for i, name in enumerate(body["columns"]) if isinstance(name, str)]
        if selected and sql:
            import sqlglot
            from sqlglot import exp

            try:
                statement = sqlglot.parse_one(sql)
            except sqlglot.errors.ParseError:
                statement = None
            if statement is not None:
                relations.update(".".join(part for part in (table.db, table.name) if part)
                                 for table in statement.find_all(exp.Table))
        for position, name in selected:
            values = [row.get(name) if isinstance(row, dict) else row[position] if position < len(row) else None
                      for row in body["rows"] if isinstance(row, (list, dict))]
            column = {"column": name, "values": values}
            for key in ("row_count", "truncated", "rows_truncated", "row_count_exact", "count_status"):
                if key in body:
                    column[key] = body[key]
            selected_columns[name] = column
    return list(selected_columns.values()), relations


def result_columns(messages: list[dict[str, Any]] | None, text: str, found: list[str]) -> list[dict[str, Any]]:
    return rewrite_context(messages, text, found)[0]
