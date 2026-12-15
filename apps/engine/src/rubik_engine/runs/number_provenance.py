"""Find numeric source candidates in saved runs, without changing model answers.

This is an on-demand reader. Equality and arithmetic are possible explanations,
not evidence of the model's intent. Offsets address the final Markdown source;
UTF-16 offsets are included for browser consumers.
"""
from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

from ..errors import Conflict, NotFound
from .calculation_evidence import calculation_rows

from .number_matching import (
    CATEGORIES, MATCHER_VERSION, NUMBER, _numeric, _quantity, _matching_context,
    _identifier_allowed, _direct_value_matches, _prefer,
    match_numbers, apply_direct, citation_labels,
)

PAGE_PREFIX = "Tool result page: "
SQL_TOOLS = {"run_sql", "run_sql_base", "submit_final_sql", "save_sql_as_table"}


def _decode(text):
    if not isinstance(text, str):
        return text, {}
    header = {}
    if text.startswith(PAGE_PREFIX):
        first, _, text = text.partition("\n")
        try:
            header = json.loads(first[len(PAGE_PREFIX):])
        except ValueError:
            pass
    try:
        return json.JSONDecoder().raw_decode(text.lstrip())[0], header
    except (ValueError, TypeError):
        return None, header


def _rows_cells(payload, base, *, offset=0):
    if not isinstance(payload, dict):
        return []
    metadata = payload.get("metadata") or {}
    columns = payload.get("columns") or metadata.get("columns") or []
    rows = payload.get("rows")
    if rows is None:
        rows = payload.get("items") if payload.get("item_key", "rows") == "rows" else None
    if rows is None:
        return []
    result = []
    for index, row in enumerate(rows):
        row = row if isinstance(row, dict) else dict(zip(columns, row)) if isinstance(row, list) else {}
        context = " ".join(str(v) for v in row.values() if isinstance(v, str) and _numeric(v) is None)
        for column, value in row.items():
            if _numeric(value) is not None:
                result.append({**base, "source_type": "cell", "column": str(column), "row_index": offset + index,
                               "cell_value": value, "row_context": context, "row_values": row,
                               "result_row_count": payload.get("row_count", metadata.get("row_count"))})
    count = payload.get("row_count", metadata.get("row_count"))
    if isinstance(count, int) and not isinstance(count, bool) and payload.get("row_count_exact", metadata.get("row_count_exact", True)):
        result.append({**base, "source_type": "row_count", "column": "row_count", "row_index": -1,
                       "cell_value": count, "row_context": "result row count"})
    return result


def tool_result_cells(detail, base, *, name=None, args=None, calculation=None, python_run=None):
    """Convert one actual tool result using the saved provenance evidence rules.

    This conversion is deliberately independent of persistence. Snapshot access
    and authorization remain the saved reader's responsibility.
    """
    args = args or {}
    name = name or base.get("tool")
    if name == "calculate":
        return [{**base, "source_type": "cell", "column": "value", "row_index": index,
                 "cell_value": result["value"], "calculation": result,
                 "row_context": "", "row_values": {"value": result["value"]}}
                for index, result in enumerate(calculation_rows(calculation or detail))]
    cells = _rows_cells(detail, base, offset=(detail or {}).get("offset", 0) if isinstance(detail, dict) else 0)
    if name != "run_python":
        return cells
    report = python_run or detail or {}
    if not isinstance(report, dict):
        return cells
    code = report.get("code") or args.get("code", "")
    for out in report.get("outputs", []):
        pybase = {**base, "tool": "run_python", "code": code,
                  "frame_id": out.get("frame_id"), "result_id": out.get("result_id")}
        cells.extend(_rows_cells({"rows": out.get("preview", []), "columns": out.get("columns", [])}, pybase))
    for line_index, line in enumerate(str(report.get("stdout") or "").splitlines()):
        for match in NUMBER.finditer(line):
            cells.append({**base, "tool": "run_python", "code": code, "column": "stdout", "row_index": line_index,
                          "cell_value": str(_quantity(match.group())[0]), "row_context": line})
    return cells


def _safe_snapshot(directory, result_id):
    if not isinstance(result_id, str) or not re.fullmatch(r"[0-9a-f]{32}", result_id):
        return None
    try:
        return json.loads((directory / f"{result_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _stream_direct(directory, snapshots, numbers, text):
    """Scan one latest complete cursor per SQL, retaining only matching cells.

    No formula search, per-cell object materialization, or whole-answer retry.
    Snapshot row stores are already the product's saved complete result; SQL is
    never executed by this reader.
    """
    pending = [item for item in numbers if item["category"] == "not_found"]
    if not pending:
        return
    contexts = [_matching_context(text, n["start"], n["sentence"]) for n in pending]
    semantics = [_matching_context(text, n["start"], n["sentence"], target_only=True) for n in pending]
    quantities = [_quantity(n["shown"]) for n in pending]
    candidates = [[] for _ in pending]
    latest = {}
    for result_id, (snapshot, base) in snapshots.items():
        key = (base.get("run_id"), base.get("sql") or result_id)
        if key not in latest or base.get("read_order", 0) >= latest[key][1].get("read_order", 0):
            latest[key] = (snapshot, base)
    from .number_matching import ID_COLUMN

    for snapshot, base in latest.values():
        store = snapshot.get("row_store") or {}
        if not re.fullmatch(r"[0-9a-f]{32}\.rows\.sqlite", store.get("file", "")):
            payload = snapshot.get("payload", {})
            rows = payload.get("rows", payload.get("items", []))
            columns = payload.get("columns", payload.get("metadata", {}).get("columns", []))
            iterator = ((i, dict(zip(columns, row)) if isinstance(row, list) else row) for i, row in enumerate(rows))
            connection = None
        else:
            path = directory / store["file"]
            if not path.is_file():
                continue
            connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
            iterator = connection.execute("SELECT id,body FROM result_rows ORDER BY id")
        try:
            for row_index, raw in iterator:
                row = json.loads(raw) if isinstance(raw, str) else raw
                if not isinstance(row, dict):
                    continue
                for column, value in row.items():
                    if value is None or isinstance(value, bool):
                        continue
                    if ID_COLUMN.search(column) and not any(_identifier_allowed({"column": column}, c) for c in semantics):
                        continue
                    # A numeric string is normalized only for a candidate; no
                    # object is allocated for an unrelated complete-result cell.
                    numeric = _numeric(value)
                    if numeric is None:
                        continue
                    for index, (target, quantum) in enumerate(quantities):
                        transform = _direct_value_matches(numeric, target, quantum, pending[index]["shown"], contexts[index])
                        if transform is None:
                            continue
                        cell = {**base, "visibility": "complete", "source_type": "cell", "column": column,
                                "row_index": row_index, "cell_value": value, "row_values": row,
                                "row_context": " ".join(str(v) for v in row.values() if isinstance(v, str) and _numeric(v) is None)}
                        if transform != "identity":
                            cell["value_transform"] = transform
                        if _identifier_allowed(cell, semantics[index]):
                            candidates[index].append(cell)
        finally:
            if connection is not None:
                connection.close()
    for item, context, semantic, (target, _), choices in zip(pending, contexts, semantics, quantities, candidates):
        apply_direct(item, _prefer(choices, context, small=target == target.to_integral_value() and abs(target) <= 31, identifier_context=semantic))


def _original_source(db, native_id, result_id, base):
    """Attach the recorded producing step to a subsequently read result."""
    result = {**base, "run_id": native_id, "result_id": result_id}
    for frame in db.query("SELECT * FROM frames WHERE run_id=?", (native_id,)):
        metadata = json.loads(frame["result_meta_json"] or "{}")
        if metadata.get("result_id") != result_id:
            continue
        result.update(frame_id=frame["frame_id"], sql=frame["sql"])
        calls, step = {}, 0
        for event in db.query("SELECT type,payload_json FROM run_events WHERE run_id=? ORDER BY seq", (native_id,)):
            payload = json.loads(event["payload_json"])
            if event["type"] == "step.start":
                step = payload.get("step", step)
            elif event["type"] == "tool.call":
                calls[payload.get("call_id")] = {**payload, "step": step}
            elif event["type"] == "tool.result" and (
                payload.get("frame_id") == frame["frame_id"]
                or any(o.get("frame_id") == frame["frame_id"] for o in (payload.get("python_run") or {}).get("outputs", []))
            ):
                call = calls.get(payload.get("call_id"), {})
                result.update(step=call.get("step", result.get("step", 0)), call_id=payload.get("call_id"),
                              tool=call.get("name", result.get("tool", "run_sql")), code=call.get("args", {}).get("code", ""))
                break
        break
    return result


def collect_cells(db, data_dir: Path, run_id: str):
    """Read only this run's records and the prior results it actually consumed."""
    row = db.one("SELECT * FROM runs WHERE id=?", (run_id,))
    if row is None:
        raise NotFound("run 不存在")
    if row["status"] != "done":
        raise Conflict("数字来源在回答完成后可查询", code="run_not_finished")
    row = dict(row)
    scope = json.loads(row.get("scope_json") or "{}")
    allowed = {run_id, scope.get("tool_result_run_id", run_id)}
    # Resumed clarification continues the same native execution. It can only
    # consume parent records already connected by the saved parent_run_id.
    parents, parent = [], row.get("parent_run_id")
    while parent and parent not in {run_id, *parents}:
        prior = db.one("SELECT * FROM runs WHERE id=?", (parent,))
        if prior is None:
            break
        prior = dict(prior)
        parents.insert(0, parent)
        allowed.add(parent)
        parent = prior.get("parent_run_id")
    previous = {}
    for previous_id in scope.get("previous_run_ids", []):
        prior = db.one("SELECT * FROM runs WHERE id=?", (previous_id,))
        if prior is None:
            continue
        prior = dict(prior)
        ps = json.loads(prior.get("scope_json") or "{}")
        if scope.get("conversation_key") and scope.get("owner") and prior["project_id"] == row["project_id"] and ps.get("conversation_key") == scope["conversation_key"] and ps.get("owner") == scope["owner"]:
            previous[ps.get("tool_result_run_id") or previous_id] = previous_id
    directory = Path(data_dir) / "tool-results"
    calls, cells, snapshots, frame_calls, frame_results = {}, [], {}, {}, {}
    step, order = 0, 0
    final = None
    limitations = []
    for native_id in [*parents, run_id]:
        for event in db.query("SELECT seq,type,payload_json FROM run_events WHERE run_id=? ORDER BY seq", (native_id,)):
            order += 1
            payload = json.loads(event["payload_json"])
            kind = event["type"]
            if kind == "step.start":
                step = payload.get("step", step)
            elif kind == "tool.call":
                calls[payload.get("call_id")] = {**payload, "step": step, "run_id": native_id}
            elif kind == "done" and native_id == run_id:
                final = payload
            elif kind == "tool.result" and (payload.get("ok", True) or calls.get(payload.get("call_id"), {}).get("name") == "calculate"):
                call = calls.get(payload.get("call_id"), {})
                name, args = call.get("name", ""), call.get("args") or {}
                if name not in SQL_TOOLS | {"run_python", "read_tool_result", "calculate"}:
                    continue
                detail, header = _decode(payload.get("detail", ""))
                if name != "calculate" and isinstance(detail, dict) and detail.get("error"):
                    continue
                base = {"run_id": native_id, "step": call.get("step", step), "tool": name,
                        "sql": args.get("sql", ""), "code": args.get("code", ""),
                        "call_id": payload.get("call_id"), "read_order": order, "visibility": "model"}
                if name == "calculate":
                    cells.extend(tool_result_cells(detail, base, name=name, args=args, calculation=payload.get("calculation")))
                    continue
                if payload.get("frame_id"):
                    base["frame_id"] = payload["frame_id"]
                    frame_calls[native_id, payload["frame_id"]] = (call, order)
                result_id = header.get("result_id") or args.get("result_id")
                if result_id:
                    snapshot = _safe_snapshot(directory, result_id)
                    origin = (snapshot or {}).get("scope", {}).get("run_id")
                    if snapshot and origin in allowed | set(previous):
                        source_base = snapshots.get(result_id, ({}, {}))[1]
                        if not source_base:
                            source_base = {**base, "run_id": previous.get(origin, origin), "tool": snapshot.get("tool", name)}
                            # A historical read retains its original SQL/step.
                            if origin in previous:
                                source_base = _original_source(db, previous[origin], result_id, source_base)
                        base = {**source_base, "result_id": result_id, "read_order": order, "visibility": "model"}
                        snapshots[result_id] = (snapshot, base)
                    elif name == "read_tool_result":
                        limitations.append("A referenced result has no available authorized snapshot.")
                        continue
                if payload.get("frame_id") and result_id:
                    frame_results[native_id, payload["frame_id"]] = result_id
                cells.extend(tool_result_cells(detail, base, name=name, args=args, python_run=payload.get("python_run")))
                if name == "run_python":
                    report = payload.get("python_run") or detail or {}
                    if isinstance(report, dict):
                        code = report.get("code") or args.get("code", "")
                        for input_id in args.get("input_ids", []):
                            snapshot_id = input_id
                            if not re.fullmatch(r"[0-9a-f]{32}", str(snapshot_id)):
                                for candidate_run in [*parents, run_id, *previous.values()]:
                                    frame = db.one("SELECT result_meta_json FROM frames WHERE run_id=? AND frame_id=?", (candidate_run, input_id))
                                    if frame:
                                        snapshot_id = json.loads(frame["result_meta_json"] or "{}").get("result_id")
                                        break
                            input_snapshot = _safe_snapshot(directory, snapshot_id)
                            input_origin = (input_snapshot or {}).get("scope", {}).get("run_id")
                            if input_snapshot and input_origin in allowed | set(previous) and snapshot_id not in snapshots:
                                input_base = _original_source(db, previous.get(input_origin, input_origin), snapshot_id,
                                    {**base, "tool": input_snapshot.get("tool", "run_sql"), "code": "", "visibility": "complete"})
                                snapshots[snapshot_id] = (input_snapshot, input_base)
                        for out in report.get("outputs", []):
                            pybase = {**base, "tool": "run_python", "code": code, "frame_id": out.get("frame_id"), "result_id": out.get("result_id")}
                            if out.get("frame_id"):
                                frame_calls[native_id, out["frame_id"]] = (call, order)
                            snap = _safe_snapshot(directory, out.get("result_id"))
                            if snap and snap.get("scope", {}).get("run_id") in allowed:
                                snapshots[out["result_id"]] = (snap, pybase)
    # Older records can have a UI frame but lack the model envelope. Such values
    # belong exclusively to complete-result fallback, never to model-visible tier.
    for native_id in [*parents, run_id]:
        for frame in db.query("SELECT * FROM frames WHERE run_id=?", (native_id,)):
            frame = dict(frame)
            meta = json.loads(frame.get("result_meta_json") or "{}")
            rid = meta.get("result_id") or frame_results.get((native_id, frame["frame_id"]))
            if rid in snapshots:
                continue
            call, read_order = frame_calls.get((native_id, frame["frame_id"]), ({}, 0))
            if not call:
                unique = [c for c in calls.values() if c.get("run_id") == native_id and c.get("args", {}).get("sql") == frame["sql"]]
                if len(unique) == 1:
                    call = unique[0]
            base = {"run_id": native_id, "step": call.get("step", 0), "tool": "run_python" if meta.get("kind") == "python" else call.get("name", "run_sql"),
                    "sql": frame["sql"], "code": call.get("args", {}).get("code", ""), "column": "", "frame_id": frame["frame_id"],
                    "call_id": call.get("call_id"), "read_order": read_order, "visibility": "complete"}
            if base["call_id"] is None:
                base.pop("call_id")
            if rid:
                base["result_id"] = rid
            cells.extend(_rows_cells({"columns": json.loads(frame["columns_json"]), "rows": json.loads(frame["rows_json"]),
                                      "row_count": frame["row_count"], "row_count_exact": meta.get("row_count_exact", True)}, base))
            snap = _safe_snapshot(directory, rid)
            if snap and snap.get("scope", {}).get("run_id") in allowed:
                snapshots[rid] = (snap, {**base, "result_id": rid})
    return row, final or {}, cells, snapshots, limitations


def number_provenance(db, data_dir: Path, run_id: str) -> dict:
    row, final, cells, snapshots, limitations = collect_cells(db, data_dir, run_id)
    text = str(final.get("answer_markdown") or "")
    question = row["question"] + " " + " ".join(str(item.get("content", "")) for item in json.loads(row.get("history_json") or "[]") if item.get("role") == "user")
    numbers = match_numbers(text, question, cells, citations=citation_labels(final.get("citations")))
    _stream_direct(Path(data_dir) / "tool-results", snapshots, numbers, text)
    counts = Counter(item["category"] for item in numbers)
    return compact_provenance({"run_id": run_id, "text": text, "offset_encoding": "unicode_codepoints", "numbers": numbers,
            "counts": {category: counts[category] for category in CATEGORIES},
            "limitations": list(dict.fromkeys(limitations)), "matcher_version": MATCHER_VERSION})


def compact_provenance(value):
    """Matching may use row context internally; expose only matched cells.

    Keep coordinates, values and formulas, with no unrelated row values or
    free-text row context copied into an API response, cache or chain snapshot.
    """
    if isinstance(value, dict):
        return {key: compact_provenance(item) for key, item in value.items()
                if key not in {"row_values", "row_context"}}
    if isinstance(value, list):
        return [compact_provenance(item) for item in value]
    return value
