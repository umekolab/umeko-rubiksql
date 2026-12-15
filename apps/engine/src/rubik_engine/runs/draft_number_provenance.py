"""Apply the saved-answer number detector to a draft and actual in-memory evidence.

No database, snapshot loading, SQL execution, or answer edits occur here. Callers
provide only frames and tool results that the current execution actually holds.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping

from .number_matching import (CATEGORIES, MATCHER_VERSION, _matching_context, _numeric, _quantity,
                              direct_candidates, match_numbers)
from .number_provenance import SQL_TOOLS, _decode, _rows_cells, compact_provenance, tool_result_cells


def _args(value):
    if isinstance(value, Mapping):
        return dict(value)
    try:
        decoded = json.loads(value or "{}")
        return decoded if isinstance(decoded, dict) else {}
    except (ValueError, TypeError):
        return {}


def _message_events(messages, tool_calls):
    """Pair actual tool messages with recorded calls, never assistant prose."""
    records = {str(c.get("call_id") or c.get("id") or ""): c for c in tool_calls}
    calls = {}
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                call_id = str(call.get("id") or "")
                calls[call_id] = {"call_id": call_id, "name": function.get("name", ""),
                                  "args": _args(function.get("arguments"))}
        elif message.get("role") == "tool":
            call_id = str(message.get("tool_call_id") or "")
            record = records.get(call_id, {})
            call = {**calls.get(call_id, {}), **record, "call_id": call_id}
            if not call.get("name"):
                continue
            yield {"type": "tool.call", "payload": call}
            yield {"type": "tool.result", "payload": {**record, "call_id": call_id,
                    "detail": message.get("content", "")}}
            records.pop(call_id, None)
    # Auxiliary calculation rounds can record their actual result before their
    # transcript is appended. Ordinary unexecuted calls carry no result evidence.
    for call_id, record in records.items():
        if record.get("calculation") is not None or record.get("python_run") is not None:
            yield {"type": "tool.call", "payload": {**record, "call_id": call_id}}
            yield {"type": "tool.result", "payload": {**record, "call_id": call_id}}


def draft_cells(frames, *, messages=(), tool_calls=(), events=(), run_id="current"):
    """Collect the existing detector's SQL/Python/calculation evidence in memory."""
    cells, calls = [], {}
    step = 0
    # An explicit event stream is authoritative when supplied; do not duplicate
    # it with the same results reconstructed from messages.
    source = events if events else _message_events(messages, tool_calls)
    for order, event in enumerate(source, 1):
        payload = event.get("payload")
        if payload is None:
            payload = _args(event.get("payload_json"))
        kind = event.get("type")
        if kind == "step.start":
            step = payload.get("step", step)
        elif kind == "tool.call":
            calls[payload.get("call_id")] = {**payload, "step": payload.get("step", step)}
        elif kind == "tool.result":
            call = calls.get(payload.get("call_id"), {})
            name, args = call.get("name", ""), _args(call.get("args"))
            if name not in SQL_TOOLS | {"run_python", "read_tool_result", "calculate"}:
                continue
            if not payload.get("ok", True) and name != "calculate":
                continue
            detail, header = _decode(payload.get("detail", ""))
            if name != "calculate" and isinstance(detail, dict) and detail.get("error"):
                continue
            base = {"run_id": run_id, "step": call.get("step", step), "tool": name,
                    "sql": args.get("sql", ""), "code": args.get("code", ""),
                    "call_id": payload.get("call_id"), "read_order": order, "visibility": "model"}
            if payload.get("frame_id"):
                base["frame_id"] = payload["frame_id"]
            if result_id := header.get("result_id") or args.get("result_id"):
                base["result_id"] = result_id
            cells.extend(tool_result_cells(detail, base, name=name, args=args,
                calculation=payload.get("calculation"), python_run=payload.get("python_run")))
    for frame_id, frame in (frames or {}).items():
        get = frame.get if isinstance(frame, Mapping) else lambda key, default=None: getattr(frame, key, default)
        base = {"run_id": run_id, "step": 0, "tool": "run_python" if get("kind") == "python" else "run_sql",
                "sql": get("sql", ""), "code": "", "frame_id": get("frame_id", frame_id),
                "read_order": 0, "visibility": "complete"}
        if get("result_id"):
            base["result_id"] = get("result_id")
        cells.extend(_rows_cells({"columns": get("columns", []), "rows": get("rows", []),
            "row_count": get("row_count"), "row_count_exact": get("row_count_exact", True)}, base))
    return cells


def draft_number_provenance(text, question, frames=None, *, messages=(), tool_calls=(), events=(), run_id="current", citations=()):
    """Return the same classifications plus unsupported spans for one draft.

    ``unsupported_numbers`` includes only the existing ``not_found`` category.
    ``numbers_without_direct_result`` also includes derived and formula-only
    ambiguous matches: a possible formula does not prove an actual calculator
    call. Ambiguity between real result cells is not absence of a result.
    Context offsets, like number offsets, address the original text.
    """
    cells = draft_cells(frames, messages=messages, tool_calls=tool_calls, events=events, run_id=run_id)
    numbers = match_numbers(text, question, cells, citations=citations)
    without_direct = []
    for number in numbers:
        candidates = number.get("candidates") or []
        formula_ambiguity = (number["category"] == "ambiguous" and bool(candidates)
                             and all("formula" in candidate for candidate in candidates))
        if number["category"] in {"derived", "not_found"} or formula_ambiguity:
            left, right = max(0, number["start"] - 120), min(len(text), number["end"] + 120)
            without_direct.append({**number, "surrounding_text": text[left:right],
                                   "context_start": left, "context_end": right})
    # These are descriptions of the existing match, not a new detector or a
    # changed acceptance rule. Exact equality distinguishes copied values from
    # accepted rounded/unit/percentage displays without reclassifying either.
    details = []
    for number in numbers:
        target, quantum = _quantity(number["shown"])
        shown = number["shown"]
        raw = shown.replace("−", "-").replace("％", "%").replace(",", "").replace("，", "")
        raw = "".join(raw.split())
        percent = raw.endswith("%")
        magnitude = raw.rstrip("%")
        unit = magnitude[-1:] if magnitude[-1:] in {"万", "亿"} else ""
        magnitude = magnitude.rstrip("万亿")
        display_value = _numeric(magnitude)
        context = _matching_context(text, number["start"], number["sentence"])
        semantic = _matching_context(text, number["start"], number["sentence"], target_only=True)
        # Describe exact raw display-number support separately from the matcher's
        # normalized quantity. A cell 25.08 already supplies the display number
        # in 25.08%; 0.2508 requires a conversion. This reuses the existing source
        # eligibility/label rules and never changes its classification.
        raw_matches = direct_candidates({**number, "shown": magnitude},
            [cell for cell in cells if _numeric(cell.get("cell_value")) == display_value], context, semantic)
        details.append({"start": number["start"], "end": number["end"], "shown": shown,
            "target_quantity": str(target), "display_quantum": str(quantum),
            "display_quantity": str(display_value), "raw_display_matches": raw_matches,
            "display_format": {"unit": unit, "percent": percent,
                               "decimal_places": len(magnitude.partition(".")[2])},
            "source_matches": [{"source": source, "normalized_cell_value": str(value) if value is not None else None,
                                "equals_target_quantity": value == target,
                                "value_transform": source.get("value_transform", "identity")}
                               for source in number.get("sources", [])
                               for value in [_numeric(source.get("cell_value"))]]})
    counts = Counter(number["category"] for number in numbers)
    return compact_provenance({"text": text, "offset_encoding": "unicode_codepoints", "numbers": numbers,
        "unsupported_numbers": [number for number in without_direct if number["category"] == "not_found"],
        "numbers_without_direct_result": without_direct, "match_details": details,
        "counts": {category: counts[category] for category in CATEGORIES},
        "matcher_version": MATCHER_VERSION})
