"""流式分片重组：模型按 OpenAI 形状分片吐出工具调用，这里把片段并回槽位，并把每片参数解析成 dict。"""

from __future__ import annotations

import json
from typing import Any

from ..llm.validation_feedback import format_issues, format_validation_error
from ..utils.jsonish import strip_fence


def merge_tool_calls(slots: dict[int, dict[str, Any]], remap: dict[int, int], raw_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把一个分片里的工具调用片段并入槽位；返回每个片段对应的 `tool.delta` payload（参数为增量）。"""
    deltas: list[dict[str, Any]] = []
    for position, raw in enumerate(raw_calls):
        call = dict(raw)
        source_index = int(call.get("index", position))
        slot_index = remap.get(source_index, source_index)
        call_id = str(call.get("id") or "")
        if call_id and slot_index in slots and slots[slot_index]["id"] and slots[slot_index]["id"] != call_id:
            slot_index = max(slots, default=-1) + 1
            remap[source_index] = slot_index
        slot = slots.setdefault(slot_index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
        if call_id:
            slot["id"] = call_id
        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        slot["function"]["name"] += str(fn.get("name") or "")
        piece = str(fn.get("arguments") or "")
        slot["function"]["arguments"] += piece
        deltas.append({"index": slot_index, "call_id": slot["id"], "name": slot["function"]["name"], "arguments": piece})
    return deltas


def parse_args(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        cleaned = strip_fence(text)
        try:
            value = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            return {"__parse_error__": format_validation_error(exc, submitted=text)}
    return value if isinstance(value, dict) else {"__parse_error__": format_issues([
        {"loc": (), "type": "dict_type", "input": value},
    ])}
