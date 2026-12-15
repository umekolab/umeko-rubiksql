"""Scoped, read-only tool conversation over existing diagnostic storage.

The web server authenticates the user and supplies scope. Model arguments can
select pages within that scope, never run/job/source identities outside it.
Conversation scope rows retain their existing tables; history saves incrementally.
"""
from __future__ import annotations

import asyncio
import copy
import json
import math
import re
from datetime import datetime, timezone
from decimal import Decimal, localcontext
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from .admin_diagnosis import get_facts
from .arithmetic import CALCULATOR_CHARS, calculate_decimal
from .concurrency.pools import save_in_pool
from .errors import NotFound, ValidationError, Conflict
from .ids import new_id
from .llm.validation_feedback import format_issues, format_validation_error
from .sources.redact import redact
from .storage.db import dumps, loads, now_iso
from .storage import p395_agent as conversation_store
from .runs.policy import parse_policies
from .runs.stream import merge_tool_calls, parse_args
from .hb.result_paging import MAX_RESPONSE_BYTES

MAX_CALLS = 45
FINAL_RETRIES = 2
NO_ANSWER = "这次诊断没有生成回答"
FINAL_INSTRUCTION = ("请结束调查，根据已经读到的记录，用普通中文直接回答当前诊断问题，保留事实、推断和建议的区别。"
                     "没读到或无法确定的内容放在‘还需要核对’。不要再调用工具，也不要输出工具调用标记。")
PAGE_CHARS = 6000
PAGE_ITEMS = 20
READ_PREVIEW_ROWS = 20
READ_PREVIEW_CHARS = 2000
CATALOG_SCOPE_NOTICE = ("当前选定数据源和固定表权限内的完整目录元数据；目录表数、行数和列数不代表任何SQL筛选或关联后的结果行数、分组数或覆盖实体数。")
SYSTEM_PATH = Path(__file__).parent / "runs/prompts/diagnosis-agent.zh.md"
_TASKS: dict[tuple[int, str], asyncio.Task] = {}
_ACTIVE: dict[tuple[int, str], conversation_store.Writer] = {}
_REQUEST_LOCKS: dict[tuple[int, object, str], asyncio.Lock] = {}
_PRIVATE = {"authorization", "cookie", "set-cookie", "request_headers", "response_headers", "headers", "conn_enc", "api_key_enc", "credentials", "dsn", "private_key", "ca_pem", "token", "keytab", "passphrase", "connection_string"}


def answer_protocol_error(text, calls):
    """Recognize empty/protocol responses, without judging or rewriting prose."""
    if calls:
        return "tool_calls_in_final"
    if not text.strip():
        return "empty_final"
    # Reserved protocol delimiters, not wording/citation/claim validation.
    if any(marker in text for marker in ("<｜｜DSML｜｜", "<tool_call>", "<function_call>", "<function=")):
        return "tool_markup_in_final"
    return None


class NoDiagnosisAnswer(ValueError):
    pass


def clean(value):
    """Keep model/tool text, but remove authentication fields and secret assignments."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()
                if str(k).lower() not in _PRIVATE
                and not any(term in str(k).lower() for term in ("password", "passwd", "secret", "api_key", "access_token"))}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, bytes):
        return clean(value.decode("utf-8", "replace"))
    if isinstance(value, str):
        if value.lstrip().startswith(("{", "[")):
            try:
                return dumps(clean(json.loads(value)))
            except ValueError:
                pass
        return redact(value)
    return value


def page(value, offset=0, limit=PAGE_CHARS):
    """Character pages preserve complete large single records; nothing is silently lost."""
    text = dumps(clean(value))
    offset = max(0, int(offset))
    limit = min(PAGE_CHARS, max(1, int(limit)))
    end = min(len(text), offset + limit)
    return {"text": text[offset:end], "offset": offset, "limit": limit, "total_chars": len(text),
            "next_offset": end if end < len(text) else None}


REASONING_NOTICE = "回答模型当时的推理，是它的判断，不是记录里的事实"
STATEMENT_NOTICE = "回答模型当时的表述，是它的说法，不是记录里的事实"


def model_evidence(value, *, model_content=False):
    """Label by saved roles/fields, never by interpreting the text's claims.

    This is a model-only projection. Raw UI records retain their original text.
    JSON-encoded cached request/response bodies receive the same role handling.
    """
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (ValueError, TypeError):
            return value
        return model_evidence(decoded) if isinstance(decoded, (dict, list)) else value
    if isinstance(value, list):
        return [model_evidence(item) for item in value]
    if not isinstance(value, dict):
        return value
    event_type = value.get("type")
    result = {key: model_evidence(item, model_content=key == "payload" and event_type in {"done", "answer.draft", "answer.wording"})
              for key, item in value.items()}
    def mark(key, reasoning=False):
        # The same key also occurs in request configuration, e.g.
        # thinking={"type":"enabled"}. Configuration is a recorded fact.
        if isinstance(value.get(key), str) and value[key]:
            result[key] = {"evidence_kind": "answer_model_reasoning" if reasoning else "answer_model_statement",
                           "notice": REASONING_NOTICE if reasoning else STATEMENT_NOTICE,
                           "text": model_evidence(value[key])}
    if model_content or value.get("role") == "assistant":
        for key in ("reasoning", "reasoning_content", "thinking"):
            mark(key, True)
    if value.get("role") == "assistant":
        for key in ("content", "text"):
            mark(key)
    if event_type in {"reasoning.delta", "text.delta"} and isinstance(value.get("payload"), dict):
        payload = dict(result["payload"])
        if "text" in value["payload"]:
            payload["text"] = {"evidence_kind": "answer_model_reasoning" if event_type == "reasoning.delta" else "answer_model_statement",
                               "notice": REASONING_NOTICE if event_type == "reasoning.delta" else STATEMENT_NOTICE,
                               "text": value["payload"]["text"]}
        result["payload"] = payload
    if event_type in {"done", "answer.draft", "answer.wording"} and isinstance(value.get("payload"), dict):
        payload = dict(result["payload"])
        for key in ("answer_markdown", "text", "summary", "title", "insights"):
            if key in value["payload"]:
                payload[key] = {"evidence_kind": "answer_model_statement", "notice": STATEMENT_NOTICE,
                                "text": model_evidence(value["payload"][key])}
        result["payload"] = payload
    # OpenAI response message/delta objects may omit the assistant role.
    if isinstance(value.get("choices"), list):
        result["choices"] = [model_evidence({**item, **{key: {"role": "assistant", **item[key]}
                             for key in ("message", "delta") if isinstance(item.get(key), dict)}})
                             if isinstance(item, dict) else model_evidence(item) for item in value["choices"]]
    if value.get("role") == "tool":
        result["evidence_kind"] = "recorded_tool_result"
    if value.get("record_kind") == "raw_exchange" and value.get("response_text"):
        result["response_text"] = {"evidence_kind": "recorded_model_response", "notice": REASONING_NOTICE + "。" + STATEMENT_NOTICE,
                                   "text": result["response_text"]}
    return result


def source_units(value, path=()):
    """Keep original unit order, adding complete parent-list structure context."""
    units = _source_units(value, path)
    paths = [tuple(unit["path"]) for unit in units]
    first_descendant, exact = {}, {}
    for index, unit_path in enumerate(paths):
        exact.setdefault(unit_path, index)
        for length in range(len(unit_path) + 1):
            first_descendant.setdefault(unit_path[:length], index)
    contexts = [[] for _ in units]
    lists = []
    def visit(item, current, ancestors=0, parent=None, wording_event_path=None):
        if isinstance(item, dict):
            event_location = ((len(current) == 1 and isinstance(current[0], int))
                              or (len(current) >= 2 and current[-2] == "events" and isinstance(current[-1], int)))
            if event_location and item.get("type") in {"answer.draft", "answer.wording", "done"}:
                wording_event_path = current
            if item.get("evidence_kind") in {"answer_model_reasoning", "answer_model_statement", "recorded_model_response"}:
                visit(item.get("text"), current, ancestors, wording_event_path=wording_event_path)
            else:
                for key, child in item.items():
                    visit(child, (*current, key), ancestors, item, wording_event_path)
        elif isinstance(item, list):
            owner = first_descendant.get(current)
            if owner is None:
                owner = next((exact[current[:length]] for length in range(len(current), -1, -1)
                              if current[:length] in exact), 0)
            kind = units[owner]["source_kind"]
            stats = {"path": list(current), "source_kind": kind, "scope": "complete_saved_list", "total_items": len(item),
                     "distinct_item_count": len(_distinct_value_counts(item)),
                     "distinct_text_count": len(_distinct_value_counts([child["text"] for child in item])) if all(isinstance(child, dict) and isinstance(child.get("text"), str) for child in item) else None,
                     "note": "完整已保存列表的结构计数，不按本页采样；total_items是原列表项数，去重项数或去重text数不替代原项数，结构计数不证明处理或替换成功。"}
            if (wording_event_path is not None and current == (*wording_event_path, "payload", "wording", "physical_names")
                    and isinstance(parent, dict) and "applied" in parent
                    and kind not in {"answer_model_reasoning", "answer_model_statement", "recorded_model_response", "answer_model_tool_call"}):
                stats["field_semantics"] = {"field": "physical_names", "list_role": "original_draft_detected_positions",
                    "count_unit": "detected_position", "applied": parent["applied"] if isinstance(parent["applied"], bool) else None,
                    "applied_scope": "whole_wording_revision", "per_position_replacement_receipts": False,
                    "note": "physical_names在改写前扫描原稿，记录检测位置；列表长度是检测位置次数，distinct_text_count另数不同文本。applied仅表示整轮改写是否被采用，现有记录没有逐位置替换目标或成功回执，不能把检测位置计成已替换位置。"}
            contexts[owner].append(stats)
            lists.append((current, ancestors, stats))
            for index, child in enumerate(item):
                visit(child, (*current, index), ancestors + 1, wording_event_path=wording_event_path)
    visit(value, tuple(path))
    # A page can begin in the middle of a flattened nested list. Every child
    # unit therefore carries its nearest complete parent-list context. The
    # outermost lists stay on their first unit to avoid repeating event totals.
    for index, unit_path in enumerate(paths):
        parents = [(current, stats) for current, ancestors, stats in lists
                   if ancestors and unit_path[:len(current)] == current]
        if parents:
            _, stats = max(parents, key=lambda pair: len(pair[0]))
            if stats not in contexts[index]:
                contexts[index].append(stats)
        if contexts[index]:
            unit = units[index]
            units[index] = {**{key: child for key, child in unit.items() if key != "value"},
                            "list_statistics": contexts[index], "value": unit["value"]}
    return units


def _source_units(value, path=()):
    """Lossless structural compartments; never classify claims by their words."""
    def unit(kind, payload, notice="保存的记录内容；按其来源解释"):
        return {"path": list(path), "source_kind": kind, "notice": notice, "value": payload}
    if isinstance(value, dict):
        kind = value.get("evidence_kind")
        if kind in {"answer_model_reasoning", "answer_model_statement", "recorded_model_response"}:
            return [unit(kind, value.get("text"), value["notice"])]
        if kind == "recorded_tool_result" or value.get("type") == "tool.result":
            return [unit("recorded_tool_result", value, "保存的工具返回；这是工具记录，不是回答模型的推理")]
        if value.get("role") == "assistant":
            result = []
            for key, item in value.items():
                if key == "tool_calls":
                    result.append({"path": [*path, key], "source_kind": "answer_model_tool_call", "notice": STATEMENT_NOTICE,
                                   "value": item})
                else:
                    result.extend(_source_units(item, (*path, key)))
            return result
        result, metadata = [], {}
        for key, item in value.items():
            if key == "frames" and isinstance(item, list):
                if not item:
                    metadata[key] = []
                for index, frame in enumerate(item):
                    result.append({"path": [*path, key, index], "source_kind": "saved_frame",
                                   "notice": "保存的查询结果，不是回答模型的推理", "value": frame})
            elif isinstance(item, (dict, list)):
                result.extend(_source_units(item, (*path, key)))
            else:
                metadata[key] = item
        if metadata or not value:
            result.insert(0, unit("recorded_metadata", metadata))
        return result
    if isinstance(value, list):
        if not value:
            return [unit("recorded_metadata", [])]
        return [part for index, item in enumerate(value) for part in _source_units(item, (*path, index))]
    return [unit("recorded_metadata", value)]


def item_page(items, args, **context):
    """Choose complete items first; only an oversized single item needs chars."""
    offset = max(0, int(args.get("offset", 0)))
    limit = min(PAGE_ITEMS, max(1, int(args.get("limit", PAGE_ITEMS))))
    budget = min(PAGE_CHARS, max(1, int(args.get("char_limit", PAGE_CHARS))))
    selected, used = [], 2
    for item in items[offset:offset + limit]:
        size = len(dumps(clean(model_evidence(item)))) + (1 if selected else 0)
        if selected and used + size > budget:
            break
        selected.append(item)
        used += size
    end = offset + len(selected)
    return {**context, "items": selected, "offset": offset, "total": len(items),
            "total_chars": len(dumps(clean(model_evidence(items)))),
            "next_offset": end if end < len(items) else None}


def model_page(value, args=None, record_id=None, delivery=None):
    """Complete control metadata and status precede any bounded content fragment."""
    args = args or {}
    projected = model_evidence(clean(value))
    statistics_result = isinstance(projected, dict) and projected.get("record_type") == "record_statistics"
    if statistics_result:
        projected.pop("record_type")
    record_value_scope = projected.pop("record_value_scope", None) if statistics_result else None
    aggregate = projected.pop("aggregate_context", None) if isinstance(projected, dict) else None
    ordering = projected.pop("record_order", record_order(args.get("kind"))) if isinstance(projected, dict) else record_order(args.get("kind"))
    if args.get("kind") in {"step", "parents", "events", "timeline"} and not statistics_result:
        raw_items = projected["record_items"] if isinstance(projected, dict) and "record_items" in projected else projected
        projected = item_page(source_units(raw_items), args, item_path="source_units")
    collection = isinstance(projected, dict) and isinstance(projected.get("items"), list)
    content = projected["items"] if collection else projected
    control_keys = {"offset", "total", "total_chars", "next_offset", "item_path", "request_counts", "record_count_note"}
    context = {key: item for key, item in projected.items() if key not in control_keys and key != "items"} if collection else {}
    row_sets, list_statistics = [], []
    raw, segments = _model_body(content, aggregate, row_sets, list_statistics, context=context)
    record_value_spans = _record_value_spans(content, aggregate, segments, record_value_scope) if record_value_scope is not None else []
    step_index = (aggregate.get("recorded_step_index") if isinstance(aggregate, dict) else None)
    if step_index is None and isinstance(content, dict):
        step_index = content.get("recorded_step_index")
    start = max(0, int(args.get("char_offset", 0)))
    limit = min(PAGE_CHARS, max(1, int(args.get("_page_chars", args.get("char_limit", PAGE_CHARS)))))
    end = min(len(raw), start + limit)
    partial = start > 0 or end < len(raw)
    offset = projected.get("offset", 0) if collection else 0
    count = len(projected["items"]) if collection else 1
    total = projected.get("total", count) if collection else count
    item_unit = projected.get("item_path", "原记录列表项") if collection else "单份工具记录"
    if item_unit == "source_units":
        item_unit = "source_units（来源拆分单元，不等于原事件或原记录数）"
    next_item = projected.get("next_offset") if collection else None
    next_char = end if end < len(raw) else None
    following = max(0, total - offset - count)
    item_deliveries = []
    item_segments = [(left, right) for left, right, source in segments
                     if source["source_kind"] not in {"full_record_aggregate", "record_context"}]
    for index, (left, right) in enumerate(item_segments, offset):
        if left < end and right > start:
            item_deliveries.append({"index": index, "item_chars": right - left, "body_span": [left, right],
                                    "selection_offset": offset,
                                    "ranges": [[max(start, left) - left, min(end, right) - left]]})
    page_coverage = _item_coverage(total, item_deliveries, f"本页（分页单元：{item_unit}）")
    record_value_deliveries = []
    for span in record_value_spans:
        left, right = span["body_span"]
        identity_left, identity_right = span["identity_span"]
        if left < end and right > start or identity_left < end and identity_right > start:
            record_value_deliveries.append({**span,
                "ranges": [[max(start, left) - left, min(end, right) - left]] if left < end and right > start else [],
                "identity_chars": identity_right - identity_left,
                "identity_ranges": [[max(start, identity_left) - identity_left, min(end, identity_right) - identity_left]] if identity_left < end and identity_right > start else []})
    record_value_delivery = _record_value_coverage(record_value_scope, record_value_deliveries, "本页") if record_value_scope is not None else None
    metadata = {key: item for key, item in projected.items() if key in control_keys} if collection else {}
    metadata.update(record_id=record_id, total_items=total,
                    total_chars=(projected.get("total_chars", len(dumps(content))) + len(raw) - len(dumps(content))) if collection else len(raw),
                    item_start=offset + 1 if count else None, item_end=offset + count if count else None,
                    unread_items=page_coverage["not_fully_delivered_items"], next_offset=offset if next_char is not None else next_item, char_offset=start,
                    next_char_offset=next_char, partial_item=partial,
                    following_items=following, preceding_chars=start,
                    current_item_has_more=next_char is not None,
                    selected_chars=len(raw), returned_chars=max(0, end - start))
    metadata.update({key: value for key, value in page_coverage.items() if key not in {"unread_ranges", "coverage_statement"}},
                    item_unit=item_unit, selection_note="本页选取范围（不等于已读）", delivery_statement=page_coverage["coverage_statement"])
    if record_value_delivery is not None:
        metadata.update(record_value_delivery=record_value_delivery)
        metadata["delivery_statement"] += " " + record_value_delivery["coverage_statement"]
    fragment_sources = [source for left, right, source in segments if left < end and right > start]
    metadata.update(fragment_sources=fragment_sources, record_order=ordering,
                    aggregate_scope="基于完整记录，不是本页",
                    aggregate_location="本页正文顶部，可用相同offset继续char_offset" if aggregate is not None else "完整统计见summary")
    if args.get("kind") in {"catalog", "summary"}:
        metadata["catalog_scope"] = CATALOG_SCOPE_NOTICE
    if len(fragment_sources) == 1:
        metadata.update(unit_path=fragment_sources[0]["path"], source_kind=fragment_sources[0]["source_kind"],
                        source_notice=fragment_sources[0]["notice"])
    status = (metadata["delivery_statement"] + f" 分页状态：共{metadata['total_chars']}字符；本页选取范围（不等于已读）"
              f"{metadata['item_start'] or 0}–{metadata['item_end'] or 0}；后续未展示{following}条；本项前方{start}字符；"
              f"下一条目offset={metadata['next_offset']}；下一字符char_offset={next_char}；"
              f"顺序：{metadata['record_order']}；"
              + ("本页只包含条目片段；本项仍有后续字符。" if next_char is not None else
                 "本页只包含条目末段；本项已无后续字符，前方内容不在本页。" if partial else "本页条目完整。"))
    notices = REASONING_NOTICE + "。" + STATEMENT_NOTICE + "。"
    rendered = status + "\n" + notices + "\n" + dumps(metadata) + "\n" + raw[start:end]
    if len(rendered.encode("utf-8")) > MAX_RESPONSE_BYTES:
        if end - start <= 1:
            raise ValidationError("诊断分页控制信息超过工具返回上限")
        return model_page(value, {**args, "_page_chars": max(1, (end - start) // 2)}, record_id, delivery)
    if delivery is not None:
        delivery.update(total_items=total, item_start=metadata["item_start"], item_end=metadata["item_end"],
                        selection_note=metadata["selection_note"], item_unit=item_unit, item_deliveries=item_deliveries,
                        delivery_statement=metadata["delivery_statement"],
                        fully_delivered_items=page_coverage["fully_delivered_items"],
                        partial_item_indices=page_coverage["partial_item_indices"],
                        not_fully_delivered_items=page_coverage["not_fully_delivered_items"],
                        never_delivered_items=page_coverage["never_delivered_items"],
                        returned_items=page_coverage["fully_delivered_items"], fragment_items=len(page_coverage["partial_item_indices"]),
                        total_chars=metadata["total_chars"], char_offset=start, returned_chars=max(0, end - start),
                        selected_chars=len(raw), next_offset=metadata["next_offset"], next_char_offset=next_char,
                        complete=page_coverage["complete"],
                        row_sets=[_delivered_rows(row_set, start, end)
                                  for row_set in row_sets if row_set["left"] < end and row_set["right"] > start])
        if record_value_delivery is not None:
            delivery.update(record_value_scope=record_value_scope, record_value_deliveries=record_value_deliveries,
                            record_value_delivery=record_value_delivery)
        if args.get("kind") in {"catalog", "summary"}:
            delivery["catalog_scope"] = CATALOG_SCOPE_NOTICE
        if step_index is not None:
            delivered_index = _delivered_step_index(step_index, raw, start, end)
            if delivered_index is not None:
                delivery["recorded_step_index"] = delivered_index
        delivered_statistics = []
        for left, right, statistics in list_statistics:
            if start <= left and right <= end and statistics not in delivered_statistics:
                delivered_statistics.append(statistics)
        if delivered_statistics:
            delivery["list_statistics"] = delivered_statistics
    return rendered


def _model_body(content, aggregate=None, row_sets=None, list_statistics=None, context=None):
    """Serialize bounded body sections while retaining exact source spans."""
    parts, segments, cursor = [], [], 0
    def append(text):
        nonlocal cursor
        parts.append(text)
        cursor += len(text)
    if aggregate is not None:
        left = cursor
        append('{"aggregate_context":' + dumps(aggregate) + ',"items":')
        segments.append((left, cursor, {"path": ["aggregate_context"], "source_kind": "full_record_aggregate",
                                       "notice": "基于完整记录的统计，不是本页条目统计；不属于事件或回答模型推理"}))
    if context:
        left = cursor
        append('{"context":' + dumps(context) + ',"items":')
        segments.append((left, cursor, {"path": ["context"], "source_kind": "record_context",
                                       "notice": "完整保存的上下文，不计为已交付列表项"}))
    if isinstance(content, list):
        append("[")
        for index, item in enumerate(content):
            if index:
                append(",")
            left = cursor
            if row_sets is not None:
                _row_spans(item, cursor, ["items", index], row_sets)
            append(dumps(item))
            if list_statistics is not None and isinstance(item, dict):
                position = left + 1
                for item_index, (key, child) in enumerate(item.items()):
                    position += (1 if item_index else 0) + len(dumps(key)) + 1
                    if key == "list_statistics" and isinstance(child, list):
                        position += 1
                        for statistic_index, statistic in enumerate(child):
                            position += 1 if statistic_index else 0
                            right = position + len(dumps(statistic))
                            list_statistics.append((position, right, statistic))
                            position = right
                        break
                    position += len(dumps(child))
            source = {"path": item.get("path", ["items", index]), "source_kind": item.get("source_kind", "recorded_record"),
                      "notice": item.get("notice", "保存的记录；回答模型文本按正文来源标签解释")} if isinstance(item, dict) else {
                          "path": ["items", index], "source_kind": "recorded_record", "notice": "保存的记录"}
            segments.append((left, cursor, source))
        append("]")
    else:
        left = cursor
        if row_sets is not None:
            _row_spans(content, cursor, [], row_sets)
        append(dumps(content))
        segments.append((left, cursor, {"path": [], "source_kind": "recorded_record", "notice": "保存的记录，内部文字按来源标签解释"}))
    if context:
        append("}")
    if aggregate is not None:
        append("}")
    return "".join(parts), segments


def _row_spans(value, start, path, output):
    """Locate complete serialized rows actually delivered, not catalog row counts.

    Offsets use the same compact JSON encoder as the tool body. A cut row is
    not counted as returned; its text remains available through continuation.
    """
    if isinstance(value, dict):
        model_kinds = {"answer_model_reasoning", "answer_model_statement", "recorded_model_response", "answer_model_tool_call"}
        if value.get("evidence_kind") in model_kinds or value.get("source_kind") in model_kinds:
            return
        cursor = start + 1
        for index, (key, child) in enumerate(value.items()):
            cursor += (1 if index else 0) + len(dumps(key)) + 1
            if key in {"rows", "preview"} and isinstance(child, list):
                left, spans = cursor + 1, []
                for row_index, row in enumerate(child):
                    left += 1 if row_index else 0
                    right = left + len(dumps(row))
                    spans.append((left, right))
                    left = right
                columns = value.get("columns", [])
                row_set = {"path": "/" + "/".join(map(str, [*path, key])),
                               "columns": columns if isinstance(columns, list) else [],
                               "total_recorded_rows": value.get("row_count", len(child)),
                               "stored_rows": len(child), "truncated": bool(value.get("truncated")),
                               "row_offset": value.get("row_offset", 0),
                               "shared_result_page": bool(value.get("shared_result_page")),
                               "saved_result_id": value.get("saved_result_id"),
                               "left": cursor, "right": cursor + len(dumps(child)), "spans": spans, "rows": child}
                if key == "rows" and isinstance(columns, list) and not value.get("shared_result_page"):
                    row_set["numeric_summary"] = _numeric_summary(value, columns, child)
                output.append(row_set)
            else:
                _row_spans(child, cursor, [*path, key], output)
            cursor += len(dumps(child))
    elif isinstance(value, list):
        cursor = start + 1
        for index, child in enumerate(value):
            cursor += 1 if index else 0
            _row_spans(child, cursor, [*path, index], output)
            cursor += len(dumps(child))


def _delivered_rows(row_set, start, end):
    """Bounded original values from whole rows in this exact body fragment."""
    result = {key: value for key, value in row_set.items() if key not in {"rows", "spans", "left", "right"}}
    complete = [(row_set.get("row_offset", 0) + index + 1, row) for index, (row, (left, right)) in enumerate(zip(row_set["rows"], row_set["spans"]))
                if start <= left and right <= end]
    preview, used = [], 2
    for number, row in complete:
        item = {"row_number": number, "values": row}
        size = len(dumps(item)) + (1 if preview else 0)
        if len(preview) < READ_PREVIEW_ROWS and used + size <= READ_PREVIEW_CHARS:
            preview.append(item)
            used += size
    result.update(returned_rows=len(complete), row_preview=preview,
                  returned_row_start=complete[0][0] if complete else None,
                  returned_row_end=complete[-1][0] if complete else None,
                  preview_row_limit=READ_PREVIEW_ROWS, preview_char_limit=READ_PREVIEW_CHARS,
                  omitted_returned_rows=len(complete) - len(preview),
                  preview_scope="仅本工具正文片段确实完整交付的行，保留原列、原值和保存结果中的行号；未完整交付的行不补入，预览省略不改变原工具正文。")
    return result


def _delivered_step_index(index, raw, start, end):
    """Keep only whole index groups present in this actual body fragment."""
    prefix = '"recorded_step_index":'
    position = raw.find(prefix)
    if position < 0:
        return None
    left = position + len(prefix)
    right = left + len(dumps(index))
    if left >= end or right <= start:
        return None
    cursor = left + 1
    for number, (key, value) in enumerate(index.items()):
        cursor += (1 if number else 0) + len(dumps(key)) + 1
        if key == "steps":
            cursor += 1
            steps = []
            for number, group in enumerate(value):
                cursor += 1 if number else 0
                group_end = cursor + len(dumps(group))
                if start <= cursor and group_end <= end:
                    steps.append(group)
                cursor = group_end
            return {**index, "steps": steps, "total_steps": len(value), "returned_steps": len(steps),
                    "omitted_steps": len(value) - len(steps), "complete": start <= left and right <= end,
                    "delivery_note": "steps仅保留本工具正文片段完整交付的索引组；总量来自完整已保存facts，未展示或分片的组不补入，仍可按原工具参数续读。"}
        cursor += len(dumps(value))
    return None


def recorded_step_index(facts, events):
    """Compact relationships from stored facts, never model prose or ordinals."""
    populations = {key: facts.get(key) if isinstance(facts.get(key), list) else None
                   for key in ("steps", "sql", "model_requests", "knowledge")}
    groups = {}
    def group(item):
        step = item.get("step")
        key = dumps(step)
        return groups.setdefault(key, {"step": step, "step_start_seq": None, "sql_calls": [],
                                      "sql_count": 0 if populations["sql"] is not None else None,
                                      "model_request_count": 0 if populations["model_requests"] is not None else None,
                                      "knowledge_count": 0 if populations["knowledge"] is not None else None})
    for item in populations["steps"] or []:
        if isinstance(item, dict):
            row = group(item)
            if row["step_start_seq"] is None:
                row["step_start_seq"] = item.get("seq")
    calls = {}
    for event in events or []:
        payload = event.get("payload") or {}
        if event.get("type") == "tool.call" and isinstance(payload, dict) and payload.get("call_id"):
            calls.setdefault(payload["call_id"], event.get("seq"))
    for item in populations["sql"] or []:
        if not isinstance(item, dict):
            continue
        row = group(item)
        sql = item.get("text") if isinstance(item.get("text"), str) else item.get("sql_brief")
        sql = sql if isinstance(sql, str) else ""
        record_seq, tool_call_seq = item.get("seq"), calls.get(item.get("call_id"))
        row["sql_calls"].append({"step": item.get("step"), "call_id": item.get("call_id"),
                                 "record_seq": record_seq, "tool_call_seq": tool_call_seq,
                                 "seq_source": "facts.sql.seq" if record_seq is not None else "tool.call.seq" if tool_call_seq is not None else "unknown",
                                 "status": "rejected" if item.get("rejected") else item.get("status") or ("failed" if item.get("error") else "recorded" if "error" in item else "unknown"),
                                 "sql_brief": sql[:160], "sql_chars": len(sql), "sql_brief_truncated": len(sql) > 160})
        row["sql_count"] += 1
    for key, count in (("model_requests", "model_request_count"), ("knowledge", "knowledge_count")):
        for item in populations[key] or []:
            if isinstance(item, dict):
                group(item)[count] += 1
    return {"scope": "complete_recorded_facts",
            "note": "基于完整已保存facts.steps/sql/model_requests/knowledge；step按各记录原值保留，不加1、不按列表位置或模型轮次重编号，缺失step为null。后一步的模型请求、推理或正文再次提到失败，不改变SQL调用原step。model_request_count只数canonical facts记录，不混入调试镜像；未保存的列表计数为null。record_seq仅来自facts.sql.seq，tool_call_seq仅按相同call_id匹配原tool.call事件，不互相冒充。SQL只给最多160字符摘要，完整原记录仍可分页读取。",
            "totals": {"step_groups": len(groups), "sql_records": len(populations["sql"]) if populations["sql"] is not None else None,
                       "model_request_records": len(populations["model_requests"]) if populations["model_requests"] is not None else None,
                       "knowledge_records": len(populations["knowledge"]) if populations["knowledge"] is not None else None},
            "steps": list(groups.values())}


def _numeric_summary(value, columns, rows):
    """Arithmetic over all stored rows, independently of the delivered preview.

    String decimals also occur in saved SQL results. Parse only finite decimal
    literals; booleans and mixed text columns are never treated as numbers.
    Summation precision follows the actual operands, rather than binary floats
    or Decimal's default 28-digit context.
    """
    summaries = []
    for index, column in enumerate(columns):
        if not isinstance(column, str):
            continue
        numbers, nulls, other = [], 0, 0
        for row in rows:
            if isinstance(row, dict) and column in row:
                item = row[column]
            elif isinstance(row, (list, tuple)) and index < len(row):
                item = row[index]
            else:
                other += 1
                continue
            if item is None:
                nulls += 1
            else:
                parsed = _decimal_number(item)
                if parsed is None:
                    other += 1
                else:
                    numbers.append(parsed)
        if numbers and not other:
            summaries.append({"column": column, "column_index": index, "numeric_count": len(numbers),
                              "null_count": nulls, "non_numeric_count": other, "sum": _decimal_statistics(numbers)["sum"]})
    recorded_count = value.get("row_count")
    truncated = (any(bool(value.get(key)) for key in ("truncated", "rows_truncated", "row_limit_reached", "payload_limit_reached", "frame_payload_limit_reached", "truncated_cells"))
                 or (isinstance(recorded_count, int) and not isinstance(recorded_count, bool) and recorded_count > len(rows)))
    return {"scope": "complete_saved_result", "stored_rows": len(rows), "source_result_truncated": truncated,
            "columns": summaries,
            "note": "基于该结果全部已保存行的整列算术，不受本页或行值预览上限影响；只统计所有非空值均可解析为有限十进制的列，bool不算数值。sum仅为数值相加，不自动具有业务意义；源结果截断时不包含未保存行，也不代表数据库全量。"}


def _decimal_number(item):
    if isinstance(item, bool) or not isinstance(item, (int, float, Decimal, str)):
        return None
    text = str(item).strip()
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", text):
        return None
    parsed = Decimal(text)
    return parsed if parsed.is_finite() else None


def _decimal_statistics(numbers):
    if not numbers:
        return {"count": 0, "min": None, "max": None, "sum": None}
    integer_digits = max(1, max(number.adjusted() + 1 for number in numbers))
    scale = max(0, -min(number.as_tuple().exponent for number in numbers))
    with localcontext() as context:
        context.prec = integer_digits + scale + len(str(len(numbers))) + 1
        total = sum(numbers, Decimal(0))
    return {"count": len(numbers), "min": format(min(numbers), "f"), "max": format(max(numbers), "f"), "sum": format(total, "f")}


def _value_key(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _distinct_value_counts(values):
    groups = {}
    for value in values:
        key = _value_key(value)
        group = groups.setdefault(key, {"value": value, "count": 0})
        group["count"] += 1
    return list(groups.values())


_MISSING = object()


def _field_at(value, path):
    for key in path:
        if isinstance(value, dict) and isinstance(key, str) and key in value:
            value = value[key]
        elif isinstance(value, list) and isinstance(key, int) and not isinstance(key, bool) and 0 <= key < len(value):
            value = value[key]
        else:
            return _MISSING
    return value


def _field_types(values):
    counts = {key: 0 for key in ("missing", "null", "boolean", "number", "string", "object", "array", "empty_list")}
    for value in values:
        if value is _MISSING:
            kind = "missing"
        elif value is None:
            kind = "null"
        elif isinstance(value, bool):
            kind = "boolean"
        elif isinstance(value, (int, float, Decimal)):
            kind = "number"
        elif isinstance(value, str):
            kind = "string"
        elif isinstance(value, dict):
            kind = "object"
        else:
            kind = "array"
        counts[kind] += 1
        if isinstance(value, list) and not value:
            counts["empty_list"] += 1
    return counts


def record_statistics(value, args):
    """Complete Records.value view; pagination never limits its population."""
    record_path, field_path = args.get("record_path", []), args.get("field_path", [])
    filters, key_fields = args.get("filters", []), args.get("key_fields", [])
    if not isinstance(filters, list) or not isinstance(key_fields, list):
        raise ValidationError("filters与key_fields须为数组")
    paths = [record_path, field_path, *key_fields, *(item.get("path") for item in filters if isinstance(item, dict))]
    if any(not isinstance(path, list) or any(isinstance(key, bool) or not isinstance(key, (str, int)) or isinstance(key, int) and key < 0 for key in path) for path in paths):
        raise ValidationError("字段路径须为字符串或非负整数数组；整数是JSON从0开始的索引")
    if any(not isinstance(item, dict) or set(item) != {"path", "equals"} for item in filters):
        raise ValidationError("筛选项须包含path与equals；仅支持保存JSON值的严格相等筛选")
    population = _field_at(clean(value), record_path)
    if population is _MISSING:
        raise ValidationError("record_path在完整已保存原记录中不存在")
    original_type = _field_types([population])
    source = population if isinstance(population, list) else [population]
    matched = [(index, item) for index, item in enumerate(source)
               if all((selected := _field_at(item, condition["path"])) is not _MISSING
                      and _value_key(selected) == _value_key(condition["equals"]) for condition in filters)]
    values = [_field_at(item, field_path) for _, item in matched]
    present = [item for item in values if item is not _MISSING]
    numbers = [number for item in present if item is not None and (number := _decimal_number(item)) is not None]
    fields = list(dict.fromkeys(key for item in present if isinstance(item, dict) for key in item))
    distinct = _distinct_value_counts(present)
    representatives = {}
    for record_index, ((source_index, _), selected) in enumerate(zip(matched, values), 1):
        if selected is not _MISSING:
            representatives.setdefault(_value_key(selected), (record_index, source_index + 1))
    distinct = [{"record_index": representatives[_value_key(item["value"])][0],
                 "source_index": representatives[_value_key(item["value"])][1], **item,
                 "whole_record_value": not field_path and model_evidence(item["value"]) == item["value"]} for item in distinct]
    lengths = [len(item) for item in present if isinstance(item, str)]
    metadata = {"source_label": f"Records.value(kind={args['kind']})完整保存记录视图（clean脱敏后），未经过source_units或分页采样",
                "statistics_scope": "complete_saved_record_view", "kind": args["kind"], "record_path": record_path,
                "view_selector": {key: args[key] for key in ("kind", "step", "frame_id", "history_index", "history_kind") if key in args},
                "field_path": field_path, "filters": clean(filters), "population_type": original_type,
                "source_population_count": len(source), "matched_population_count": len(matched),
                "field_types": _field_types(values), "numeric": {**_decimal_statistics(numbers),
                    "non_numeric_non_null_count": sum(item is not None and _decimal_number(item) is None for item in present)},
                "string_lengths": {"unit": "Python len(str), Unicode code points, not JSON wrapper characters or bytes",
                    "count": len(lengths), "missing_count": len(values) - len(present),
                    "null_count": sum(item is None for item in present),
                    "non_string_non_null_count": sum(item is not None and not isinstance(item, str) for item in present),
                    "min": min(lengths) if lengths else None, "max": max(lengths) if lengths else None,
                    "sum": sum(lengths) if lengths else None},
                "distinct_values": distinct,
                "object_fields": [{"field": key, "types": _field_types([item.get(key, _MISSING) if isinstance(item, dict) else _MISSING for item in values])} for key in fields],
                "index_basis": "顺序输出index为原始列表从1开始的位置；筛选不重排、不重编号；路径中的整数仍为JSON从0开始的索引",
                "population_note": "source_population_count与matched_population_count是所选完整保存记录视图的统计人口；分页total_items只数统计顺序输出项。Records.value可能含派生view或默认字段，missing/null只描述该视图，不证明数据库原JSON是否缺失；已填默认值无法逆推出原始缺失。catalog在本统计工具中是Records.value返回的当前已保存source设置视图，不是read_record(catalog)的可见表/列目录，不能将其人口当表数或列数；表/列总量读取summary.counts.catalog。source同样是当前已保存设置，不是历史快照。requests原列表含canonical_request、diagnostic_detail/raw_exchange镜像，不能把列表项数当物理请求次数；可按record_kind等字段筛选。数值范围和sum仅覆盖可解析有限十进制的非空值，bool不算数值，sum不自动具有业务意义。"}
    order = [{"record_index": record_index, "index": index + 1, "source_index": index + 1,
              "field_present": selected is not _MISSING,
              "whole_record_value": not field_path and selected is not _MISSING and model_evidence(selected) == selected,
              "string_length": len(selected) if isinstance(selected, str) else None,
              "field_value": selected if selected is not _MISSING else None,
              "key_fields": [{"path": path, "present": (value := _field_at(item, path)) is not _MISSING,
                              "value": value if value is not _MISSING else None} for path in key_fields]}
             for record_index, ((index, item), selected) in enumerate(zip(matched, values), 1)]
    result = item_page(order, args, item_path="统计顺序输出项（非原记录人口总量）")
    result["record_type"] = "record_statistics"
    result["record_value_scope"] = {"total_records": len(matched), "field_path": field_path,
                                    "source_label": metadata["source_label"], "record_path": record_path,
                                    "index_basis": "record_index为筛选后人口从1开始的序号；source_index为原列表从1开始的位置；内部交付index从0开始。distinct仅代表明确列出的首个位置，count不扩成其他身份；字段值不等于整条记录。"}
    if max(0, int(args.get("offset", 0))) == 0:
        result["aggregate_context"] = metadata
    result["record_order"] = metadata["index_basis"]
    return result


def _json_child_span(value, path, start=0):
    """Exact child coordinates under the body's existing compact JSON encoder."""
    for key in path:
        position = start + 1
        if isinstance(value, dict):
            for index, (name, child) in enumerate(value.items()):
                position += (1 if index else 0) + len(dumps(name)) + 1
                if name == key:
                    value, start = child, position
                    break
                position += len(dumps(child))
            else:
                return None
        elif isinstance(value, list) and isinstance(key, int) and 0 <= key < len(value):
            start = position + sum(len(dumps(child)) + 1 for child in value[:key])
            value = value[key]
        else:
            return None
    return start, start + len(dumps(value)), value


def _record_value_spans(content, aggregate, segments, scope):
    """Track only known generated value slots, never search arbitrary body text."""
    spans = []
    def add(entry, entry_start, key, location, field_only=False, located=None):
        located = _json_child_span(entry, [key], entry_start) if located is None else located
        if located is None:
            return
        left, right, value = located
        # Only a byte-for-byte compact JSON-preserving projection qualifies as
        # a whole saved-view record. Role labels/decoded JSON remain partial.
        whole = not scope["field_path"] and not field_only and entry.get("whole_record_value") is True
        spans.append({"index": entry["record_index"] - 1, "source_index": entry["source_index"],
                      "item_chars": right - left, "body_span": [left, right],
                      "identity_span": [entry_start, left], "identity_location": location,
                      "whole_record": whole})
    if isinstance(aggregate, dict) and isinstance(aggregate.get("distinct_values"), list):
        # Locate the array once; advancing by each compact entry keeps this
        # linear rather than repeatedly encoding all preceding distinct values.
        position = len('{"aggregate_context":') + 1
        for index, (key, child) in enumerate(aggregate.items()):
            position += (1 if index else 0) + len(dumps(key)) + 1
            if key == "distinct_values":
                position += 1
                break
            position += len(dumps(child))
        for index, entry in enumerate(aggregate["distinct_values"]):
            position += 1 if index else 0
            encoded = dumps(entry)
            value_start = position + 1
            for field_index, (key, child) in enumerate(entry.items()):
                value_start += (1 if field_index else 0) + len(dumps(key)) + 1
                if key == "value":
                    break
                value_start += len(dumps(child))
            # The null template contains no original value: encode that value
            # only once, as part of encoded, then subtract the wrapper length.
            value_chars = len(encoded) - len(dumps({**entry, "value": None})) + len("null")
            add(entry, position, "value", ["distinct_values", index],
                located=(value_start, value_start + value_chars, entry["value"]))
            position += len(encoded)
    body_segments = [(left, right) for left, right, source in segments
                     if source["source_kind"] not in {"full_record_aggregate", "record_context"}]
    for entry, (left, _) in zip(content, body_segments):
        if entry.get("field_present"):
            add(entry, left, "field_value", ["order", entry["record_index"]])
        for index, field in enumerate(entry.get("key_fields", [])):
            if field.get("present"):
                location = _json_child_span(entry, ["key_fields", index, "value"], left)
                spans.append({"index": entry["record_index"] - 1, "source_index": entry["source_index"],
                              "item_chars": location[1] - location[0], "body_span": list(location[:2]),
                              "identity_span": [left, location[0]], "identity_location": ["order_key", entry["record_index"], index],
                              "whole_record": False})
    return spans


def _record_value_coverage(scope, deliveries, label):
    """A distinct representative never stands in for its duplicate identities."""
    evidence = {}
    for item in deliveries:
        entry = evidence.setdefault(item["index"], {"source_index": item["source_index"], "values": [], "identities": {}, "seen": False})
        entry["seen"] |= bool(item["ranges"])
        if item["whole_record"]:
            entry["values"].append(item)
            identity = entry["identities"].setdefault(tuple(item["identity_location"]), {"size": item["identity_chars"], "ranges": []})
            identity["ranges"].extend(item["identity_ranges"])
    def complete(size, ranges):
        cursor = 0
        for left, right in sorted(ranges):
            if left > cursor:
                return False
            cursor = max(cursor, right)
        return cursor >= size
    full, partial = [], []
    for index, entry in sorted(evidence.items()):
        values = entry["values"]
        full_value = values and complete(values[0]["item_chars"], [span for item in values for span in item["ranges"]])
        bound = any(complete(item["size"], item["ranges"]) for item in entry["identities"].values())
        if full_value and bound:
            full.append(index)
        elif entry["seen"]:
            partial.append(index)
    total = scope["total_records"]
    partial_text = ("部分交付" + "、".join(f"第{index + 1}条" for index in partial)
                    + f"（原index={partial}，从0开始）") if partial else "部分交付0条"
    statement = (f"{label}（筛选后完整保存视图原记录值人口）：真实总量{total}条；完整交付{len(full)}条；"
                 f"{partial_text}；尚未完整{total - len(full)}条（含部分）；完全未读{total - len(full) - len(partial)}条。")
    return {"total_records": total, "fully_delivered_records": len(full), "partial_record_indices": partial,
            "not_fully_delivered_records": total - len(full), "never_delivered_records": total - len(full) - len(partial),
            "complete": len(full) == total, "coverage_statement": statement,
            "scope": scope, "note": "只计实际交付的值与身份绑定片段；非空field_path/键字段永远只算原记录部分交付。不是读取了未交付的顺序输出。统计输出项分页与原记录值交付为两条独立轨道。"}


def _item_coverage(total, deliveries, label):
    """Merge item-relative ranges, independent of selected page windows."""
    items = {}
    for delivery in deliveries:
        item = items.setdefault(delivery["index"], {"size": delivery["item_chars"], "ranges": [], "reference": delivery})
        item["size"] = max(item["size"], delivery["item_chars"])
        item["ranges"].extend(delivery["ranges"])
    full, partial, unread = [], [], []
    for index, item in sorted(items.items()):
        cursor, gaps = 0, []
        for left, right in sorted(item["ranges"]):
            if left > cursor:
                gaps.append(cursor)
            cursor = max(cursor, right)
        if cursor < item["size"]:
            gaps.append(cursor)
        if not gaps:
            full.append(index)
        else:
            partial.append(index)
            reference = item["reference"]
            unread.extend({"item_index": index, "offset": reference["selection_offset"],
                           "char_offset": reference["body_span"][0] + gap} for gap in gaps)
    # Consecutive wholly unread items need only their first offset as a resume hint.
    for index in range(total):
        if index not in items and (index == 0 or index - 1 in items):
            unread.append({"offset": index})
    not_full, never = total - len(full), total - len(full) - len(partial)
    partial_statement = ("部分交付" + "、".join(f"第{index + 1}条" for index in partial)
                         + f"（原index={partial}，从0开始）") if partial else "部分交付0条"
    statement = (f"{label}：真实总量{total}条；完整交付{len(full)}条；{partial_statement}；"
                 f"尚未完整{not_full}条（含部分）；完全未读{never}条。")
    return {"total_items": total, "fully_delivered_items": len(full), "partial_item_indices": partial,
            "not_fully_delivered_items": not_full, "never_delivered_items": never,
            "complete": not_full == 0, "unread_ranges": unread, "coverage_statement": statement}


def actual_reads(state):
    """Program facts about deliveries, shared verbatim by model and drawer."""
    reads = copy.deepcopy(state.get("reads", []))
    groups = {}
    for read in reads:
        groups.setdefault(read["selector"], []).append(read)
    for group in groups.values():
        total = max(read["result"]["total_items"] for read in group)
        coverage = _item_coverage(total, [item for read in group for item in read["result"].get("item_deliveries", [])],
                                  f"累计（分页单元：{group[0]['result'].get('item_unit', '记录项')}）")
        if any("item_deliveries" not in read["result"] for read in group) and not coverage["complete"]:
            coverage = {"total_items": total, "fully_delivered_items": None, "partial_item_indices": None,
                        "not_fully_delivered_items": None, "never_delivered_items": None,
                        "complete": None, "unread_ranges": [],
                        "coverage_statement": f"累计：真实总量{total}条；历史记录未保存逐项交付片段，完整、部分与未读数量未知。"}
        coverage["note"] = "数量与complete只覆盖该选择器分页项的真实交付；aggregate/header不计为项，其字符续读另见next_char_offset。查询截断不代表读到数据库全部行；目录行数是元数据，不是返回数据行。"
        saved_pages = [page for read in group for page in read["result"].get("saved_result_pages", [])]
        if saved_pages:
            coverage.update(selected_pages_complete=coverage["complete"],
                            unread_saved_results=[page for page in saved_pages if not page["complete"]],
                            complete=coverage["complete"] and all(page["complete"] for page in saved_pages),
                            note="selected_pages_complete仅覆盖本选择器的诊断字符页；complete还要求该选择器引用的共享结果无未读行或延后字段。其他行/字段页按各自记录展示，不把当前页读完当作全量SQL已读。")
        value_reads = [read["result"] for read in group if "record_value_scope" in read["result"]]
        if value_reads:
            record_coverage = _record_value_coverage(value_reads[0]["record_value_scope"],
                [item for result in value_reads for item in result.get("record_value_deliveries", [])], "累计")
            coverage["record_value_coverage"] = record_coverage
            coverage["coverage_statement"] += " " + record_coverage["coverage_statement"]
        for read in group:
            read["coverage"] = coverage
            read.pop("selector", None)
            read.pop("page_arguments", None)
    return reads


def reads_context(state):
    return ("本次实际读取的记录（程序按真实工具交付生成，包含本会话此前追问；不是模型计划或未执行的读取）：\n"
            + dumps(actual_reads(state)) + "\n这是读取范围清单；具体事实仍以相应工具正文为准。")


async def original_tool_text(runner, text):
    """Retain p305's original renderer before the temporary runner closes.

    The normal runner still applies all guards and paging. Its public field
    reader recovers the original text into this diagnosis's scoped storage;
    the model then receives our bounded pages, not an expired runner pointer.
    """
    from .runs.tool_results import PAGE_PREFIX
    if not text.startswith(PAGE_PREFIX):
        return text
    result_id = json.loads(text.split("\n", 1)[0][len(PAGE_PREFIX):])["result_id"]
    fragments, offset = [], 0
    while True:
        outcome = await runner.call("read_tool_result", {"result_id": result_id, "field": "/rendered_text", "text_offset": offset})
        _, separator, body = outcome.text.partition("\n")
        value = json.loads(body if separator else outcome.text)
        if not isinstance(value.get("fragment"), str):
            raise ValidationError("原始工具文字未能完整读取")
        fragments.append(value["fragment"])
        following = value.get("next_text_offset")
        if following is None:
            return "".join(fragments)
        if following <= offset:
            raise ValidationError("原始工具文字的续读位置没有前进")
        offset = following


def saved_result_page(text, source_ids):
    """Retain one shared disk page, never copy a complete SQL cursor into JSON."""
    from .runs.tool_results import PAGE_PREFIX
    header, separator, body = text.partition("\n")
    if not separator or not header.startswith(PAGE_PREFIX):
        raise ValidationError("原工具结果不在本次回答或当前权限/版本范围内")
    status, data = json.loads(header[len(PAGE_PREFIX):]), json.loads(body)
    # Give the existing delivery ledger real row spans and original row numbers.
    # Field fragments remain fragments; they do not become complete rows.
    if data.get("item_key") == "rows" and isinstance(data.get("items"), list):
        metadata = data.get("metadata", {})
        data = {"columns": metadata.get("columns", []),
                "row_count": status["total_items"], "row_offset": data.get("offset", 0),
                "shared_result_page": True, "saved_result_id": status["result_id"], "rows": data["items"], **data}
        data.pop("items")
    return {"saved_result_id": status["result_id"], "source_ids": list(source_ids),
            "status": status, "data": data}


def diagnosis_result_args(value, record_id):
    """Adapt native pager readers to the diagnosis's conversation-local ID."""
    if isinstance(value, list):
        return [diagnosis_result_args(item, record_id) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: diagnosis_result_args(item, record_id) for key, item in value.items() if key != "result_id"}
    if "result_id" in value:
        result.update(record_id=record_id, saved_result_id=value["result_id"])
    return result


def saved_result_coverage(value, delivery):
    """Keep full-result unread state separate from character-page coverage."""
    if isinstance(value, list):
        return [result for item in value for result in saved_result_coverage(item, delivery)]
    if not isinstance(value, dict):
        return []
    if "saved_result_id" in value and "status" in value and "data" in value:
        status, data = value["status"], value["data"]
        row_sets = [row_set for row_set in delivery.get("row_sets", [])
                    if row_set.get("shared_result_page") and row_set.get("saved_result_id") == value["saved_result_id"]]
        return [{"saved_result_id": value["saved_result_id"], "total_items": status["total_items"],
                 "total_items_exact": status.get("total_items_exact", True),
                 "selected_disk_item_range": status["item_range"], "preceding_items": status["item_range"][0], "following_items": status["unread_items"],
                 "actual_returned_rows": sum(row_set["returned_rows"] for row_set in row_sets),
                 "actual_row_ranges": [[row_set["returned_row_start"], row_set["returned_row_end"]]
                                       for row_set in row_sets if row_set["returned_rows"]],
                 "diagnosis_page_complete": delivery["complete"],
                 "selected_disk_page_complete": bool(data.get("complete")),
                 "complete": bool(data.get("complete")) and delivery["complete"],
                 "note": "total_items是共享磁盘结果总量；selected_disk_item_range仅表示后端选取范围，不能当作已交付。actual_returned_rows/actual_row_ranges只数本次诊断字符页确实完整交付的原始行。字符页、后端选页、全部SQL行和延后字段是不同范围；字段片段不计完整行。"}]
    return [result for item in value.values() for result in saved_result_coverage(item, delivery)]


def request_counts(requests):
    """Canonical facts only; physical rows are never added from debug mirrors."""
    if requests is None:
        return {"canonical_records": None, "logical_total": None, "logical_failed": None,
                "logical_retried": None, "extra_physical_attempts": None, "physical_total": None, "physical_failed": None,
                "logical_status_unknown": None, "physical_status_unknown": None, "http_status_unknown": None,
                "note": "model_requests 未保存，不能推算请求次数"}
    def failed(item):
        status = item.get("http_status")
        return bool(item.get("error") or isinstance(status, int) and status >= 400)
    def unknown(item):
        # HTTP 200 establishes transport status, not that the model finished.
        # completed=False may be an in-flight snapshot rather than a failure.
        return not failed(item) and item.get("completed") is not True
    rows, identities, outcomes = _request_population(requests)
    complete = all(identity is not None for identity in identities)
    groups = {}
    for item, identity in zip(rows, identities):
        if identity is not None:
            groups.setdefault(identity, []).append(item)
    logical = list(outcomes.values()) if complete else None
    physical = rows if complete else None
    return {"canonical_records": len(requests),
            "logical_total": len(logical) if logical is not None else None,
            "logical_failed": sum(failed(item) for item in logical) if logical is not None else None,
            "logical_retried": sum(len(group) > 1 for group in groups.values()) if complete else None,
            "extra_physical_attempts": sum(max(0, len(group) - 1) for group in groups.values()) if complete else None,
            "physical_total": len(physical) if physical is not None else None,
            "physical_failed": sum(failed(item) for item in physical) if physical is not None else None,
            "logical_status_unknown": sum(unknown(item) for item in logical) if logical is not None else None,
            "physical_status_unknown": sum(unknown(item) for item in physical) if physical is not None else None,
            "http_status_unknown": sum(not isinstance(item.get("http_status"), int) for item in physical) if physical is not None else None,
            "recorded_failed": sum(failed(item) for item in requests),
            "note": "仅统计 facts.model_requests；逻辑请求按显式logical_id或其physical_requests容器区分；物理请求为已记录HTTP尝试；failed仅认显式error或HTTP>=400；无失败证据且未明确completed=True时为status_unknown，HTTP200不证明模型已完成。retried表示同一逻辑请求记录多次HTTP尝试（可包括重试或兼容回退）。未保存身份或物理明细时为null，不从调试镜像或步号推算。"}


def _request_population(requests):
    """Expand only explicit physical containers; retain unknown identities."""
    rows, identities, outcomes = [], [], {}
    for index, item in enumerate(requests or []):
        logical_id = item.get("logical_id")
        identity = ("logical_id", logical_id) if isinstance(logical_id, str) and logical_id else None
        children = item.get("physical_requests")
        if isinstance(children, list):
            identity = identity or ("physical_requests_container", index)
            outcomes[identity] = item
            for child in children:
                # Only these explicitly inherited classification fields; a
                # missing kind never becomes "chat" merely because it is LLM.
                rows.append({**{key: item[key] for key in ("phase", "kind") if key in item}, **child})
                identities.append(identity)
        else:
            rows.append(dict(item))
            identities.append(identity)
            if identity is not None:
                outcomes[identity] = item
    return rows, identities, outcomes


def _metric(values):
    present = [value for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)
               and math.isfinite(value) and value >= 0]
    return {"count": len(present), "missing_count": len(values) - len(present),
            "min": min(present) if present else None, "median": median(present) if present else None,
            "max": max(present) if present else None, "sum": sum(present) if present else None}


def _time_bounds(values):
    parsed = []
    for value in values:
        if not isinstance(value, str):
            continue
        try:
            instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if instant.utcoffset() is not None:
                parsed.append((instant.astimezone(timezone.utc), value))
        except (ValueError, OverflowError):
            pass
    return {"count": len(parsed), "unknown_count": len(values) - len(parsed),
            "first": min(parsed, key=lambda pair: pair[0])[1] if parsed else None,
            "last": max(parsed, key=lambda pair: pair[0])[1] if parsed else None}


def _group_value(value):
    return value if isinstance(value, str) and value else None


def request_aggregates(requests):
    """Full canonical population, independent of displayed/debug record pages."""
    if requests is None:
        return {"source": "facts.model_requests未保存；不是本页统计", "overall": None,
                "by_phase": None, "by_kind": None, "by_phase_kind": None}
    rows, identities, outcomes = _request_population(requests)
    identity_complete = all(identity is not None for identity in identities)
    positions = {}
    for index, identity in enumerate(identities):
        if identity is not None:
            positions.setdefault(identity, []).append(index)
    def stats(indices):
        selected = [rows[index] for index in indices]
        touched = {identities[index] for index in indices}
        failed = sum(bool(item.get("error") or isinstance(item.get("http_status"), int) and item["http_status"] >= 400) for item in selected)
        failed_indices = [index for index in indices if bool(rows[index].get("error") or isinstance(rows[index].get("http_status"), int) and rows[index]["http_status"] >= 400)]
        failed_identity_unknown = sum(identities[index] is None for index in failed_indices)
        unknown = sum(not (item.get("error") or isinstance(item.get("http_status"), int) and item["http_status"] >= 400)
                      and item.get("completed") is not True for item in selected)
        return {"record_count": len(selected), "physical_total": len(selected) if identity_complete else None,
                "failed": failed, "status_unknown": unknown,
                "logical_requests_with_failed_physical_attempts": None if failed_identity_unknown else len({identities[index] for index in failed_indices}),
                "failed_physical_attempts_with_unknown_logical_identity": failed_identity_unknown,
                "logical_requests_touched": len(touched) if identity_complete else None,
                "globally_retried_logical_requests_touched": sum(len(positions[key]) > 1 for key in touched) if identity_complete else None,
                "extra_physical_attempts_in_group": sum(index != positions[identities[index]][0] for index in indices) if identity_complete else None,
                "elapsed_seconds": _metric([item.get("elapsed_seconds") for item in selected]),
                "ttft_seconds": _metric([item.get("ttft_seconds") for item in selected]),
                "sent_at": _time_bounds([item.get("sent_at") for item in selected])}
    def grouped(fields):
        groups = {}
        for index, item in enumerate(rows):
            key = tuple(_group_value(item.get(field)) for field in fields)
            groups.setdefault(key, []).append(index)
        return [{**dict(zip(fields, key)), **stats(indices)} for key, indices in groups.items()]
    return {"source": "基于完整facts.model_requests，不是本页；不统计model_diagnostics/model_raw镜像",
            "canonical_records": len(requests), "expanded_records": len(rows), "identity_complete": identity_complete,
            "overall": stats(range(len(rows))), "by_phase": grouped(("phase",)), "by_kind": grouped(("kind",)),
            "by_phase_kind": grouped(("phase", "kind")),
            "definitions": "容器仅展开已保存physical_requests并继承缺失phase/kind；其他未知字段不推断。身份不全时物理/逻辑次数为null，record_count及数值统计仍基于完整已存记录。logical_requests_with_failed_physical_attempts只数本组曾出现失败物理尝试的不同已保存逻辑身份，不是最终逻辑失败数，也不是所有触及的逻辑身份数；失败尝试缺少身份时该数为null并单列unknown，不按step等字段猜身份。分组logical_requests_touched和globally_retried_logical_requests_touched是触及本组的全局逻辑请求/全局多尝试请求数，跨phase/kind可能重复，不能相加。extra_physical_attempts_in_group按完整保存序中同logical_id首条之后的条目归属计数，不按sent_at重排。elapsed/TTFT的sum是已记录请求值之和，可能并发/重叠，不能当阶段或构建墙钟时间。数值missing_count包含缺失/无效值；无观测时sum为null。时间仅比较带时区的可解析时间，缺失/无时区/无效值计unknown。"}


def event_aggregates(events):
    if events is None:
        return {"source": "完整事件记录未保存；不是本页统计", "total": None, "by_kind": None, "by_phase": None}
    groups, phases = {}, {}
    for item in events:
        payload = item.get("payload") if isinstance(item.get("payload"), dict) else {}
        choices = (("type", item.get("type")), ("payload.code", payload.get("code")), ("level", item.get("level")))
        source, kind = next(((field, _group_value(value)) for field, value in choices if _group_value(value) is not None), ("unknown", None))
        group = groups.setdefault(kind, {"items": [], "kind_sources": {}})
        group["items"].append(item)
        group["kind_sources"][source] = group["kind_sources"].get(source, 0) + 1
        phases.setdefault(_group_value(item.get("phase")), []).append(item)
    return {"source": "基于与events/timeline列表相同的完整raw事件记录，不是本页；kind依次取type、payload.code、level，均无时为unknown",
            "total": len(events), "at": _time_bounds([item.get("at") for item in events]),
            "by_kind": [{"kind": kind, "kind_sources": group["kind_sources"], "count": len(group["items"]),
                         "at": _time_bounds([item.get("at") for item in group["items"]])} for kind, group in groups.items()],
            "by_phase": [{"phase": phase, "field_source": "raw event.phase", "count": len(items),
                          "at": _time_bounds([item.get("at") for item in items])} for phase, items in phases.items()]}


def timing_accounting(facts):
    """Recorded build main-stage arithmetic; independent clock scopes stay separate."""
    if facts.get("kind") != "build":
        return None
    path = "stages" if "stages" in facts else "steps"
    stages = facts.get(path)
    if not isinstance(stages, list):
        stages = []
    main, values = [], []
    for index, item in enumerate(stages):
        if not isinstance(item, dict) or not isinstance(item.get("key"), str) or item.get("id") != "stage:" + item["key"] or item.get("included_in_stage"):
            continue
        number = _decimal_number(item.get("seconds"))
        valid = item.get("timing_recorded") is True and number is not None and number >= 0
        entry = {"index": index + 1, "path": [path, index], "id": item["id"], "key": item["key"],
                 "seconds_path": [path, index, "seconds"], "seconds": str(number) if valid else None,
                 "timing_recorded": item.get("timing_recorded"), "valid_recorded_seconds": valid}
        main.append(entry)
        if valid:
            values.append((number, entry))
    complete = bool(main) and len(values) == len(main)
    # Unary negation can round Decimal under the ambient context. Sort directly
    # with reverse=True, then preserve source order for tied recorded values.
    ranked = sorted(values, key=lambda pair: pair[0], reverse=True)
    top = ranked[:2] if complete else []
    top_sum = _decimal_statistics([number for number, _ in top])["sum"] if len(top) == 2 else None
    main_sum = _decimal_statistics([number for number, _ in values])["sum"] if complete else None
    remaining = _decimal_statistics([number for number, _ in ranked[2:]])["sum"] if complete and len(top) == 2 else None
    if complete and len(top) == 2 and len(ranked) == 2:
        remaining = "0"
    wall = _decimal_number(facts.get("total_seconds"))
    wall = wall if wall is not None and wall >= 0 else None
    wall_minus = _decimal_statistics([wall, Decimal(top_sum).copy_negate()])["sum"] if wall is not None and top_sum is not None else None
    return {"scope": "recorded_build_main_stages", "complete_recorded_main_seconds": complete,
            "main_stage_count": len(main), "missing_or_invalid_seconds_count": len(main) - len(values),
            "top_two": [entry for _, entry in top], "top_two_sum": top_sum,
            "main_sum": main_sum, "remaining_main_sum": remaining,
            "wall_seconds": str(wall) if wall is not None else None, "wall_seconds_path": ["total_seconds"],
            "wall_minus_top_two": wall_minus,
            "observed_main_seconds_subtotal": _decimal_statistics([number for number, _ in values])["sum"],
            "main_stages": main, "snapshot_status": facts.get("status"),
            "provenance": {"main_selector": "facts.kind=build; id exactly stage:<saved key>; no included_in_stage",
                           "stage_seconds": "jobs.diagnosis._core: stage_timings[key].elapsed_ms / 1000; active job uses run.timings(), otherwise last saved stage_timings payload",
                           "elapsed_ms": "jobs.service._JobRun.timings: phase_offset_ms + int(monotonic elapsed * 1000), truncating sub-millisecond fractions before division; no extra seconds rounding here",
                           "wall_seconds": "jobs.diagnosis._core: max(0, epoch(finished_at or current snapshot time) - epoch(started_at))",
                           "index_basis": "index is original saved stage-list position from 1; path integers start at 0; equal seconds preserve saved order"},
            "accounting_note": "main_sum与remaining_main_sum只加已明确标识的主阶段seconds，included_in_stage子段不重复加。缺失主阶段seconds时不推断完整排序或总和。wall_minus_top_two是独立时间口径的算术差，不等于其余主阶段合计，也不证明差额归因；started_at/ended_at不能重建seconds。覆盖、重叠、暂停及两种时钟的完整对应关系未在此证明；不把差异称为取整原因。运行中的值只是当前快照。"}


def stage_aggregates(stages):
    if stages is None:
        return {"source": "完整stage/steps记录未保存；不是本页统计", "total": None,
                "by_key": None, "by_category": None, "by_parent_stage": None}
    def stats(items):
        return {"count": len(items), "started_at": _time_bounds([item.get("started_at") for item in items]),
                "ended_at": _time_bounds([item.get("ended_at") for item in items])}
    def grouped(field):
        groups = {}
        for item in stages:
            groups.setdefault(_group_value(item.get(field)), []).append(item)
        return [{field: key, **stats(items)} for key, items in groups.items()]
    return {"source": "基于完整facts.stages（存在时）或facts.steps，不是本页；key/category用保存字段，父stage仅来自included_in_stage；不累计重叠阶段耗时",
            "total": len(stages), **stats(stages), "by_category": grouped("category"),
            "by_parent_stage": grouped("included_in_stage"), "by_key": grouped("key")}


def record_order(kind):
    return {
        "requests": "canonical按facts.model_requests保存序；其后追加diagnostic_detail和raw_exchange，各自按step,retry；不保证sent_at顺序",
        "events": "原事件按数据库seq；source_units保留原记录和结构顺序，不保证at顺序",
        "timeline": "原事件按数据库seq；source_units保留原记录和结构顺序，不保证at顺序",
        "stages": "按stage/steps保存顺序；不保证started_at顺序",
        "step": "选定步骤的原事件按seq，transcript/frame按保存结构；source_units保留结构顺序，不按时间排序",
        "parents": "按parent链由当前父回答向更早祖先；source_units保留结构顺序，不按时间字段排序",
        "frames": "按frame_id升序；不按时间排序",
        "catalog": "按固定数据源和可见目录返回顺序；表schema在列前、列按工具返回顺序；不按时间排序",
        "source": "按固定source_ids顺序；不按时间排序",
        "history": "历史条目按created_at或started_at降序、ID降序；所选详情保留其记录顺序，不保证事件时间顺序",
    }.get(kind, "按保存或目录返回顺序；未按时间排序")


def description_counts(rows):
    counts = {"human": 0, "automatic": 0, "unknown": 0, "absent": 0}
    for row in rows:
        metadata = row.get("knowledge_metadata") or {}
        source = metadata.get("description_source") if isinstance(metadata, dict) else None
        key = ("absent" if not str(row.get("desc") or "").strip() else
               "human" if source in {"admin_manual", "manual"} else
               "automatic" if source in {"llm", "auto", "profile_fallback"} else "unknown")
        counts[key] += 1
    return counts


def catalog_totals(sources):
    """Use the complete permitted metadata list, not a page or descriptions."""
    tables = [table for source in sources for table in source.visible_tables]
    def recorded(field):
        values = [getattr(table, field, None) for table in tables]
        known = [value for value in values if isinstance(value, int) and not isinstance(value, bool) and value >= 0]
        return (sum(known) if known or not tables else None), len(values) - len(known)
    rows, missing_rows = recorded("row_count")
    columns, missing_columns = recorded("columns")
    return {"scope": "current_visible_catalog", "scope_note": CATALOG_SCOPE_NOTICE,
            "table_count": len(tables), "total_recorded_rows": rows,
            "missing_row_count_tables": missing_rows, "total_columns": columns if missing_columns == 0 else None,
            "recorded_columns_subtotal": columns, "missing_column_count_tables": missing_columns,
            "source": "完整固定权限目录的scope.visible_tables元数据，不是本页；行数只加已记录值，缺失不当0，缺失表数单列；不是重新扫描数据库的实时总行数。列数有缺失时total_columns为null，已记录小计单列。"}


def _db(svc):
    return svc.db if hasattr(svc, "db") else svc.models.db


def _covers_recorded_policy(current, recorded):
    """Raw transcripts cannot be safely projected after table access is revoked."""
    current, recorded = current or {"mode": "all"}, recorded or {"mode": "all"}
    old_deny, new_deny = set(recorded.get("deny") or []), set(current.get("deny") or [])
    if recorded["mode"] == "all":
        return current["mode"] == "all" and new_deny.issubset(old_deny)
    old = set(recorded.get("allow") or []) - old_deny
    if current["mode"] == "all":
        return not old.intersection(new_deny)
    return old.issubset(set(current.get("allow") or []) - new_deny)


def bind_scope(svc, raw, run_id=None):
    if not isinstance(raw, dict) or not isinstance(raw.get("source_ids"), list):
        raise ValidationError("诊断需要由服务端提供固定范围")
    scope = {key: copy.deepcopy(raw[key]) for key in ("source_ids", "table_policy", "collection_policy", "owner_key", "diagnosis_id", "job_id") if key in raw}
    scope["source_ids"] = sorted(set(scope["source_ids"]))
    if not all(isinstance(sid, str) and sid for sid in scope["source_ids"]):
        raise ValidationError("source_ids 必须是固定数据源列表")
    policies = scope.get("table_policy")
    if not isinstance(policies, dict) or any(sid not in policies for sid in scope["source_ids"]):
        raise ValidationError("诊断范围必须包含每个数据源的表权限")
    parse_policies(policies)
    collection_policies = scope.get("collection_policy")
    if collection_policies is not None:
        if not isinstance(collection_policies, dict) or any(sid not in collection_policies for sid in scope["source_ids"]):
            raise ValidationError("诊断范围必须包含每个数据源的文档集合权限")
        parse_policies(collection_policies)
    db = _db(svc)
    if run_id:
        if raw.get("run_id", run_id) != run_id:
            raise ValidationError("诊断 run 范围不匹配")
        row = db.one("SELECT scope_json FROM runs WHERE id=?", (run_id,))
        if row is None:
            raise NotFound("run 不存在")
        original = loads(row["scope_json"], {})
        if set(original.get("source_ids") or []) != set(scope["source_ids"]):
            raise ValidationError("当前权限不能读取该回答的数据源")
        for sid in scope["source_ids"]:
            if not _covers_recorded_policy(policies[sid], (original.get("table_policy") or {}).get(sid)):
                raise ValidationError("当前表权限已缩小，不能读取包含原范围数据的诊断全文")
            if not _covers_recorded_policy((collection_policies or {}).get(sid), (original.get("collection_policy") or {}).get(sid)):
                raise ValidationError("当前文档集合权限已缩小，不能读取包含原范围数据的诊断全文")
        scope["run_id"] = run_id
    elif scope.get("job_id"):
        row = db.one("SELECT target_id FROM jobs WHERE id=?", (scope["job_id"],))
        if row is None:
            raise NotFound("构建任务不存在")
        if row["target_id"] not in scope["source_ids"]:
            raise ValidationError("构建不在固定数据源范围内")
    elif scope.get("diagnosis_id"):
        facts = get_facts(db, scope["diagnosis_id"])
        if facts.get("source_id") and facts["source_id"] not in scope["source_ids"]:
            raise ValidationError("测试不在固定数据源范围内")
    else:
        raise ValidationError("缺少诊断对象")
    return scope


def _load(svc, conversation_id, run_id=None):
    db = _db(svc)
    if run_id:
        row = db.one("SELECT record_json FROM diagnosis_model_requests WHERE id=? AND run_id=?", (conversation_id, run_id))
    else:
        row = db.one("SELECT record_json FROM admin_diagnosis_model_requests WHERE id=?", (conversation_id,))
    state = loads(row["record_json"], {}) if row else {}
    if state.get("kind") != "diagnosis_agent_conversation":
        raise NotFound("诊断对话不存在")
    return conversation_store.hydrate(db, state)


def _save(svc, state):
    conversation_store.save(_db(svc), state, clean)


def recover_on_start(svc):
    """Finish persisted conversations whose previous process cannot execute them."""
    db, recovered = _db(svc), 0
    message = "诊断服务重启，上次解释已中断，请重新生成解释或重新追问"
    for table in ("diagnosis_model_requests", "admin_diagnosis_model_requests"):
        for row in db.query(f"SELECT id,record_json FROM {table}"):
            state = loads(row["record_json"], {})
            if state.get("kind") != "diagnosis_agent_conversation" or state.get("status") != "running":
                continue
            task = _TASKS.get((id(db), row["id"]))
            if task is not None and not task.done():
                continue
            state = conversation_store.hydrate(db, state)
            state.setdefault(conversation_store.TRACKER, {})
            state.update(status="failed", error=message, restart_interrupted=True)
            progress = state.setdefault("progress", [])
            progress.append({"seq": len(progress) + 1, "kind": "finished", "message": message})
            _save(svc, state)
            recovered += 1
    return recovered


def _schedule_save(state):
    state[conversation_store.WRITER].request(state)


def snapshot(state):
    result = {key: copy.deepcopy(state[key]) for key in ("conversation_id", "status", "raw_text", "tool_calls", "records", "progress", "model_requests", "error")}
    result.update(classification="explain", suggestion=None, contradiction=None,
                  restart_interrupted=state.get("restart_interrupted", False),
                  reads=actual_reads(state),
                  evidence=result["records"], consulted_records=result["records"],
                  conversation={"id": state["conversation_id"], "turn": state["turn"], "status": state["status"]})
    return clean(result)


def _scoped_state(svc, conversation_id, run_id, scope):
    state = _load(svc, conversation_id, run_id)
    if state["scope"] != bind_scope(svc, scope, run_id):
        raise ValidationError("诊断会话范围不能改变")
    return state


def progress(svc, conversation_id, run_id=None, scope=None):
    state = _scoped_state(svc, conversation_id, run_id, scope)
    # Authorize against the persisted conversation as before, then read the
    # writer's published history: its progress may still be queued for saving.
    # Writer.request captures the mutable request on the event-loop thread;
    # sync route workers only copy that stable view, never the live task state.
    key = (id(_db(svc)), conversation_id)
    writer = _ACTIVE.get(key)
    return snapshot(writer.published if writer is not None else state)


def record_page(svc, conversation_id, record_id, run_id=None, offset=0, limit=PAGE_CHARS, scope=None):
    state = _scoped_state(svc, conversation_id, run_id, scope)
    value = state["record_data"].get(record_id)
    if value is None:
        raise NotFound("诊断记录不存在")
    return {"id": record_id, **page(value, offset, limit)}


KINDS = ["summary", "timeline", "step", "sql", "requests", "knowledge", "parents", "baseline", "catalog", "source", "events", "stages", "tables", "errors", "history", "frames"]
RECORD_LABELS = {"summary": "诊断概况", "timeline": "执行时间线", "step": "完整步骤记录", "sql": "SQL执行记录",
                 "requests": "模型请求", "knowledge": "已交付知识", "parents": "澄清前记录", "baseline": "通常耗时",
                 "catalog": "可查询表目录", "source": "数据源设置", "events": "执行事件", "stages": "构建阶段",
                 "tables": "构建表记录", "errors": "错误记录", "history": "历史对比", "frames": "已保存查询结果"}


def record_label(kind, step=None):
    if kind == "step" and step is not None:
        return f"第{step}步完整记录"
    return RECORD_LABELS.get(kind, "诊断记录")


TOOLS = [
    {"type": "function", "function": {"name": "record_statistics", "description": "统计当前固定范围内Records.value返回的完整保存记录视图（可能含派生或默认字段），数量、字段类型、数值范围、字符串长度和原始顺序须用本工具程序结果，不目测分页或模型文字。record_path选择视图中的人口，field_path在每项内取字段；missing/null只描述该视图，不能逆推数据库原JSON缺失。catalog在本工具是Records.value的当前已保存source设置视图，不是read_record(catalog)的可见表/列目录，表/列总量读取summary.counts.catalog；source也只是当前已保存设置，不是历史快照。filters按保存JSON严格等值筛选，null不等于缺失，bool不当数值。输出原列表index从1开始且筛选不重编号；路径整数从0开始。offset/limit仅分页顺序输出，不缩小统计人口；长统计按char_offset或read_tool_result续读。requests原列表包括canonical和debug镜像，需按record_kind等筛选，列表项数不是物理请求数。支持原run frames；不支持以诊断record_id统计本轮新SQL工具结果。与原工具共用调用预算。", "parameters": {
        "type": "object", "properties": {"kind": {"type": "string", "enum": KINDS}, "step": {"type": "integer"},
        "history_index": {"type": "integer", "minimum": 0}, "history_kind": {"type": "string", "enum": ["summary", "events", "requests", "stages", "tables", "errors"]},
        "frame_id": {"type": "string"},
        "record_path": {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "integer", "minimum": 0}]}},
        "field_path": {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "integer", "minimum": 0}]}},
        "filters": {"type": "array", "items": {"type": "object", "properties": {
            "path": {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "integer", "minimum": 0}]}}, "equals": {}},
            "required": ["path", "equals"], "additionalProperties": False}},
        "key_fields": {"type": "array", "items": {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "integer", "minimum": 0}]}}},
        "offset": {"type": "integer", "minimum": 0}, "limit": {"type": "integer", "minimum": 1, "maximum": PAGE_ITEMS},
        "char_offset": {"type": "integer", "minimum": 0}, "char_limit": {"type": "integer", "minimum": 1, "maximum": PAGE_CHARS}},
        "required": ["kind"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "read_tool_result", "description": "继续读取本诊断会话已保存的任意工具结果，包括长SQL结果、算式错误和记录片段。使用原结果的record_id与next_char_offset；共享SQL完整结果按正文next_args/field_readers原样续读（saved_result_id、offset/limit或field/text_offset）。不会重新执行SQL。后续记录条目仍按原read_record的next_offset读取。", "parameters": {
        "type": "object", "properties": {"record_id": {"type": "string"}, "char_offset": {"type": "integer", "minimum": 0},
        "char_limit": {"type": "integer", "minimum": 1, "maximum": PAGE_CHARS}, "saved_result_id": {"type": "string"},
        "offset": {"type": "integer", "minimum": 0}, "limit": {"type": "integer", "minimum": 1, "maximum": 200},
        "field": {"type": "string"}, "text_offset": {"type": "integer", "minimum": 0}}, "required": ["record_id"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "read_record", "description": "读取当前诊断对象的真实记录。offset/limit为条目分页；char_offset/char_limit读取长记录全文。不得从缺失记录推断成功。", "parameters": {
        "type": "object", "properties": {"kind": {"type": "string", "enum": KINDS}, "step": {"type": "integer"},
        "table": {"type": "string", "description": "catalog可按表读取列名、类型、描述；仍受固定表权限过滤"},
        "source_id": {"type": "string", "description": "仅可选择固定scope中的数据源"},
        "frame_id": {"type": "string", "description": "frames中已保存结果的ID；仅可读当前run的结果，字符分页可取回全部已存行"},
        "history_index": {"type": "integer", "minimum": 0, "description": "history列表返回的序号；仅选择同源同类型的既往构建或测试"},
        "history_kind": {"type": "string", "enum": ["summary", "events", "requests", "stages", "tables", "errors"]},
        "offset": {"type": "integer", "minimum": 0}, "limit": {"type": "integer", "minimum": 1, "maximum": PAGE_ITEMS},
        "char_offset": {"type": "integer", "minimum": 0}, "char_limit": {"type": "integer", "minimum": 1, "maximum": PAGE_CHARS}}, "required": ["kind"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "query_readonly", "description": "在本次固定权限范围执行只读SQL；沿用回答的SQL守卫、表权限、超时及行数/字节上限。", "parameters": {
        "type": "object", "properties": {"source_id": {"type": "string"}, "sql": {"type": "string"}}, "required": ["source_id", "sql"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "calculate", "description": "计算普通十进制算式，支持+ - × ÷（也可用* /）、括号及sum/diff/ratio/percent/average/round函数；不支持其他名字或代码。涉及多于两个数或大数的sum/difference/ratio/percentage（求和、差、比率、百分比）必须使用本工具，百分比可用除法后乘100。输入用Decimal精确解析，有限十进制结果精确；循环小数返回50位有效数字并标记近似，round按四舍六入五成双舍入。与读取/只读SQL共用45次工具预算，结果沿诊断工具记录保存可引用。", "parameters": {
        "type": "object", "properties": {"expression": {"type": "string", "maxLength": CALCULATOR_CHARS,
                                                         "description": "普通算式，例如(123456789012345678901234567890 + 0.1) / 10；嵌套最多64层"}},
        "required": ["expression"], "additionalProperties": False}}},
]


class Records:
    def __init__(self, svc, scope):
        self.svc, self.scope, self.db = svc, scope, _db(svc)
        self._facts = None
        self._catalog_counts = None

    def result_namespace(self, *, legacy=False):
        if self.scope.get("run_id"):
            run = self._run()
            stored = loads(run["scope_json"], {})
            return (stored.get("owner", self.scope.get("owner_key", "")),
                    stored.get("tool_result_run_id", "" if legacy else self.scope["run_id"]))
        return self.scope.get("owner_key", ""), "diagnosis:" + str(self.scope.get("diagnosis_id") or self.scope.get("job_id"))

    def result_directory(self):
        runs = self.svc if self.scope.get("run_id") else self.svc.runs
        data_dir = getattr(runs.settings, "data_dir", None)
        return Path(data_dir) / "tool-results" if data_dir is not None else None

    async def saved_result(self, value, args):
        """Only reopen a native ID actually exposed in this diagnosis record."""
        wanted = args.get("saved_result_id")
        def find(item):
            if isinstance(item, dict):
                if item.get("saved_result_id") == wanted and "source_ids" in item and "status" in item:
                    return item
                return next((found for child in item.values() if (found := find(child)) is not None), None)
            if isinstance(item, list):
                return next((found for child in item if (found := find(child)) is not None), None)
            return None
        saved = find(value)
        if saved is None or not set(saved["source_ids"]).issubset(self.scope["source_ids"]):
            raise NotFound("本记录没有这条已保存工具结果")
        runs = self.svc if self.scope.get("run_id") else self.svc.runs
        active = await save_in_pool(runs.models.active_embedding)
        if active is None:
            raise ValidationError("没有活动知识库模型")
        bound = await asyncio.to_thread(runs._open_scope, saved["source_ids"], active.dimension,
                                        parse_policies(self.scope["table_policy"]))
        from .runs.tool_results import PAGE_PREFIX, ToolResultPages
        owner, namespace = await save_in_pool(self.result_namespace, legacy=saved.get("legacy_namespace", False))
        pages = ToolResultPages(bound, owner, self.result_directory(), run_id=namespace)
        pages.restore([{"content": PAGE_PREFIX + dumps({"result_id": wanted})}])
        try:
            params = {key: args[key] for key in ("offset", "limit", "field", "text_offset") if key in args}
            text = await asyncio.to_thread(pages.read, wanted, **params)
            result = saved_result_page(text, saved["source_ids"])
            if saved.get("legacy_namespace"):
                result["legacy_namespace"] = True
            return {"saved_result": result}
        finally:
            bound.dispose()

    def facts(self):
        if self._facts is None:
            if self.scope.get("run_id"):
                self._facts = self.svc.diagnosis(self.scope["run_id"])
            elif self.scope.get("job_id"):
                self._facts = self.svc.jobs.diagnosis(self.scope["job_id"])
            else:
                self._facts = get_facts(self.db, self.scope["diagnosis_id"])
        return self._facts

    def _run(self):
        return self.db.one("SELECT * FROM runs WHERE id=?", (self.scope["run_id"],))

    def _events(self):
        if self.scope.get("run_id"):
            return [{"seq": row["seq"], "at": row["at"], "type": row["type"], "payload": loads(row["payload_json"], {})}
                    for row in self.db.query("SELECT * FROM run_events WHERE run_id=? ORDER BY seq", (self.scope["run_id"],))]
        return self.facts().get("events", [])

    def _history(self):
        if self.scope.get("job_id"):
            current = self.db.one("SELECT * FROM jobs WHERE id=?", (self.scope["job_id"],))
            return [dict(row) for row in self.db.query(
                "SELECT id,kind,target_id,status,phase,created_at,started_at,finished_at,error FROM jobs WHERE kind=? AND target_id=? AND id<>? AND created_at<? ORDER BY created_at DESC,id DESC",
                (current["kind"], current["target_id"], current["id"], current["created_at"]))]
        current = self.db.one("SELECT * FROM admin_diagnoses WHERE id=?", (self.scope["diagnosis_id"],))
        return [dict(row) for row in self.db.query(
            "SELECT id,kind,subject_id,source_id,started_at,ended_at FROM admin_diagnoses WHERE kind=? AND source_id IS ? AND subject_id IS ? AND id<>? AND started_at<? ORDER BY started_at DESC,id DESC",
            (current["kind"], current["source_id"], current["subject_id"], current["id"], current["started_at"]))]

    def _frames(self, frame_id=None, include_rows=True):
        if not self.scope.get("run_id"):
            return []
        rows = self.db.query("SELECT * FROM frames WHERE run_id=? ORDER BY frame_id", (self.scope["run_id"],))
        return [{"frame_id": row["frame_id"], "source_id": row["source_id"], "sql": row["sql"],
                 "columns": loads(row["columns_json"], []), "row_count": row["row_count"], "elapsed_ms": row["elapsed_ms"],
                 "stored_rows": len(loads(row["rows_json"], [])), "truncated": bool(row["truncated"]),
                 **({"rows": loads(row["rows_json"], [])} if include_rows else {})}
                for row in rows if frame_id is None or row["frame_id"] == frame_id]

    def value(self, kind, step=None, *, history_index=None, history_kind="summary", frame_id=None):
        facts = self.facts()
        if kind == "summary":
            result = {key: value for key, value in facts.items() if key not in {"steps", "sql", "knowledge", "model_requests", "events", "tables", "stages"}}
            sql = facts.get("sql")
            result["counts"] = {"models": request_counts(facts.get("model_requests")),
                                "sql": {"total": len(sql), "failed": sum(bool(item.get("error") or item.get("status") in {"failed", "error"}) and not (item.get("rejected") or item.get("status") == "rejected") for item in sql),
                                        "rejected": sum(bool(item.get("rejected") or item.get("status") == "rejected") for item in sql),
                                        "status_unknown": sum("error" not in item and "status" not in item and not item.get("rejected") for item in sql),
                                        "note": "facts.sql 中的已记录调用；failed不包含rejected；0次已记录失败不证明所有请求成功"} if isinstance(sql, list) else {"total": None, "failed": None, "rejected": None, "status_unknown": None}}
            events = self.value("events")
            aggregates = {"requests": request_aggregates(facts.get("model_requests")),
                          "events": event_aggregates(events),
                          "stages": stage_aggregates(facts.get("stages", facts.get("steps")))}
            timing = timing_accounting(facts)
            if timing is not None:
                aggregates = {"timing_accounting": timing, **aggregates}
            # Full-population statistics precede potentially huge saved errors.
            counts = result.pop("counts")
            basic = {key: result.pop(key) for key in ("status", "total_seconds", "started_at", "ended_at", "cause", "run_id", "job_id", "id")
                     if key in result and isinstance(result[key], (str, int, float, bool, type(None))) and len(str(result[key])) <= 400}
            index = {"recorded_step_index": recorded_step_index(facts, events)} if self.scope.get("run_id") else {}
            if index:
                return {"counts": counts, **index, **basic, "aggregates": aggregates, **result}
            return {**basic, "aggregates": aggregates, "counts": counts, **index, **result}
        if kind in {"timeline", "events"}:
            if self.scope.get("job_id"):
                return [{"seq": row["seq"], "at": row["at"], "level": row["level"], "phase": row["phase"],
                         "message": row["message"], "payload": loads(row["payload_json"], {})}
                        for row in self.db.query("SELECT * FROM job_events WHERE job_id=? ORDER BY seq", (self.scope["job_id"],))]
            return self._events()
        if kind == "step":
            if self.scope.get("run_id"):
                row = self._run()
                transcript = loads(row["transcript_json"], [])
                events, selected, active = self._events(), [], None
                for event in events:
                    if event["type"] == "step.start":
                        active = event["payload"].get("step")
                    if step is None or active == step:
                        selected.append(event)
                # Transcript indices are explicit and separate from recorded step numbers.
                # One assistant turn plus following tools is one recorded model turn.
                turns, current = [], None
                for message in transcript:
                    if message.get("role") == "assistant":
                        current = {"model_turn": len(turns) + 1, "messages": []}
                        turns.append(current)
                    if current is not None:
                        current["messages"].append(message)
                frame_ids = {event["payload"].get("frame_id") for event in selected if event["type"] == "tool.result"}
                return {"step": step, "events": selected, "transcript_turns": [item for item in turns if step is None or item["model_turn"] == step],
                        "frames": [frame for frame in self._frames(include_rows=False) if frame["frame_id"] in frame_ids],
                        "transcript_recorded": bool(transcript)}
            return [item for item in facts.get("steps", []) if step is None or item.get("step", item.get("key")) == step]
        if kind == "sql":
            items = copy.deepcopy(facts.get("sql", []))
            if self.scope.get("run_id"):
                frames = self.db.query("SELECT * FROM frames WHERE run_id=?", (self.scope["run_id"],))
                for item in items:
                    item["status"] = "rejected" if item.get("rejected") else "failed" if item.get("error") else "recorded"
                    frame = next((f for f in frames if f["frame_id"] == item.get("frame_id") or f["sql"] == item.get("text")), None)
                    if frame:
                        item.update(columns=loads(frame["columns_json"], []), preview=loads(frame["rows_json"], [])[:20],
                                    row_count=frame["row_count"], elapsed_ms=frame["elapsed_ms"], truncated=bool(frame["truncated"]))
            return items
        if kind == "requests":
            items = [{"record_kind": "canonical_request", **copy.deepcopy(item)} for item in facts.get("model_requests") or []]
            if self.scope.get("run_id"):
                for row in self.db.query("SELECT step,retry,created_at,record_json FROM model_diagnostics WHERE run_id=? ORDER BY step,retry", (self.scope["run_id"],)):
                    items.append({"record_kind": "diagnostic_detail", "count_as_request": False, "step": row["step"], "retry": row["retry"], "record": loads(row["record_json"], {})})
                for row in self.db.query("SELECT step,retry,request_body,response_status,response_text FROM model_raw WHERE run_id=? ORDER BY step,retry", (self.scope["run_id"],)):
                    items.append({"record_kind": "raw_exchange", "count_as_request": False, "step": row["step"], "retry": row["retry"], "request_body": clean(row["request_body"]), "response_status": row["response_status"], "response_text": row["response_text"]})
            return items
        if kind == "parents":
            if not self.scope.get("run_id"):
                return []
            row, seen, chain = self._run(), set(), []
            while row["parent_run_id"] and row["parent_run_id"] not in seen:
                parent = row["parent_run_id"]
                seen.add(parent)
                row = self.db.one("SELECT * FROM runs WHERE id=?", (parent,))
                if row is None:
                    chain.append({"id": parent, "not_recorded": True})
                    break
                parent_scope = loads(row["scope_json"], {})
                parent_ids = parent_scope.get("source_ids") or []
                if (not set(parent_ids).issubset(self.scope["source_ids"])
                        or any(not _covers_recorded_policy(self.scope["table_policy"][sid], (parent_scope.get("table_policy") or {}).get(sid)) for sid in parent_ids)
                        or any(not _covers_recorded_policy((self.scope.get("collection_policy") or {}).get(sid), (parent_scope.get("collection_policy") or {}).get(sid)) for sid in parent_ids)):
                    chain.append({"id": parent, "permission_denied": True})
                    break
                chain.append({"id": parent, "question": row["question"], "status": row["status"], "clarification": loads(row["clarification_json"], None),
                              "transcript": loads(row["transcript_json"], []), "elapsed_ms": row["elapsed_ms"]})
            return chain
        if kind in {"baseline", "history"}:
            if not self.scope.get("run_id"):
                if kind == "baseline":
                    return {"baseline": facts.get("baseline"), "source_baseline": facts.get("source_baseline")}
                history = self._history()
                if history_index is None:
                    return [{"history_index": index, **item} for index, item in enumerate(history)]
                if not isinstance(history_index, int) or not 0 <= history_index < len(history):
                    raise ValidationError("历史序号不在当前范围内")
                selected = history[history_index]
                prior = (self.svc.jobs.diagnosis(selected["id"]) if self.scope.get("job_id") else get_facts(self.db, selected["id"]))
                if history_kind == "events" and self.scope.get("job_id"):
                    value = [{"seq": row["seq"], "at": row["at"], "level": row["level"], "phase": row["phase"],
                              "message": row["message"], "payload": loads(row["payload_json"], {})}
                             for row in self.db.query("SELECT * FROM job_events WHERE job_id=? ORDER BY seq", (selected["id"],))]
                elif history_kind == "summary":
                    value = {key: value for key, value in prior.items() if key not in {"events", "model_requests", "steps", "tables"}}
                elif history_kind in {"events", "requests", "stages", "tables", "errors"}:
                    value = (prior.get("model_requests", []) if history_kind == "requests" else prior.get("steps", []) if history_kind == "stages"
                             else {"error": prior.get("error"), "error_details": prior.get("error_details")} if history_kind == "errors" else prior.get(history_kind, []))
                else:
                    raise ValidationError("未知历史记录类型")
                return {"history_index": history_index, "subject": selected, "kind": history_kind, "data": value}
            current = self._run()
            samples = []
            # 先取出列表再排序：Cython 3.3 编译 sorted(a or b) 会崩溃（EarlyReplaceBuiltinCalls）
            current_sources = loads(current["scope_json"], {}).get("source_ids") or []
            current_sources = sorted(current_sources)
            for row in self.db.query("SELECT id,scope_json,elapsed_ms,served_model,chat_model_id FROM runs WHERE status='done' AND id<>? AND created_at<? AND chat_model_id=? AND elapsed_ms IS NOT NULL ORDER BY created_at DESC LIMIT 200", (current["id"], current["created_at"], current["chat_model_id"])):
                row_sources = loads(row["scope_json"], {}).get("source_ids") or []
                if sorted(row_sources) == current_sources and row["served_model"] == current["served_model"]:
                    samples.append({"run_id": row["id"], "elapsed_ms": row["elapsed_ms"], "model": row["served_model"]})
            return {"matching": "same source set, configured model and served model; completed earlier", "sample_size": len(samples),
                    "median_seconds": median(s["elapsed_ms"] for s in samples) / 1000 if samples else None}
        if kind == "frames":
            return self._frames(frame_id)
        if kind in {"source", "catalog"}:
            return [{"id": sid, "source": {key: value for key, value in self.svc.catalog.get_source(sid).items()
                                          if key in {"id", "name", "kind", "status", "active_version", "table_count", "queryable"}},
                     **({"settings": self.svc.catalog.source_detail(sid)} if kind == "source" and not self.scope.get("run_id") else {}), "table_policy": self.scope["table_policy"][sid]}
                    for sid in self.scope["source_ids"]]
        if kind == "errors":
            return {"error": facts.get("error"), "actions": facts.get("actions"),
                    "requests": [item for item in facts.get("model_requests") or [] if item.get("error")],
                    "steps": [item for item in facts.get("steps", []) if item.get("error") or item.get("status") in {"failed", "error"}]}
        if kind in {"knowledge", "stages", "tables"}:
            return facts.get(kind, facts.get("steps", []) if kind == "stages" else [])
        raise ValidationError("未知记录类型")

    async def sql(self, source_id, sql):
        if source_id not in self.scope["source_ids"]:
            raise ValidationError("SQL 数据源不在固定范围内")
        runs = self.svc if self.scope.get("run_id") else self.svc.runs
        from .runs.tools import ToolRunner
        active = await save_in_pool(runs.models.active_embedding)
        if active is None:
            raise ValidationError("没有活动知识库模型")
        scope = await asyncio.to_thread(runs._open_scope, [source_id], active.dimension, parse_policies(self.scope["table_policy"]))
        owner, namespace = await save_in_pool(self.result_namespace)
        runner = ToolRunner(scope, lambda _: (_ for _ in ()).throw(RuntimeError("诊断SQL不调用embedding")),
                            model_rows=runs.settings.model_rows, frame_max_rows=runs.settings.frame_max_rows,
                            frame_max_bytes=runs.settings.frame_max_bytes, owner=owner, proposals=False,
                            tool_result_directory=self.result_directory(), tool_result_run_id=namespace)
        try:
            outcome = await runner.call("run_sql", {"db_id": source_id, "sql": sql})
            await runner.complete_sql_results()
            from .runs.tool_results import PAGE_PREFIX
            saved = {}
            if outcome.text.startswith(PAGE_PREFIX):
                result_id = json.loads(outcome.text.split("\n", 1)[0][len(PAGE_PREFIX):])["result_id"]
                saved["saved_result"] = saved_result_page(await runner.threads.run(runner.result_pages.read, result_id), [source_id])
            return {**saved, "ok": outcome.ok, "error": outcome.error, "result": outcome.result,
                    "text": await original_tool_text(runner, outcome.text)}
        finally:
            await runner.threads.drain()
            runner.close()
            scope.dispose()

    async def catalog_counts(self):
        return await save_in_pool(self._read_catalog_counts)

    def _read_catalog_counts(self):
        if self._catalog_counts is not None:
            return self._catalog_counts
        runs = self.svc if self.scope.get("run_id") else self.svc.runs
        active = runs.models.active_embedding()
        if active is None:
            return {"tables": None, "columns": None, "human_descriptions": None,
                    "table_count": None, "total_recorded_rows": None, "missing_row_count_tables": None,
                    "total_columns": None, "reason": "没有活动知识库模型"}
        scope = runs._open_scope(self.scope["source_ids"], active.dimension, parse_policies(self.scope["table_policy"]))
        try:
            from .hb.projected_rows import source_rows
            from .hb.main_runtime import relation_id
            table_rows, column_rows = [], []
            for source in scope.sources:
                keys = {relation_id(table) for table in source.visible_tables}
                if not keys:
                    continue
                table_rows.extend(source_rows(source.ws, source.ws.entities.Table, source.id,
                                  ["name", "desc", "knowledge_metadata"], members={"name": keys}))
                column_rows.extend(source_rows(source.ws, source.ws.entities.Column, source.id,
                                   ["name", "desc", "knowledge_metadata"], members={"table_name": keys}))
            tables, columns = description_counts(table_rows), description_counts(column_rows)
            self._catalog_counts = {**catalog_totals(scope.sources), "source_ids": list(self.scope["source_ids"]),
                                    "tables": len(table_rows), "columns": len(column_rows),
                                    "descriptions": {"tables": tables, "columns": columns},
                                    "human_descriptions": tables["human"] + columns["human"],
                                    "human_count_complete": tables["unknown"] + columns["unknown"] == 0,
                                    "note": "当前固定表权限内的已保存目录；人工仅认持久description_source=admin_manual/manual；自动为llm/auto/profile_fallback；其余有描述但来源不明记unknown。human为已知人工数，不代表unknown都非人工。"}
            return self._catalog_counts
        finally:
            scope.dispose()

    async def full_step_results(self, value):
        """Resolve saved main-answer page pointers through p305's scope checks."""
        from .runs.tool_results import PAGE_PREFIX, ToolResultPages
        def has_pointer(item):
            if isinstance(item, str):
                return item.startswith(PAGE_PREFIX)
            if isinstance(item, dict):
                return any(has_pointer(child) for child in item.values())
            return isinstance(item, list) and any(has_pointer(child) for child in item)
        if not has_pointer(value):
            return value
        active = await save_in_pool(self.svc.models.active_embedding)
        if active is None:
            return {"saved_step": value, "original_results_unavailable": "没有活动知识库模型，无法恢复原工具范围"}
        bound = await asyncio.to_thread(self.svc._open_scope, self.scope["source_ids"], active.dimension,
                                        parse_policies(self.scope["table_policy"]))
        run = await save_in_pool(self._run)
        owner = loads(run["scope_json"], {}).get("owner", self.scope.get("owner_key", ""))
        _, namespace = await save_in_pool(self.result_namespace, legacy=True)
        pages = ToolResultPages(bound, owner, self.svc.settings.data_dir / "tool-results", run_id=namespace)
        # Only page IDs actually exposed in this authorized run can be loaded.
        pages.restore(loads(run["transcript_json"], []))
        async def read(name, args):
            return SimpleNamespace(text=await save_in_pool(pages.read, **args))
        async def expand(item):
            if isinstance(item, str) and item.startswith(PAGE_PREFIX):
                try:
                    first = await save_in_pool(pages.read, json.loads(item.split("\n", 1)[0][len(PAGE_PREFIX):])["result_id"])
                    if not first.startswith(PAGE_PREFIX):
                        raise ValidationError("原工具结果不在本次回答或当前权限/版本范围内")
                    saved = saved_result_page(first, self.scope["source_ids"])
                    saved["legacy_namespace"] = True
                    return {"saved_result": saved, "saved_page": item,
                            "original_tool_text": await original_tool_text(SimpleNamespace(call=read), first)}
                except (ValueError, KeyError, ValidationError) as exc:
                    return {"saved_page": item, "original_results_unavailable": redact(str(exc))}
            if isinstance(item, dict):
                return {key: await expand(child) for key, child in item.items()}
            if isinstance(item, list):
                return [await expand(child) for child in item]
            return item
        try:
            return await expand(value)
        finally:
            bound.dispose()

    async def call(self, name, args):
        allowed = ({"kind", "step", "table", "source_id", "frame_id", "history_index", "history_kind", "offset", "limit", "char_offset", "char_limit"}
                   if name == "read_record" else {"kind", "step", "frame_id", "history_index", "history_kind", "record_path", "field_path", "filters", "key_fields", "offset", "limit", "char_offset", "char_limit"}
                   if name == "record_statistics" else {"expression"} if name == "calculate" else {"source_id", "sql"})
        if name not in {"read_record", "query_readonly", "calculate", "record_statistics"}:
            raise ValidationError(format_issues([{"loc": ("function", "name"), "type": "literal_error",
                "msg": "不支持的诊断工具", "input": name,
                "ctx": {"expected": ["read_record", "query_readonly", "calculate", "record_statistics"]}}]))
        if not isinstance(args, dict):
            raise ValidationError(format_issues([{"loc": ("arguments",), "type": "dict_type",
                "msg": "诊断工具参数必须是对象", "input": args}]))
        if "__parse_error__" in args:
            raise ValidationError(str(args["__parse_error__"]))
        if set(args) - allowed:
            raise ValidationError("不支持的诊断工具参数；允许字段：" + ", ".join(sorted(allowed)) + "。\n" +
                format_issues([{"loc": (key,), "type": "extra_forbidden", "msg": "不支持的参数",
                                "input": args[key]} for key in sorted(set(args) - allowed)]))
        if name == "calculate":
            return calculate_decimal(args.get("expression"))
        if name == "query_readonly":
            return await self.sql(**args)
        kind = args.get("kind")
        if kind not in KINDS:
            raise ValidationError(format_issues([{"loc": ("kind",), "type": "literal_error",
                "msg": "未知记录类型", "input": kind, "ctx": {"expected": KINDS}}]))
        if name == "record_statistics":
            return await save_in_pool(lambda: record_statistics(self.value(kind, args.get("step"), history_index=args.get("history_index"),
                                               history_kind=args.get("history_kind", "summary"), frame_id=args.get("frame_id")), args))
        if args.get("source_id") is not None and args["source_id"] not in self.scope["source_ids"]:
            raise ValidationError("数据源不在固定范围内")
        catalog_aggregate = None
        if kind == "catalog" and self.scope["source_ids"]:
            runs = self.svc if self.scope.get("run_id") else self.svc.runs
            active = await save_in_pool(runs.models.active_embedding)
            if active is None:
                raise ValidationError("没有活动知识库模型")
            source_ids = [args["source_id"]] if args.get("source_id") else self.scope["source_ids"]
            scope = await asyncio.to_thread(runs._open_scope, source_ids, active.dimension, parse_policies(self.scope["table_policy"]))
            try:
                catalog_aggregate = {**catalog_totals(scope.sources), "source_ids": list(source_ids),
                                     "scope_note": "统计当前选定数据源的完整可见目录；source_id筛选会限制统计范围；表详情页仍是该选定scope总计，不是单表总计。"}
                if args.get("table"):
                    from .runs.tools import ToolRunner
                    runner = ToolRunner(scope, lambda _: (_ for _ in ()).throw(RuntimeError("目录读取不调用embedding")),
                                        model_rows=runs.settings.model_rows, frame_max_rows=runs.settings.frame_max_rows,
                                        frame_max_bytes=runs.settings.frame_max_bytes, owner=self.scope.get("owner_key", ""), proposals=False)
                    try:
                        targets = scope.find_table(args["table"])
                        if len(targets) != 1:
                            raise ValidationError("表不在当前权限内或名称不唯一")
                        source, table = targets[0]
                        outcome = await runner.call("get_tab_info", {"db_id": source.id, "table_name": source.relation_name(table)})
                        value = {"ok": outcome.ok, "error": outcome.error, "source_id": source.id, "table": source.relation_name(table), "schema": outcome.result}
                    finally:
                        await runner.threads.drain()
                        runner.close()
                else:
                    value = [{"source_id": source.id, "source_name": source.name, "table": source.relation_name(table),
                              "column_count": table.columns, "row_count": table.row_count}
                             for source in scope.sources for table in source.visible_tables]
            finally:
                scope.dispose()
        else:
            value = await save_in_pool(lambda: clean(self.value(kind, args.get("step"), history_index=args.get("history_index"), history_kind=args.get("history_kind", "summary"), frame_id=args.get("frame_id"))))
            if kind == "step" and self.scope.get("run_id"):
                value = await self.full_step_results(value)
        if kind == "summary":
            try:
                value["counts"]["catalog"] = await self.catalog_counts()
            except Exception as exc:
                value["counts"]["catalog"] = {"tables": None, "columns": None, "human_descriptions": None,
                                              "table_count": None, "total_recorded_rows": None, "missing_row_count_tables": None,
                                              "total_columns": None,
                                              "reason": redact(str(exc)), "status": "unavailable"}
            # The short complete counts, including catalog totals, must be
            # visible before potentially very large phase/stage group arrays.
            index = {"recorded_step_index": value["recorded_step_index"]} if "recorded_step_index" in value else {}
            value = {"counts": value["counts"], **index,
                     **{key: item for key, item in value.items() if key not in {"counts", "recorded_step_index"}}}
        if kind == "catalog" and isinstance(value, dict) and isinstance(value.get("schema"), dict) and isinstance(value["schema"].get("columns"), list):
            schema = value["schema"]
            # A table description can itself be arbitrarily long. Give it a
            # real item identity before the column items so the same offsets
            # can retrieve its full text without enlarging the status header.
            table_item = {"record_kind": "table_schema", **{key: item for key, item in value.items() if key != "schema"},
                          "schema": {key: item for key, item in schema.items() if key != "columns"}}
            value = item_page([table_item, *schema["columns"]], args, item_path="schema.parts")
        aggregate = None
        if max(0, int(args.get("offset", 0))) == 0:
            if kind == "requests":
                aggregate = request_aggregates(self.facts().get("model_requests"))
            elif kind in {"events", "timeline"}:
                aggregate = event_aggregates(value)
                if kind == "timeline" and self.scope.get("run_id"):
                    aggregate = {"recorded_step_index": recorded_step_index(self.facts(), value), **aggregate}
            elif kind == "stages":
                aggregate = stage_aggregates(value)
                timing = timing_accounting(self.facts())
                if timing is not None:
                    aggregate = {"timing_accounting": timing, **aggregate}
            elif kind == "catalog":
                aggregate = catalog_aggregate if catalog_aggregate is not None else catalog_totals([])
        if kind in {"events", "timeline"} and isinstance(value, list):
            # Keep the complete raw list for the model's single unit paginator;
            # aggregate context is not fed through source_units as event data.
            ordering = record_order(kind) if self.scope.get("run_id") or self.scope.get("job_id") else "按facts.events保存顺序；source_units保留结构顺序，不保证at顺序"
            value = {"record_items": value, "record_order": ordering}
        if isinstance(value, list) and kind not in {"step", "parents", "events", "timeline"}:
            value = item_page(value, args)
        if kind == "requests":
            value["request_counts"] = request_counts(self.facts().get("model_requests"))
            value["record_count_note"] = "total是可读取记录数；canonical_request、diagnostic_detail与raw_exchange可能描述同次请求，后两者不增加API请求计数。"
        if aggregate is not None:
            value["aggregate_context"] = aggregate
        return value


def _limit_notice(state, used):
    if not state.get("limit_final_requested"):
        return ""
    counts = {}
    for read in state.get("reads", []):
        if read.get("turn") == state["turn"]:
            counts[read["tool"]] = counts.get(read["tool"], 0) + 1
    tools = "、".join(f"{name} {count} 次" for name, count in counts.items())
    return (f"\n\n调查范围说明：本轮已执行 {used} 次工具调用（{tools}）。达到调查上限，"
            "后续调查尚未完成；以上解释只根据已读取的记录。可以继续追问以核对剩余问题。")


def _investigation_text(state):
    """Expose actual delivered evidence only after answer recovery is exhausted."""
    start = state.get("turn_message_start", 0)
    read_ids = {read["record_id"] for read in state.get("reads", []) if read.get("turn") == state["turn"]}
    call_ids = {call["id"] for call in state.get("tool_calls", []) if call["record_id"] in read_ids}
    delivered = [message for message in state["messages"][start:]
                 if message.get("role") == "tool" and message.get("tool_call_id") in call_ids]
    header = "未能生成最终解释。以下是本轮已经实际读取的工具记录，尚未形成诊断结论。"
    if not delivered:
        return header + "本轮尚未读取工具记录。"
    return header + "\n\n" + "\n\n".join(
        f"工具记录 {index}：\n```json\n{clean(message.get('content', ''))}\n```"
        for index, message in enumerate(delivered, 1))


async def _execute(svc, state):
    from .runs.diagnosis_explanation import diagnosis_client, explanation_error
    from .runs.loop import MODEL_RETRIES, MODEL_RETRY_MAX_WAIT_S
    from .knowledge.profile_requests import retry_delay
    from .llm.fallback import FallbackStepRetry
    records = Records(svc, state["scope"])
    def emit(kind, message, **extra):
        state["progress"].append({"seq": len(state["progress"]) + 1, "kind": kind, "message": message, **extra})
        _schedule_save(state)
    owner_loop = asyncio.get_running_loop()
    fallback_notification_failed = False
    def model_fallback(event):
        nonlocal fallback_notification_failed
        async def notify():
            emit("model_fallback", "正在改用已配置备用模型继续诊断", fallback=event)
        try:
            try:
                current_loop = asyncio.get_running_loop()
            except RuntimeError:
                current_loop = None
            if current_loop is owner_loop:
                emit("model_fallback", "正在改用已配置备用模型继续诊断", fallback=event)
            else:
                # Selection can perform DB work in the save pool. Its notification
                # owns loop-only conversation scheduling; finish it before backup
                # streaming and propagate callback errors to the selecting owner.
                asyncio.run_coroutine_threadsafe(notify(), owner_loop).result()
        except Exception:
            # Notification/storage errors can retain the provider failure in
            # __context__; that does not make them retryable model failures.
            fallback_notification_failed = True
            raise
    used = sum(read.get("turn") == state["turn"] for read in state.get("reads", []))
    try:
        emit("started", "正在查看诊断问题")
        facts = await save_in_pool(records.facts)
        client = await save_in_pool(diagnosis_client, svc.models, facts, state["model_requests"], lambda _: _schedule_save(state),
                                  model_fallback)
        final_retries, transient_attempts = 0, 0
        while True:
            final_only = used >= MAX_CALLS or final_retries > 0
            if used >= MAX_CALLS and not state.get("limit_final_requested"):
                state["limit_final_requested"] = True
                state["messages"].append({"role": "user", "content": f"本轮已经读取{MAX_CALLS}次工具记录，达到调查上限。" + FINAL_INSTRUCTION})
            slots, remap, text, thinking = {}, {}, "", ""
            emit("model_request", "正在分析记录并生成解释")
            options = {"tool_choice": "none"} if final_only else {}
            # Every request, including the final and every follow-up, sees the
            # same program-generated delivery ledger that the drawer displays.
            system = SYSTEM_PATH.read_text(encoding="utf-8") + "\n\n" + reads_context(state)
            try:
                async for chunk in client.stream(state["messages"], tools=TOOLS, system=system, **options):
                    text += chunk.text or ""
                    thinking += chunk.think or ""
                    merge_tool_calls(slots, remap, chunk.tool_calls)
                    # Buffered SSE chunks may be ready without an I/O suspension.
                    # Let progress requests run; persist one merged response rather
                    # than cleaning/writing the entire conversation per tiny token.
                    await asyncio.sleep(0)
            except FallbackStepRetry as exc:
                # A broken partial stream never became a conversation turn or
                # an answer. Reissue the unchanged history to the selected backup.
                if exc.delay_s:
                    await asyncio.sleep(exc.delay_s)
                continue
            except Exception as exc:
                if fallback_notification_failed:
                    raise
                delay = retry_delay(exc, transient_attempts + 1)
                if delay is None or transient_attempts >= MODEL_RETRIES or getattr(exc, "fallback_exhausted", False):
                    raise
                transient_attempts += 1
                emit("model_retry", f"模型请求暂时失败，正在自动重试（{transient_attempts}/{MODEL_RETRIES}）")
                await asyncio.sleep(min(delay, MODEL_RETRY_MAX_WAIT_S))
                continue
            transient_attempts = 0
            calls = [slots[index] for index in sorted(slots)]
            message = {"role": "assistant", "content": text}
            if thinking:
                message["reasoning_content"] = thinking
            if calls:
                message["tool_calls"] = calls
            if final_only or not calls:
                failure = answer_protocol_error(text, calls)
                if failure:
                    # Keep the raw response for investigation, never as an answer
                    # or an unmatched tool-call message in the next request.
                    state.setdefault("protocol_failures", []).append({"reason": failure, "response": message,
                                                                      "model_request_index": len(state["model_requests"]) - 1})
                    if final_retries >= FINAL_RETRIES:
                        raise NoDiagnosisAnswer(NO_ANSWER)
                    final_retries += 1
                    state["messages"].append({"role": "user", "content": "上一条响应没有生成可显示的文字回答。" + FINAL_INSTRUCTION})
                    emit("final_retry", "正在重新生成最终回答")
                    continue
                state["messages"].append(message)
                state["raw_text"] = text + _limit_notice(state, used)
                break
            # Tool-turn narration stays in the unedited conversation history;
            # only a complete final response becomes the drawer's answer.
            state["messages"].append(message)
            for call in calls:
                name, args = call["function"]["name"], parse_args(call["function"]["arguments"])
                page_args = args
                selector = dumps([name, {key: val for key, val in args.items() if key not in {"offset", "limit", "char_offset", "char_limit"}}])
                executed = used < MAX_CALLS
                if used >= MAX_CALLS:
                    value = {"error": f"已达到{MAX_CALLS}次工具调用上限，请根据已有记录回答"}
                else:
                    used += 1
                    emit("tool_start", "正在读取" + record_label(args.get("kind"), args.get("step")) if name == "read_record" else "正在统计完整保存记录" if name == "record_statistics" else "正在计算算式" if name == "calculate" else "正在继续读取工具结果" if name == "read_tool_result" else "正在执行只读SQL", name=name, arguments=clean(args))
                    try:
                        if name == "read_tool_result":
                            if "__parse_error__" in args:
                                raise ValidationError(str(args["__parse_error__"]))
                            allowed = {"record_id", "char_offset", "char_limit", "saved_result_id", "offset", "limit", "field", "text_offset"}
                            if set(args) - allowed:
                                raise ValidationError("不支持的续读参数；允许字段：" + ", ".join(sorted(allowed)) + "。\n" +
                                    format_issues([{"loc": (key,), "type": "extra_forbidden", "msg": "不支持的参数",
                                                    "input": args[key]} for key in sorted(set(args) - allowed)]))
                            original = next((read for read in state.get("reads", []) if read["record_id"] == args.get("record_id")), None)
                            if original is None or args.get("record_id") not in state["record_data"]:
                                raise NotFound("本会话没有这条工具记录")
                            stored = state["record_data"][args["record_id"]]
                            if args.get("saved_result_id"):
                                value = await records.saved_result(stored, args)
                                page_args = {"char_offset": args.get("char_offset", 0), "_page_chars": args.get("char_limit", PAGE_CHARS)}
                                selector = dumps(["saved_tool_result", {key: val for key, val in args.items()
                                                  if key not in {"record_id", "char_offset", "char_limit"}}])
                            else:
                                value = copy.deepcopy(stored)
                                page_args = {**original["page_arguments"], "char_offset": args.get("char_offset", 0),
                                             "_page_chars": args.get("char_limit", PAGE_CHARS)}
                                selector = original["selector"]
                        else:
                            value = await records.call(name, args)
                    except Exception as exc:
                        reason = redact(getattr(exc, "message", None) or str(exc))
                        # Validation failures help the model correct its next
                        # tool call. A prefixed class adds no useful reason.
                        reason = reason.removeprefix(type(exc).__name__ + ": ")
                        value = {"error": type(exc).__name__, "message": reason}
                        if isinstance(exc, (TypeError, ValueError)):
                            value["validation_reason"] = redact(format_validation_error(exc, submitted=args))
                record_id = new_id()
                value = clean(value)
                state["record_data"][record_id] = value
                shown = diagnosis_result_args(value, record_id)
                data = page(shown, args.get("char_offset", 0), args.get("char_limit", PAGE_CHARS))
                record = {"id": record_id, "kind": args.get("kind", name), "label": record_label(args.get("kind"), args.get("step")) if name == "read_record" else "完整记录统计" if name == "record_statistics" else "算式计算" if name == "calculate" else "工具结果续读" if name == "read_tool_result" else "只读SQL", "step": args.get("step"), "data": data}
                state["records"].append(record)
                state["tool_calls"].append({"id": call["id"], "name": name, "arguments": clean(args), "record_id": record_id})
                delivery = {}
                content = model_page(shown, page_args, record_id, delivery)
                saved_coverage = saved_result_coverage(shown, delivery)
                if saved_coverage:
                    delivery["saved_result_pages"] = saved_coverage
                    delivery["complete"] = delivery["complete"] and all(item["complete"] for item in saved_coverage)
                if executed:
                    state.setdefault("reads", []).append({"record_id": record_id, "tool": name, "arguments": clean(args),
                        "label": record["label"], "turn": state["turn"], "result": delivery,
                        "selector": selector if name in {"read_record", "read_tool_result", "record_statistics"} else record_id,
                        "page_arguments": clean(page_args)})
                state["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": content})
                emit("tool_done", "记录已读取", record_id=record_id, name=name)
        state["status"] = "done"
    except NoDiagnosisAnswer:
        state.update(status="failed", error=NO_ANSWER, raw_text=_investigation_text(state) + _limit_notice(state, used))
    except asyncio.CancelledError:
        state.update(status="cancelled", error="诊断解释请求已取消")
        raise
    except Exception as exc:
        state.update(status="failed", error=explanation_error(exc))
        if state.get("reads"):
            state["raw_text"] = _investigation_text(state) + _limit_notice(state, used)
    finally:
        emit("finished", "诊断解释已完成" if state["status"] == "done" else state.get("error") or "诊断已结束")
        request_id = state.get("request_id")
        if request_id:
            state["request_turns"] = {**state.get("request_turns", {}), request_id: {
                **state["request_turns"][request_id], "result": snapshot(state)}}
            _schedule_save(state)
        await state[conversation_store.WRITER].flush()


async def explain(svc, body, run_id=None):
    request_id = body.get("request_id")
    if request_id is None:
        return await _explain(svc, body, run_id)
    if not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", request_id):
        raise ValidationError("诊断请求标识无效")
    key = (id(_db(svc)), asyncio.get_running_loop(), request_id)
    lock = _REQUEST_LOCKS.setdefault(key, asyncio.Lock())
    try:
        async with lock:
            return await _explain(svc, body, run_id)
    finally:
        if not lock.locked() and not getattr(lock, "_waiters", None):
            _REQUEST_LOCKS.pop(key, None)


async def _explain(svc, body, run_id=None):
    scope = await save_in_pool(bind_scope, svc, body.get("scope"), run_id)
    request_id = body.get("request_id")
    question = redact(body["question"])
    cid = body.get("conversation_id")
    state = None
    if not cid and request_id:
        try:
            state = await save_in_pool(_load, svc, request_id, run_id)
            cid = request_id
        except NotFound:
            # IDs remain globally unique across run/admin conversation tables.
            # Never let a replay overwrite another run's stored conversation.
            collision = await save_in_pool(lambda: any(
                _db(svc).one(f"SELECT id FROM {table} WHERE id=?", (request_id,))
                for table in ("diagnosis_model_requests", "admin_diagnosis_model_requests")))
            if collision:
                raise ValidationError("诊断请求标识已使用")
    replay = False
    if cid:
        state = state or await save_in_pool(_load, svc, cid, run_id)
        if state["scope"] != scope:
            raise ValidationError("诊断会话范围不能改变")
        prior = state.get("request_turns", {}).get(request_id) if request_id else None
        if prior:
            if prior["question"] != question:
                raise ValidationError("诊断请求标识不能用于其他问题")
            if prior["turn"] != state["turn"]:
                return clean(copy.deepcopy(prior["result"]))
            # A service restart preserved the conversation but stopped its task.
            # Retry that exact saved turn; completed/actively running turns replay.
            replay = state["status"] == "failed" and state.get("restart_interrupted") is True
            if not replay:
                return progress(svc, cid, run_id, scope)
        if state["status"] == "running" and not replay:
            raise Conflict("诊断正在运行，请等待完成后追问")
        state.update(status="running", raw_text="", error=None,
                     restart_interrupted=False,
                     turn=state["turn"] if replay else state["turn"] + 1,
                     limit_final_requested=state.get("limit_final_requested", False) if replay else False)
    else:
        cid = request_id or new_id()
        state = {"kind": "diagnosis_agent_conversation", "conversation_id": cid, "scope": scope, "status": "running", "turn": 1,
                 "raw_text": "", "messages": [], "tool_calls": [], "records": [], "record_data": {}, "reads": [], "progress": [], "model_requests": [], "error": None}
        if not run_id:
            await asyncio.to_thread(_db(svc).execute,
                                    "INSERT INTO admin_diagnosis_exchanges(id,diagnosis_id,created_at,status) VALUES (?,?,?,?)",
                                    (cid, scope.get("diagnosis_id"), now_iso(), "running"))
    if not replay:
        state["turn_message_start"] = len(state["messages"])
        state["messages"].append({"role": "user", "content": question})
    else:
        # A restart may have persisted the assistant's batch before its tool
        # results. Close only missing responses so the resumed provider request
        # remains valid, without replaying any already delivered read/SQL.
        tail = state["messages"][state.get("turn_message_start", 0):]
        answered = {message["tool_call_id"] for message in tail if message.get("role") == "tool"}
        for message in tail:
            for call in message.get("tool_calls", []):
                if call["id"] not in answered:
                    state["messages"].append({"role": "tool", "tool_call_id": call["id"],
                                              "content": dumps({"error": "restart_interrupted",
                                                  "message": "服务重启中断了这次工具调用，未保存工具结果；请按需重新读取。"})})
                    answered.add(call["id"])
    state["request_id"] = request_id
    if request_id:
        state["request_turns"] = {**state.get("request_turns", {}),
                                  request_id: {"question": question, "turn": state["turn"]}}
    state[conversation_store.WRITER] = conversation_store.Writer(lambda view: _save(svc, view))
    _schedule_save(state)
    await state[conversation_store.WRITER].flush()
    if body.get("background", True):
        key = (id(_db(svc)), cid)
        task = asyncio.create_task(_execute(svc, state))
        _TASKS[key] = task
        _ACTIVE[key] = state[conversation_store.WRITER]
        def forget(done):
            if _TASKS.get(key) is done:
                _TASKS.pop(key, None)
                _ACTIVE.pop(key, None)
        task.add_done_callback(forget)
    else:
        await _execute(svc, state)
    return snapshot(state)
