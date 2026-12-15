"""Keep baseline auxiliary inputs inline and retain omitted input in the same pager.

The caller still owns prompt construction, response parsing and retry policy.
Baseline input stays byte-identical through a quarter of the configured token
window. Only old-budget omissions or excess input receive a continuation note;
its existing read_tool_result replies retain the 16 KiB tool-result boundary.
"""
from __future__ import annotations

import asyncio
import json
from copy import copy
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

from .request_budget import CURRENT_BUDGET, RequestTokenCounter, estimate_text_tokens
from .result_paging import _json
from .usage import add_usage
from ..llm.validation_feedback import format_issues, format_validation_error
from ..runs.stream import merge_tool_calls
from ..runs.tool_results import PAGE_PREFIX, ToolResultPages


class _InlineText(str):
    pass


class _InlineList(list):
    pass


class _InlineDict(dict):
    pass


def retain_inline(inline, complete):
    """Carry the pre-existing model view beside its exact retained source value."""
    if inline == complete:
        return inline
    value = (_InlineText(inline) if isinstance(inline, str) else
             _InlineList(inline) if isinstance(inline, list) else _InlineDict(inline))
    value.complete_value = complete
    return value


def complete_value(value):
    value = getattr(value, "complete_value", value)
    if isinstance(value, dict):
        return {key: complete_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [complete_value(item) for item in value]
    return value


def inline_json(value, **kwargs):
    return retain_inline(json.dumps(value, **kwargs), json.dumps(complete_value(value), **kwargs))


def input_window_tokens(spec=None, explicit=None):
    values, pending, seen = [explicit], [spec], set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        values.extend((getattr(current, "context_window_tokens", None), getattr(current, "input_context_window_tokens", None)))
        pending.extend((getattr(current, "spec", None), getattr(current, "client", None)))
    known = [value for value in values if isinstance(value, int) and not isinstance(value, bool) and value > 0]
    if known:
        return min(known)
    policy = CURRENT_BUDGET.get()
    if policy is not None:
        return policy.context_window_tokens
    from ..settings import Settings
    return Settings.model_fields["model_context_window_tokens"].default


def inline_input(pages, name, text, *, inline_text=None, context_window_tokens=None):
    """Keep the baseline view inline; retain only its omitted/budget tail for reading.

    JSON views can reorder or select records, so their continuation explicitly
    identifies a complete original snapshot rather than pretending to be a suffix.
    """
    full = str(complete_value(text))
    visible = str(text if inline_text is None else inline_text)
    budget = input_window_tokens(explicit=context_window_tokens) // 4
    cache = getattr(pages, "_inline_input_cache", None)
    if cache is None:
        cache = pages._inline_input_cache = {}
    key = (name, full, visible, budget)
    if key in cache:
        return cache[key]
    counter = RequestTokenCounter()
    if visible == full and estimate_text_tokens(visible, counter=counter) <= budget:
        cache[key] = text
        return text
    receipt = pages.bound(name, full, force=True)
    header = json.loads(receipt.split("\n", 1)[0][len(PAGE_PREFIX):])
    result_id = header["result_id"]
    # This is an input continuation receipt, not a tool-result page. The
    # original page's item ranges are neither useful nor accurate for a selected
    # inline view; keep its identity and state the input totals once below.
    header = {"result_id": result_id, "tool": name}
    total_utf8_bytes = len(full.encode("utf-8"))

    def render(prefix):
        is_prefix = full.startswith(prefix)
        offset = len(prefix) if is_prefix else 0
        note = {"result_id": result_id, "view": "original_prefix" if is_prefix else "baseline_selected_view",
                "total_characters": len(full), "total_utf8_bytes": total_utf8_bytes,
                "inline_characters": len(prefix), "remaining_characters": len(full) - offset,
                "read_args": {"result_id": result_id, "field": "/rendered_text", "text_offset": offset},
                "continue_tool": "read_tool_result",
                "note": ("Optional omitted data: use the unchanged inline view directly; read only if required details are absent. A continuation does not require reading all pages. "
                         if prefix == visible and visible != full else
                         "An exact prefix of the original input within its budget; read further if needed. ")
                        + ("Read a full snapshot, not a suffix." if not is_prefix else "Join suffix fragments to the inline prefix.")}
        return prefix + "\n" + PAGE_PREFIX + _json(header) + "\nInput continuation: " + _json(note)

    # The existing cutoff remains exactly where it was unless even that view
    # exceeds the configured quarter-window including its continuation receipt.
    rendered = render(visible)
    if estimate_text_tokens(rendered, counter=counter) <= budget:
        cache[key] = rendered
        return cache[key]
    low, high = 0, len(visible)
    while low < high:
        mid = (low + high + 1) // 2
        if estimate_text_tokens(render(visible[:mid]), counter=counter) <= budget:
            low = mid
        else:
            high = mid - 1
    if not low:
        raise ValueError("configured model input quarter-window cannot fit a continuation receipt")
    cache[key] = render(visible[:low])
    return cache[key]


async def inline_input_async(pages, name, text, *, inline_text=None, context_window_tokens=None):
    """Async callers keep paging serialization and tokenization off the loop."""
    return await asyncio.to_thread(inline_input, pages, name, text, inline_text=inline_text,
                                   context_window_tokens=context_window_tokens)


def _inline_request(pages, messages, system, inline_messages, inline_system, window):
    bounded_system = inline_input(pages, "auxiliary_system", system, inline_text=inline_system,
                                 context_window_tokens=window) if isinstance(system, str) else system
    history = []
    for index, message in enumerate(messages):
        baseline = inline_messages[index].get("content") if inline_messages is not None else None
        history.append({**message, "content": inline_input(pages, "auxiliary_request", message["content"],
                       inline_text=baseline, context_window_tokens=window)}
                       if isinstance(message.get("content"), str) else dict(message))
    return bounded_system, history

READ_TOOL = {"type": "function", "function": {
    "name": "read_tool_result",
    "description": "Read retained input only if required details are absent inline. Omitted baseline data is optional. Use exact read_args/next_args or field readers; no source is re-executed.",
    "parameters": {"type": "object", "properties": {
        "result_id": {"type": "string"}, "offset": {"type": "integer"},
        "limit": {"type": "integer"}, "field": {"type": "string"},
        "text_offset": {"type": "integer"}}, "required": ["result_id"]}}}


def _argument_feedback(exc, submitted):
    if not isinstance(exc, json.JSONDecodeError) and not isinstance(submitted, dict):
        return format_issues([{"loc": ("arguments",), "type": "dict_type",
                               "msg": "工具参数必须是 JSON 对象", "input": submitted}])
    return format_validation_error(exc, submitted=submitted)


def _read_error(exc, submitted, failures):
    # loop imports this adapter, so reuse its policy only when handling an error.
    from ..runs.loop import MODEL_RETRIES
    reason = _argument_feedback(exc, submitted)
    if failures > MODEL_RETRIES:
        raise ValueError(f"read_tool_result 参数连续 {failures} 次无效，已停止续读。{reason}") from exc
    return json.dumps({"error": reason}, ensure_ascii=False)


async def stream_with_result_pages(client, messages, *, tools=None, system=None, scope=None, owner="",
                                   inline_messages=None, inline_system=None, context_window_tokens=None, result_pages=None,
                                   max_continuation_rounds=None, allow_calculation=False, on_calculation=None,
                                   page_inputs=True, read_retained=False, respect_length=False):
    """Preserve all caller text and chunk fields while servicing page reads.

This adapter handles auxiliary text calls only. Existing tool-bearing callers
retain their own tool loop and are passed through without changing schemas.
An optional continuation limit allows the initial request plus that many page-read
follow-ups. At the limit, return available text with internal tool calls removed.
Opted-in answer writers may also calculate; those calls do not consume page reads.
``page_inputs=False`` preserves an already-budgeted request without paging it again.
"""
    if max_continuation_rounds is not None and (
            isinstance(max_continuation_rounds, bool) or not isinstance(max_continuation_rounds, int)
            or max_continuation_rounds < 0):
        raise ValueError("max_continuation_rounds must be a nonnegative integer or None")
    if tools:
        async for chunk in client.stream(messages, tools=tools, system=system):
            yield chunk
        return
    request_id = uuid4().hex
    # Wording may reuse its run's existing pager; other auxiliary calls keep
    # invocation-local IDs without another registry or persistent store.
    pages = result_pages if result_pages is not None else ToolResultPages(scope or SimpleNamespace(sources=[]), owner=owner, run_id=request_id)
    window = input_window_tokens(getattr(client, "spec", client), context_window_tokens)
    if page_inputs:
        bounded_system, history = await asyncio.to_thread(_inline_request, pages, messages, system,
                                                         inline_messages, inline_system, window)
    else:
        bounded_system, history = system, [dict(message) for message in messages]
    if not pages._allowed and not allow_calculation:
        async for chunk in client.stream(messages, tools=tools, system=system):
            yield chunk
        return
    total_usage = None
    continuation_rounds, partial_text = 0, []
    invalid_reads = 0
    if allow_calculation:
        from ..arithmetic import calculate
        from ..runs.tool_schemas import CALCULATE_TOOL
    while True:
        slots, remap, chunks = {}, {}, []
        read_pages = page_inputs or read_retained
        read_allowed = read_pages and bool(pages._allowed) and (
            max_continuation_rounds is None or continuation_rounds < max_continuation_rounds)
        request_tools = [READ_TOOL] if read_pages and pages._allowed else []
        if allow_calculation:
            request_tools.append(CALCULATE_TOOL)
        async for chunk in client.stream(history, tools=request_tools, system=bounded_system):
            chunks.append(chunk)
            merge_tool_calls(slots, remap, getattr(chunk, "tool_calls", []) or [])
        request_usage = next((c.usage for c in reversed(chunks) if getattr(c, "usage", None)), None)
        total_usage = add_usage(total_usage, request_usage)
        length_cut = respect_length and any(getattr(chunk, "finish_reason", None) in {"length", "max_tokens"} for chunk in chunks)
        if not slots or length_cut:
            for chunk in chunks:
                event = copy(chunk)
                if getattr(event, "usage", None):
                    event.usage = total_usage
                yield event
            return
        has_calculation = allow_calculation and any(slot["function"]["name"] == "calculate" for slot in slots.values())
        has_read = any(slot["function"]["name"] == "read_tool_result" for slot in slots.values())
        if (max_continuation_rounds is not None and continuation_rounds >= max_continuation_rounds
                and (not allow_calculation or (has_read and not has_calculation))):
            for index, chunk in enumerate(chunks):
                event = copy(chunk)
                event.tool_calls = []
                if index == 0:
                    event.text = "".join(partial_text) + (event.text or "")
                if getattr(event, "usage", None):
                    event.usage = total_usage
                if index == len(chunks) - 1:
                    event.continuation_limit_reached = True
                yield event
            return
        if max_continuation_rounds is not None:
            partial_text.extend(c.text or "" for c in chunks)
        calls = []
        for index, slot in sorted(slots.items()):
            calls.append({**slot, "id": slot["id"] or f"{request_id}-{index}"})
        history.append({"role": "assistant", "content": "".join(c.text or "" for c in chunks), "tool_calls": calls})
        read_used = False
        for call in calls:
            fn = call["function"]
            if fn["name"] == "calculate" and allow_calculation:
                started = perf_counter()
                args = fn["arguments"]
                try:
                    args = json.loads(fn["arguments"])
                    if not isinstance(args, dict):
                        raise ValueError("calculate arguments must be a JSON object")
                    result = calculate(**args)
                except (TypeError, ValueError) as exc:
                    reason = _argument_feedback(exc, args)
                    args = {"invalid_arguments": fn["arguments"]}
                    result = {"ok": False, "results": [], "error": reason}
                elapsed_ms = round((perf_counter() - started) * 1000)
                value = json.dumps(result, ensure_ascii=False)
                if on_calculation is not None:
                    await on_calculation(call, args, result, elapsed_ms)
            elif fn["name"] == "read_tool_result":
                args = fn["arguments"]
                try:
                    args = json.loads(fn["arguments"])
                    if allow_calculation and not read_allowed:
                        value = json.dumps({"error": "Retained-input continuation limit reached; use the available evidence. calculate remains available."})
                    else:
                        value = await asyncio.to_thread(pages.read, **args)
                        read_used = True
                    invalid_reads = 0
                except (TypeError, ValueError, LookupError) as exc:
                    invalid_reads += 1
                    value = _read_error(exc, args, invalid_reads)
            else:
                raise ValueError("auxiliary request may only read its retained input")
            history.append({"role": "tool", "tool_call_id": call["id"], "content": value})
        continuation_rounds += int(read_used)
        # Preserve intermediate usage, reasoning and provider-specific metadata;
        # tool/request text is internal and is never parsed as the final answer.
        for chunk in chunks:
            if getattr(chunk, "usage", None) or getattr(chunk, "think", None):
                event = copy(chunk)
                event.text, event.tool_calls = "", []
                if getattr(event, "usage", None):
                    event.usage = total_usage
                yield event


def chat_with_result_pages(llm, messages, *, system=None, inline_messages=None, inline_system=None,
                           context_window_tokens=None, **kwargs):
    """Synchronous HB text-only caller, using the same pages and read schema."""
    pages = ToolResultPages(SimpleNamespace(sources=[]), owner="", run_id=uuid4().hex)
    window = input_window_tokens(getattr(llm, "spec", llm), context_window_tokens)
    bounded_system = inline_input(pages, "auxiliary_system", system, inline_text=inline_system,
                                 context_window_tokens=window) if isinstance(system, str) else system
    history = []
    for index, message in enumerate(messages):
        baseline = inline_messages[index].get("content") if inline_messages is not None else None
        history.append({**message, "content": inline_input(pages, "auxiliary_request", message["content"],
                       inline_text=baseline, context_window_tokens=window)}
                       if isinstance(message.get("content"), str) else dict(message))
    if not pages._allowed:
        return llm.chat(messages, system=system, include="text", **kwargs)
    invalid_reads = 0
    while True:
        response = llm.chat(history, system=bounded_system, tools=[READ_TOOL],
                            include=["text", "tool_calls", "message"], **kwargs)
        calls = response.get("tool_calls") or []
        if not calls:
            return response.get("text") or ""
        history.append(response.get("message") or {"role": "assistant", "content": response.get("text") or "", "tool_calls": calls})
        for call in calls:
            fn = call["function"]
            if fn["name"] != "read_tool_result":
                raise ValueError("auxiliary request may only read its retained input")
            args = fn["arguments"]
            try:
                args = json.loads(fn["arguments"])
                value = pages.read(**args)
                invalid_reads = 0
            except (TypeError, ValueError, LookupError) as exc:
                invalid_reads += 1
                value = _read_error(exc, args, invalid_reads)
            history.append({"role": "tool", "tool_call_id": call["id"],
                            "content": value})
