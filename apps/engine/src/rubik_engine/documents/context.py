"""Request views backed by the existing retained-result pager.

The aggregate quarter-window adapts hb.aux_model_pages.inline_input's existing
window//4 policy. It is an input-size policy, not measured answer-quality
evidence. Original messages stay untouched; only the next wire view changes.
"""
from __future__ import annotations

import asyncio
import copy
import json
from dataclasses import dataclass
from types import SimpleNamespace

from ..hb.aux_model_pages import inline_input, input_window_tokens
from ..hb.chat_wire import STANDARD_WIRE, build_body
from ..hb.request_budget import ContextBudgetExceeded, RequestTokenCounter, check_request_budget, estimate_text_tokens
from ..hb.result_paging import DEFAULT_PAGE_SIZE
from ..runs.tool_results import PAGE_PREFIX
from .tools import DOCUMENT_TOOL_NAMES
from .pasted import PASTED_ORIGIN

ARCHIVE_DIRECTORY = "document_context_archive"
ARCHIVE_EXCHANGE = "document_context_exchange"
DOCUMENT_ORIGINS = DOCUMENT_TOOL_NAMES | {ARCHIVE_DIRECTORY, ARCHIVE_EXCHANGE, PASTED_ORIGIN,
                                          "retained_request_context", "dashboard_planning_input",
                                          "answering_history_context", "answering_system_context",
                                          "answering_knowledge_context", "older_conversation_history"}


@dataclass
class _Group:
    sequence: int
    assistant_index: int
    result_indices: list[int]
    doc_ids: set[str]
    all_doc: bool
    original: list[dict]
    tools: list[str]


def _origin(message: dict) -> str | None:
    content = message.get("content")
    if not isinstance(content, str) or not content.startswith(PAGE_PREFIX):
        return None
    try:
        return json.loads(content.splitlines()[0][len(PAGE_PREFIX):]).get("tool")
    except (TypeError, ValueError, IndexError):
        return None


def _groups(messages: list[dict]) -> list[_Group]:
    groups = []
    for index, message in enumerate(messages):
        calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if not calls:
            continue
        replies = []
        for following in range(index + 1, len(messages)):
            if messages[following].get("role") != "tool":
                break
            replies.append(following)
        origins = {messages[n].get("tool_call_id"): _origin(messages[n]) for n in replies}
        doc_calls = [call for call in calls if call.get("function", {}).get("name") in DOCUMENT_TOOL_NAMES
                     or call.get("function", {}).get("name") == "read_tool_result" and origins.get(call.get("id")) in DOCUMENT_ORIGINS]
        if not doc_calls:
            continue
        ids = {call.get("id") for call in doc_calls}
        result_indices = [n for n in replies if messages[n].get("tool_call_id") in ids]
        # Never archive a still-pending call; the request protocol must retain it.
        if ids != {messages[n].get("tool_call_id") for n in result_indices}:
            continue
        all_doc = len(doc_calls) == len(calls)
        assistant = copy.deepcopy(message)
        assistant["tool_calls"] = copy.deepcopy(doc_calls)
        if not all_doc:
            assistant["content"] = ""  # Mixed-turn prose remains in the wire view.
        original = [assistant, *(copy.deepcopy(messages[n]) for n in result_indices)]
        groups.append(_Group(len(groups), index, result_indices, ids, all_doc, original,
                             [call["function"]["name"] for call in doc_calls]))
    return groups


class DocumentContext:
    def __init__(self, pages):
        self.pages = pages
        self.archived = 0
        self.directory_id = None
        self._costs: dict[int, tuple[str, int]] = {}
        self._request_counter = RequestTokenCounter()
        self.last_report = None
        self._other_sequences: dict[str, int] = {}

    async def prepare(self, messages, system, tools, client, *, context_window_tokens, emit=None):
        """Prefer old document exchanges; fit aggregate input only when required."""
        groups = _groups(messages)
        spec = getattr(client, "spec", None) or SimpleNamespace(
            model="document-context-reference", extra_body={}, context_window_tokens=context_window_tokens)
        wire = await client.ensure_wire() if hasattr(client, "ensure_wire") else STANDARD_WIRE
        window = input_window_tokens(spec, context_window_tokens)
        view, bounded_system, report = await asyncio.to_thread(self._prepare, messages, system, tools, spec, wire, window, groups)
        if emit is not None and report["newly_archived_exchanges"]:
            emit("document.context", report)
        self.last_report = report
        return view, bounded_system

    def _prepare(self, messages, system, tools, spec, wire, window, groups):
        # Adapt the exact existing quarter-window policy in
        # hb/aux_model_pages.py:inline_input; this is not a quality guarantee.
        document_budget = window // 4
        costs = []
        for group in groups:
            text = json.dumps(group.original, ensure_ascii=False, separators=(",", ":"))
            saved = self._costs.get(group.sequence)
            if saved is None or saved[0] != text:
                saved = self._costs[group.sequence] = (text, estimate_text_tokens(text))
            costs.append(saved[1])
        start = min(self.archived, len(groups))
        selected = start
        while selected < len(groups) and sum(costs[selected:]) > document_budget:
            selected += 1

        def archive_until(count):
            for group in groups[self.archived:count]:
                self.directory_id = self.pages.archive_document_exchange(group.sequence, group.original, group.tools)
            self.archived = count

        def view_for(count):
            if not count:
                return messages, system
            removed = set()
            changes = {}
            for group in groups[:count]:
                removed.update(group.result_indices)
                if group.all_doc:
                    removed.add(group.assistant_index)
                else:
                    assistant = dict(messages[group.assistant_index])
                    assistant["tool_calls"] = [call for call in assistant["tool_calls"] if call.get("id") not in group.doc_ids]
                    changes[group.assistant_index] = assistant
            view = [changes.get(index, message) for index, message in enumerate(messages) if index not in removed]
            note = ""
            if count:
                note = ("\n\n<document_context_archive>\nEarlier document-only tool exchanges have moved out of the inline request; "
                        "their exact original calls and results remain retained, without a generated summary. "
                        "SQL calls/results in mixed turns are unchanged. Read only missing evidence through "
                        "read_tool_result(" + json.dumps({"result_id": self.directory_id, "offset": 0, "limit": DEFAULT_PAGE_SIZE}, separators=(",", ":"))
                        + "). The directory pages point to each exact exchange. Restored document pages count toward the same input budget.\n"
                        "</document_context_archive>")
            return view, system + note

        while True:
            archive_until(selected)
            view, bounded_system = view_for(selected)
            retained_cost = sum(costs[selected:]) + estimate_text_tokens(bounded_system[len(system):])
            if retained_cost > document_budget and selected < len(groups):
                selected += 1
                continue
            body = build_body(spec.model, wire, view, tools=tools, system=bounded_system,
                              extra_body=getattr(spec, "extra_body", None) or {})
            try:
                budget = check_request_budget(spec, body, counter=self._request_counter)
            except ContextBudgetExceeded:
                if selected < len(groups):
                    selected += 1
                    continue
                # The independent quarter-window limits do not bound their sum.
                # Retain oldest prose first in the same
                # pager. Keep protocol fields/calls and original messages intact.
                view, bounded_system, budget = self._fit_inputs(view, bounded_system, tools, spec, wire, window)
            break
        return view, bounded_system, {"archived_exchanges": selected, "newly_archived_exchanges": selected - start,
                                      "retained_document_exchanges": len(groups) - selected,
                                      "document_token_policy": "adapted_existing_quarter_window",
                                      "document_budget_tokens": document_budget,
                                      "retained_document_text_tokens_estimate": retained_cost,
                                      "directory_result_id": self.directory_id, "request_budget": budget,
                                      "original_messages_preserved": True}

    def _fit_inputs(self, messages, system, tools, spec, wire, window):
        view = list(messages)

        def check():
            body = build_body(spec.model, wire, view, tools=tools, system=system,
                              extra_body=getattr(spec, "extra_body", None) or {})
            return check_request_budget(spec, body, counter=self._request_counter)

        latest_user = max((i for i, message in enumerate(messages) if message.get("role") == "user"), default=-1)
        # Older turns go first; protect the latest user input while older
        # knowledge/history/tool exchanges can still make space.
        for index, message in enumerate(messages):
            if index == latest_user or message.get("role") == "tool" or not isinstance(message.get("content"), str) or not message["content"]:
                continue
            bounded = inline_input(self.pages, "retained_request_context", message["content"],
                                   inline_text="", context_window_tokens=window)
            # A receipt larger than a tiny message cannot help the aggregate.
            if estimate_text_tokens(bounded) >= estimate_text_tokens(message["content"]):
                continue
            view[index] = {**message, "content": bounded}
            try:
                return view, system, check()
            except ContextBudgetExceeded:
                pass
        # Core system instructions remain at system priority. Callers page
        # their explicit knowledge/source inputs before assembling this string.
        # Large SQL and other non-document histories can also exhaust the
        # aggregate budget. Move only complete exchanges, preserving their
        # assistant/tool protocol and exact original values in the same archive.
        removed = set()
        base_system = system
        for index, message in enumerate(view):
            calls = message.get("tool_calls") if message.get("role") == "assistant" else None
            if not calls:
                continue
            following = index + 1
            while following < len(view) and view[following].get("role") == "tool":
                following += 1
            replies = view[index + 1:following]
            if {call.get("id") for call in calls} != {reply.get("tool_call_id") for reply in replies}:
                continue
            original = view[index:following]
            identity = json.dumps(original, ensure_ascii=False, separators=(",", ":"))
            if identity not in self._other_sequences:
                self._other_sequences[identity] = -len(self._other_sequences) - 1
            self.directory_id = self.pages.archive_document_exchange(
                self._other_sequences[identity], original, [call.get("function", {}).get("name", "") for call in calls])
            removed.update(range(index, following))
            candidate = [item for i, item in enumerate(view) if i not in removed]
            system = base_system + ("\nEarlier complete tool exchanges are retained without summaries. Read exact original calls/results with read_tool_result("
                                    + json.dumps({"result_id": self.directory_id}) + ").")
            body = build_body(spec.model, wire, candidate, tools=tools, system=system,
                              extra_body=getattr(spec, "extra_body", None) or {})
            try:
                return candidate, system, check_request_budget(spec, body, counter=self._request_counter)
            except ContextBudgetExceeded:
                pass
        view = [item for i, item in enumerate(view) if i not in removed]
        # Only the latest user content remains as a final reducible input. Its
        # exact attachment snapshot is still readable; nothing is discarded.
        for index in range(len(view) - 1, -1, -1):
            message = view[index]
            if message.get("role") == "user" and isinstance(message.get("content"), str):
                view[index] = {**message, "content": inline_input(
                    self.pages, "retained_request_context", message["content"], inline_text="", context_window_tokens=window)}
                break
        return view, system, check()
