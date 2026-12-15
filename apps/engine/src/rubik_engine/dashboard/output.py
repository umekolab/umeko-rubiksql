"""Dashboard-only output policy and same-model resubmission, without JSON repair.

The provider/model's configured cap (or its own default) owns output length.
The product reserve still participates in local context accounting. Incomplete
responses never reach a tool runner, including a syntactically complete call
whose provider explicitly reported length exhaustion.
"""
from __future__ import annotations

import json
from contextlib import aclosing, nullcontext
from copy import copy
from dataclasses import replace

from pydantic import ValidationError
from ..errors import ValidationError as EngineValidationError

from ..hb.llm import ChatChunk
from ..hb.request_budget import CURRENT_BUDGET, request_budget
from ..hb.usage import add_usage
from ..runs.loop import MODEL_RETRIES
from ..runs.stream import merge_tool_calls
from ..utils.jsonish import strip_fence
from ..llm.validation_feedback import format_issues, format_validation_error


class DashboardOutputError(Exception):
    def __init__(self, reason: str, kind: str = "invalid_function_call"):
        super().__init__(reason)
        self.reason, self.kind = reason, kind


def _object(raw: str) -> dict:
    value = json.loads(strip_fence(raw))
    if not isinstance(value, dict):
        raise ValueError(format_issues([{"loc": (), "type": "dict_type", "input": value}], max_value_chars=8))
    return value


def incomplete_json(raw: str) -> bool:
    """Detect an unfinished container/string; never append missing characters."""
    text = strip_fence(raw).strip()
    if not text.startswith(("{", "[")):
        return False
    try:
        json.loads(text)
        return False
    except json.JSONDecodeError as error:
        return error.msg.startswith("Unterminated string") or error.pos >= len(text)


def response_issue(calls: list[dict], text: str, reason: str | None, thinking: bool,
                   *, function: str | None = None, contract=None, readers=frozenset(), validate=None, accept=None) -> DashboardOutputError | None:
    label = "看板规划" if function == "dashboard_plan" else "看板编辑" if function else "区块结果"
    if reason == "length":
        return DashboardOutputError("模型输出被长度上限截断", "output_truncated")
    for call in calls:
        raw = call["function"]["arguments"]
        if incomplete_json(raw):
            return DashboardOutputError("模型返回的工具参数没有写完，JSON 不完整", "incomplete_output")
    if not calls and incomplete_json(text):
        return DashboardOutputError("模型返回的 JSON 没有写完", "incomplete_output")
    # Blocks already have the native loop's schema/tool feedback. Only protect
    # their output boundary here; do not change Q&A or tool execution semantics.
    if function is None:
        return None
    if calls:
        names = [call["function"]["name"] for call in calls]
        if all(name in readers for name in names):
            try:
                for call in calls:
                    _object(call["function"]["arguments"])
                return None
            except (TypeError, ValueError) as exc:
                return DashboardOutputError("读取工具参数有误：" + format_validation_error(exc, max_value_chars=8))
        final = [call for call in calls if call["function"]["name"] == function]
        if len(final) == 1 and len(calls) != 1:
            return DashboardOutputError(f"模型把{label}提交和其他工具放在同一回复中，请先读取输入，再单独提交{function}")
        if len(final) != 1 or any(name not in readers | {function} for name in names):
            return DashboardOutputError(f"模型没有以一次{label}函数调用提交结果")
        raw = final[0]["function"]["arguments"]
    else:
        raw = text
        if not raw.strip():
            return DashboardOutputError(f"模型只返回了思考内容，没有提交{label}" if thinking else f"模型没有返回{label}函数调用或正文")
    try:
        data = _object(raw)
    except (TypeError, ValueError) as exc:
        return DashboardOutputError(f"模型提交的{label}参数有误：" + format_validation_error(exc, max_value_chars=8))
    try:
        if contract is not None:
            contract.model_validate(data)
        if validate is not None:
            validate(data)
    except ValidationError as exc:
        return DashboardOutputError(f"模型提交的{label}字段有误：" + format_validation_error(exc, max_value_chars=8), "invalid_structure")
    except (ValueError, EngineValidationError) as exc:
        detail = getattr(exc, "detail", {}).get("reason") or format_validation_error(exc, submitted=data, max_value_chars=8)
        return DashboardOutputError(f"模型提交的{label}有误：" + detail, "invalid_structure")
    if accept is not None:
        accept(data)
    return None


class DashboardOutputClient:
    """Retry only this dashboard exchange; never alter a cached ChatClient."""

    def __init__(self, client, *, function=None, contract=None, readers=frozenset(), observe=None, validate=None):
        self.client, self.function, self.contract = client, function, contract
        self.readers, self.observe = frozenset(readers), observe or (lambda _kind, _payload: None)
        self.validate = validate
        self.accepted_result = None

    def _accept(self, data):
        self.accepted_result = data

    def __getattr__(self, name):
        return getattr(self.client, name)

    async def stream(self, messages, *, tools, system, **kwargs):
        self.accepted_result = None
        current, total_usage = messages, None
        for retry in range(MODEL_RETRIES + 1):
            slots, remap, buffered = {}, {}, []
            content, finish, thinking, last_usage = "", None, False, None
            policy = CURRENT_BUDGET.get()
            # The global 8192 reserve is an input-accounting convention, not a
            # discovered model output limit. Explicit model extras are unchanged.
            budget_scope = request_budget(replace(policy, enforce_output_cap=False)) if policy else nullcontext()
            with budget_scope:
                async with aclosing(self.client.stream(current, tools=tools, system=system, **kwargs)) as chunks:
                    async for chunk in chunks:
                        finish = getattr(chunk, "finish_reason", None) or finish
                        last_usage = getattr(chunk, "usage", None) or last_usage
                        content += getattr(chunk, "text", "")
                        merge_tool_calls(slots, remap, getattr(chunk, "tool_calls", []))
                        if getattr(chunk, "think", ""):
                            thinking = True
                            yield ChatChunk(think=chunk.think)
                        retained = copy(chunk)
                        retained.think, retained.usage = "", None
                        buffered.append(retained)
            total_usage = add_usage(total_usage, last_usage)
            calls = [slots[index] for index in sorted(slots)]
            issue = response_issue(calls, content, finish, thinking, function=self.function,
                                   contract=self.contract, readers=self.readers, validate=self.validate, accept=self._accept)
            if issue is None:
                for chunk in buffered:
                    yield chunk
                if total_usage is not None:
                    yield ChatChunk(usage=total_usage)
                return
            if retry == MODEL_RETRIES:
                raise issue
            self.observe("warning", {"code": "dashboard_output_resubmitting", "message": issue.reason + "，正在请同一模型重新提交。", "retry": retry + 1})
            # An invalid native call cannot safely be put into native tool-call
            # history. Retain its exact argument strings as non-executable text.
            previous = content
            if calls:
                previous += "\n未执行的工具调用原文：\n" + json.dumps(calls, ensure_ascii=False)
            target = self.function or "本轮所需工具"
            feedback = (f"系统反馈：{issue.reason}，上次响应没有作为工具执行。请重新完整提交{target}。"
                        "可以精简重复说明和非必要细节，但保留必需字段；不要接着半截 JSON 写，"
                        "也不要只在思考中输出结果。可使用指定函数，或在正文提交符合相同结构的完整 JSON 对象。")
            current = [*current, {"role": "assistant", "content": previous}, {"role": "user", "content": feedback}]
