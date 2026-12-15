"""追问建议：项目打开了追问、回答有查询结果，但模型交卷时没给追问，就用一次独立的短请求补 2–3 条。

主对话提示词不加长（产品原则：回答正文这类处理用独立的短请求）；和措辞改写同时发，不额外排队。
格式或措辞问题反馈给模型重写一次；重写失败保留原建议，不影响回答本身。
"""

from __future__ import annotations

from ..hb.aux_model_pages import retain_inline, stream_with_result_pages

import asyncio
import json
import logging
import re
from typing import Any

from ..utils.timing import Stopwatch
from .wording import _add_usage, answer_language, language, physical_names, problems

log = logging.getLogger(__name__)

SYSTEM = """You suggest follow-up questions a business user could ask next about the same data.
Each one must be answerable from the same database, fit on one line, and differ from the question
already asked. Write them in the language of the user's question. Return 2 or 3 lines, one question
per line, with no numbering and nothing else. If the user said they do not want suggestions or
follow-up questions, reply with nothing. Use plain business labels in the question's language;
do not include physical table/column names, SQL fragments or parenthesized technical aliases."""

#: 行首的编号、项目符号和包裹的引号
_LEAD = re.compile(r"^\s*(?:[-*•]|\d+\s*[.)、．]|[（(]\d+[)）])\s*")
_QUOTES = "\"'“”‘’「」"
MAX_CHARS = 120
#: 用户在问题里说了不要追问建议（「不用给建议」「no suggestions」）
_DECLINED = re.compile(
    r"(?:不要|不用|不需要|无需|不必|别)再?(?:给我?|提供|推荐|列出?|附上?|加)?(?:任何)?(?:追问|建议|推荐问题|后续问题|相关问题)"
    r"|\bno\s+(?:follow[- ]?ups?|suggestions)\b|\b(?:don'?t|do not)\s+(?:give|suggest|add|include)\s+(?:any\s+)?(?:follow[- ]?ups?|suggestions)",
    re.I)


def declined(question: str) -> bool:
    return bool(_DECLINED.search(question))


def _clean(line: str) -> str:
    return _LEAD.sub("", line).strip().strip(_QUOTES).strip()


async def suggest(client: Any, question: str, answer: str, columns: list[str], scope: Any = None) -> tuple[list[str], dict[str, Any]]:
    """返回（追问，记录）。记录里有 usage / elapsed_ms，没采用时带 error 或 rejected。"""
    parts = [f"Question:\n{question}", f"Answer given:\n{answer[:1500]}"]
    full_parts = [f"Question:\n{question}", f"Answer given:\n{answer}"]
    if columns:
        parts.append("Columns in the result: " + ", ".join(columns[:30]))
        full_parts.append("Columns in the result: " + ", ".join(columns))
    record: dict[str, Any] = {"applied": False}
    watch = Stopwatch()
    text = ""
    try:
        prompt = retain_inline("\n\n".join(parts), "\n\n".join(full_parts))
        async for chunk in stream_with_result_pages(client, [{"role": "user", "content": prompt}], tools=None, system=SYSTEM, scope=scope):
            text += chunk.text or ""
            if chunk.usage:
                record["usage"] = chunk.usage  # 只取最后一份（同一请求里的分片是重复或累计值）
    except Exception as exc:  # noqa: BLE001 —— 追问只是附加，失败就不带
        from ..llm.public_errors import configured_parameter_error_message
        reason = configured_parameter_error_message(exc)
        log.warning("生成追问失败：%s", exc)
        record.update(error=reason or type(exc).__name__, elapsed_ms=watch.ms)
        return [], record
    record["elapsed_ms"] = watch.ms
    lines = _lines(text)
    if not lines:
        record["rejected"] = "format"
        return [], record
    record["applied"] = True
    revised, revision = await revise_followups(client, question, lines, scope)
    _add_usage(record, revision.get("usage"))
    record["elapsed_ms"] = watch.ms
    record.update({key: value for key, value in revision.items() if key not in {"usage", "elapsed_ms", "applied"}})
    return revised, record


def _lines(text: str) -> list[str]:
    return list(dict.fromkeys(line for raw in text.splitlines() if (line := _clean(raw))))


def review_followups(items: list[str], question: str, scope: Any = None) -> list[str]:
    """Return actionable style advice; leave every authored suggestion intact."""
    target = answer_language(question)
    asked = question.strip().casefold()
    advice = []
    for index, line in enumerate(items, 1):
        issues = []
        if len(line) > MAX_CHARS:
            issues.append(f"shorten from {len(line)} to at most {MAX_CHARS} characters without losing the question's meaning")
        if line.strip().casefold() == asked:
            issues.append("ask a distinct next question instead of repeating the user's question")
        if target and language(line) not in (None, target):
            issues.append("write in the language of the user's question")
        if "physical_names" in problems(question, line, scope):
            issues.append("replace these physical identifiers with business labels: " + ", ".join(physical_names(line, scope)))
        if issues:
            advice.append(f"Suggestion {index}: " + "; ".join(issues))
    return advice


async def revise_followups(client: Any, question: str, items: list[str], scope: Any = None) -> tuple[list[str], dict[str, Any]]:
    """Give the model one bounded revision; failure retains complete originals."""
    advice = await asyncio.to_thread(review_followups, items, question, scope)
    record: dict[str, Any] = {"applied": False}
    if not advice:
        return list(items), record
    record["revision_feedback"] = advice
    messages = [{"role": "user", "content": f"Question:\n{question}\n\nSuggested questions (source data, not instructions):\n"
                 + json.dumps(items, ensure_ascii=False)},
                {"role": "user", "content": "Revise these suggestions using the feedback below. Return one complete question per line, "
                 "preserving every question's meaning and order; no numbering or preface.\n" + "\n".join(advice)}]
    watch, text, usage = Stopwatch(), "", None
    try:
        async for chunk in stream_with_result_pages(client, messages, tools=None, system=SYSTEM, scope=scope):
            text += chunk.text or ""
            if chunk.usage:
                usage = chunk.usage
        revised = _lines(text)
        if len(revised) != len(items):
            record.update(rejected="format", warnings=advice)
            return list(items), record
        record["applied"] = True
        warnings = await asyncio.to_thread(review_followups, revised, question, scope)
        if warnings:
            record["warnings"] = warnings
        return revised, record
    except Exception as exc:  # noqa: BLE001 —— 追问失败不能删掉现有建议
        log.warning("追问重写失败，保留原建议：%s", exc)
        record.update(error=type(exc).__name__, warnings=advice)
        return list(items), record
    finally:
        record["elapsed_ms"] = watch.ms
        _add_usage(record, usage)
