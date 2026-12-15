"""回答核对：找出答案里由模型推算、而不是从结果帧里查出来的数字。"""

from __future__ import annotations

import json
import re
from typing import Any

from .tools import Frame
from .calculation_evidence import calculation_rows
from .number_matching import citation_spans

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
#: 数字后面紧跟的中文数量单位：「9,000 万」= 90000000
_UNITS = {"万": 1e4, "亿": 1e8}
_UNIT_AFTER = re.compile(r"\s*(万|亿)")
#: 算式里的运算符：「÷ 26 × 100」里的 100 是换算常数，不是查出来或推算出来的数
_OPERATOR_BEFORE = re.compile(r"[×xX*÷/]\s*$")
_OPERATOR_AFTER = re.compile(r"^\s*[×xX*÷/]")
#: 结构工具的返回（表行数、字段取值分布、字段说明）和 SQL 工具的返回（模型看到的首尾节选比结果帧多出末尾的行）：
#: 回答引用里面的数字有出处
_SOURCE_TOOLS = {"get_db_info", "get_tab_info", "get_col_info", "search_columns", "search_values",
                 "run_sql", "run_sql_base", "submit_final_sql", "save_sql_as_table"}
#: 区间的两端（「0–100 评分」「66–100 的区间」）：常是字段口径的说明，不是查出来或算出来的数
_RANGE = re.compile(r"\d[\d,]*(?:\.\d+)?\s*(?:–|—|~|～|至|到)\s*\d[\d,]*(?:\.\d+)?")
#: 有序列表的序号（行首「101. 」）
_LIST_MARKER = re.compile(r"(?m)^[ \t]*\d+\.[ \t]")


def _canonical(number: str) -> str:
    """按数值比较：去千分位、去小数尾零。`28,544.20` 与 `28544.2` 是同一个数。"""
    text = number.replace(",", "")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _extract_numbers(text: str) -> set[str]:
    return {_canonical(n) for n in _NUMBER.findall(text)}


def _tool_names(messages: list[dict[str, Any]]) -> dict[str, str]:
    names: dict[str, str] = {}
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                names[str(call.get("id") or "")] = str(call.get("function", {}).get("name") or "")
    return names


def _knowledge_numbers(messages: list[dict[str, Any]]) -> set[str]:
    """只认可真实知识工具消息中的数值单元格；正文/规则里的数字不是统计证据。

    从保存的完整 transcript 读取，因此澄清续跑也保留此前查询的统计依据。
    不把知识统计加入 SQL Frame，ask_user 仍必须提供真实业务查询证据。
    """
    names = _tool_names(messages)
    seen: set[str] = set()
    for message in messages:
        if message.get("role") != "tool" or names.get(str(message.get("tool_call_id") or "")) not in {"query_knowledge", "query_spec"}:
            continue
        try:
            result = json.loads(message.get("content") or "{}")
        except (TypeError, ValueError):
            continue
        if not isinstance(result, dict) or result.get("kind") != "knowledge" or result.get("error"):
            continue
        for row in result.get("rows") or []:
            values = row.values() if isinstance(row, dict) else row if isinstance(row, list) else []
            for value in values:
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    seen |= _extract_numbers(str(value))
    return seen


def _tool_numbers(messages: list[dict[str, Any]]) -> set[str]:
    """结构工具和 SQL 工具返回里的数字：表的行数（get_db_info 的 n_rows）、取值分布（get_col_info）、字段说明里的范围、
    探查 SQL 的结果（包括结果帧只留前 1000 行时，模型在首尾节选里看到的末尾几行）。"""
    names = _tool_names(messages)
    seen: set[str] = set()
    for message in messages:
        if message.get("role") == "tool" and names.get(str(message.get("tool_call_id") or "")) in _SOURCE_TOOLS:
            seen |= _extract_numbers(str(message.get("content") or ""))
    return seen


def _calculated_numbers(messages: list[dict[str, Any]]) -> set[str]:
    """Only successful result values count; input literals and error text do not."""
    names = _tool_names(messages)
    seen: set[str] = set()
    for message in messages:
        if message.get("role") != "tool" or names.get(str(message.get("tool_call_id") or "")) != "calculate":
            continue
        try:
            report = json.loads(message.get("content") or "{}")
        except (TypeError, ValueError):
            continue
        for row in calculation_rows(report):
            seen |= _extract_numbers(str(row["value"]))
    return seen


def _is_power_of_ten(value: str) -> bool:
    return re.fullmatch(r"10+", value) is not None


def _matches_rounded(value: float, decimals: int, scale: float, known: list[float]) -> bool:
    """答案里的数是某个有出处的数换单位、四舍五入后的写法（「1474～1554」← 1474.11、1553.97；「9,000 万」← 90000000）。"""
    return any(round(v / scale, decimals) == value for v in known)


def derived_numbers(answer: str, question: str, frames: dict[str, Frame], *, messages: list[dict[str, Any]] | None = None,
                    direct: bool = False, citations: frozenset[str] = frozenset()) -> list[str]:
    """找出问题、SQL 结果、结构工具返回和已执行知识查询的数值结果中均未出现的数字。

    direct：没有提交查询的直接回答（介绍这个库、说明答不了）。它引用的「750 位英雄、10 张表」来自结构工具
    返回的库表说明，不是模型推算的，任何工具返回里出现过的数字都算有出处。

    有出处的数换了单位或四舍五入（「约 9,000 万」「1474～1554 元之间」）、算式里的 10 的幂常数（「× 100」）、
    区间端点、编号里的数字、有序列表的序号都不算推算。
    """
    seen = _extract_numbers(question)
    if direct:
        names = _tool_names(messages or [])
        for message in messages or []:
            if message.get("role") == "tool" and names.get(str(message.get("tool_call_id") or "")) != "calculate":
                seen |= _extract_numbers(str(message.get("content") or ""))
    for frame in frames.values():
        # 「共 189 个」「列出前 1000 行」：结果帧的行数本身也是查出来的
        seen |= {str(frame.row_count), str(len(frame.rows))}
        for row in frame.rows:
            for cell in row:
                if cell is not None:
                    seen |= _extract_numbers(str(cell))
    seen |= _knowledge_numbers(messages or [])
    seen |= _tool_numbers(messages or [])
    seen |= _calculated_numbers(messages or [])
    known = [float(n) for n in seen if n]
    skip = [m.span() for m in _RANGE.finditer(answer)] + [m.span() for m in _LIST_MARKER.finditer(answer)]
    skip.extend(citation_spans(answer, citations))
    derived: set[str] = set()
    for match in _NUMBER.finditer(answer):
        value = _canonical(match.group())
        if value in seen or len(value.replace(".", "")) < 3:
            continue
        if any(start <= match.start() < end for start, end in skip):
            continue
        # 编号的一部分（TR499、TR501_14、1980s）
        before, after = answer[match.start() - 1 : match.start()], answer[match.end() : match.end() + 1]
        if re.fullmatch(r"[A-Za-z_]", before) or re.fullmatch(r"[A-Za-z_]", after):
            continue
        if _is_power_of_ten(value) and (_OPERATOR_BEFORE.search(answer[: match.start()]) or _OPERATOR_AFTER.match(answer[match.end():])):
            continue
        decimals = len(value.split(".")[1]) if "." in value else 0
        unit = _UNIT_AFTER.match(answer, match.end())
        scale = _UNITS[unit.group(1)] if unit else 1.0
        if _matches_rounded(float(value), decimals, scale, known):
            continue
        derived.add(value)
    return sorted(derived)
