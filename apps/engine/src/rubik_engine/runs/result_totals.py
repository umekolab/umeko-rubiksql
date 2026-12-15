"""Describe result cardinality independently from preview rows and clipped cells."""
from __future__ import annotations

import re
from decimal import Decimal
from typing import Any


def total_text(frame: Any) -> str:
    if getattr(frame, "possibly_truncated", False):
        return f"已返回 {frame.row_count:,} 行，实际总数未知"
    if frame.row_count_exact:
        return f"共 {frame.row_count:,} 行"
    lower = frame.row_count_lower_bound if frame.row_count_lower_bound is not None else len(frame.rows)
    if frame.count_status == "timeout":
        seconds = f"{frame.count_timeout_seconds:g}" if frame.count_timeout_seconds is not None else "规定"
        return f"没能在 {seconds} 秒内算出总数，至少 {lower:,} 行"
    return f"总数未能算出，至少 {lower:,} 行"


# Match explicit result-total claims, not arbitrary numeric findings in a result.
_CLAIM = re.compile(
    r"(?P<prefix>(?:本次)?(?:查询(?:结果)?|结果)(?:已完成[，,]\s*)?\s*[:：]?\s*(?:共(?:有|计)?|总计|总共|返回|包含|有)\s*|"
    r"(?:共(?:有|计)?|总计|总共)\s*)"
    r"(?P<format>\*\*|__|`)?(?P<lower>至少\s*)?(?P<number>\d[\d,，]*(?:\.\d+)?)\s*"
    r"(?(format)(?P=format)?)\s*(?P<scale>万|亿)?\s*"
    r"(?P<unit>行(?:结果|数据|记录)?|条(?:记录|数据|结果))(?(format)(?P=format)?)",
    re.I,
)
_EN_CLAIM = re.compile(
    r"(?P<prefix>(?:query\s+(?:returned|returns)|(?:result\s+)?total(?:\s+of)?)\s*[:：]?\s*)"
    r"(?P<lower>at\s+least\s+)?(?P<number>\d[\d,]*(?:\.\d+)?)\s*(?P<unit>rows|records)\b", re.I,
)


def _has_result_scope(answer: str, match: re.Match[str]) -> bool:
    """A bare '共 N 行' only names the whole result in a total-summary context."""
    if re.match(r"(?:本次)?(?:查询|结果)|(?:query|result|total)\b", match["prefix"], re.I):
        return True
    # Keep standalone totals (including Markdown lists), but do not reinterpret
    # a sentence's named subgroup, time interval or parenthesis as the result.
    context = re.split(r"[。！？!?；;\n]", answer[:match.start()])[-1]
    context = context.lstrip(" \t\r*_-#>`")
    context = re.sub(r"^\d+[.)、]\s*", "", context)
    return bool(re.fullmatch(r"(?:至少\s*|at\s+least\s*)?", context, re.I))


def incorrect_total_spans(answer: str, frame: Any) -> list[tuple[int, int]]:
    """Only claims explicitly naming result rows are compared to final-query cardinality."""
    spans = []
    for pattern in (_CLAIM, _EN_CLAIM):
        for match in pattern.finditer(answer):
            if not _has_result_scope(answer, match):
                continue
            # An explicit source-table size is separate from this query's result.
            context = answer[max(0, match.start() - 80):match.start()]
            if re.search(r"(?:原表|源表|全表|整表|该表|此表|底表|数据表)(?:中)?\s*$", context):
                continue
            number = match["number"].replace(",", "").replace("，", "")
            scale = match.groupdict().get("scale")
            factor = {"万": 10_000, "亿": 100_000_000}.get(scale, 1)
            value = Decimal(number) * factor
            lower = bool(match["lower"]) or bool(re.search(r"至少\s*$|at\s+least\s*$", answer[max(0, match.start()-12):match.start()], re.I))
            known_lower = frame.row_count_lower_bound if frame.row_count_lower_bound is not None else len(frame.rows)
            if not frame.row_count_exact:
                valid = lower and value <= known_lower
            elif lower:
                valid = value <= frame.row_count
            elif scale:
                half_unit = Decimal(factor).scaleb(-len(number.partition(".")[2])) / 2
                valid = value - half_unit <= frame.row_count < value + half_unit
            else:
                valid = value == frame.row_count
            if not valid:
                spans.append(match.span())
    return sorted(set(spans))


def total_advice(answer: str, frame: Any) -> str:
    claims = [answer[start:end] for start, end in incorrect_total_spans(answer, frame)]
    if not claims:
        return ""
    return (f"请核对这些表述是否在说最终查询的总行数：{'；'.join(claims)}。"
            f"最终结果为「{total_text(frame)}」。如为分组或原表的数字，可保留并说明范围。由你决定是否调整正文。")
