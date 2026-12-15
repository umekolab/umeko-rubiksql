"""Numeric reproduction receipts from delivered records, without rewriting provenance.

Only saved result cells and knowledge/definition bodies are operands. A receipt
establishes numeric reproducibility, not the business meaning of the operands.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from decimal import Decimal, DecimalException, localcontext
import re


_TOKEN = re.compile(r"(?<![A-Za-z_\d.])[-+]?(?:\d{1,3}(?:[,，]\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?[千万亿]?[％%]?(?![A-Za-z_\d.])")
_SHOWN = re.compile(r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)([千万亿]?)(%?)")
_UNITS = {"": Decimal(1), "千": Decimal(1000), "万": Decimal(10000), "亿": Decimal(100000000)}
NUMERIC_RECEIPT_BASES = {"recorded_knowledge_numeric_value", "recorded_numeric_rounding", "recorded_one_step_arithmetic"}


def _parsed(value):
    if isinstance(value, bool) or value is None:
        return None
    text = re.sub(r"\s+", "", str(value).replace(",", "").replace("，", "").replace("％", "%"))
    match = _SHOWN.fullmatch(text)
    if not match:
        return None
    try:
        base = Decimal(match[1])
        scale = _UNITS[match[2]] / (100 if match[3] else 1)
        value = base * scale
        return (value, abs(Decimal(1).scaleb(base.as_tuple().exponent) * scale), "." in match[1]) if value.is_finite() else None
    except DecimalException:
        return None


def _records(chain):
    context = chain.get("model_led_context") or []
    if isinstance(context, dict):
        context = [context] if context.get("kind") else [node for group in context.values() if isinstance(group, list) for node in group]
    seen = set()
    for record in [*chain.get("nodes", []), *context]:
        if not isinstance(record, dict) or not record.get("id") or record["id"] in seen:
            continue
        seen.add(record["id"])
        yield record


def _operands(chain):
    seen = set()
    for record in _records(chain):
        kind, data = record.get("kind"), record.get("data") or {}
        source = data.get("source_node_id") or record["id"]
        common = {"source_id": source, "kind": kind}
        if kind in {"knowledge", "definition"}:
            common.update(knowledge_id=data.get("id") or record["id"], source=data.get("source") or data.get("origin"),
                          record_run_id=data.get("record_run_id"), table=data.get("table"), column=data.get("column"),
                          adopted=data.get("adopted") is True)
            for field in ("content", "description", "definition"):
                body = data.get(field)
                if not isinstance(body, str):
                    continue
                for token in _TOKEN.finditer(body):
                    parsed = _parsed(token.group())
                    key = (source, token.group(), token.start(), token.end())
                    if parsed and key not in seen:
                        seen.add(key)
                        prefix = body[:token.start()].rsplit("\n", 1)[-1]
                        role = "row_count" if re.fullmatch(r"Rows:\s*", prefix) or re.search(r'"n_rows"\s*:\s*$', prefix) else "value_frequency" if prefix.startswith("Values (") and re.search(r'"count"\s*:\s*$', prefix) else "body_value"
                        yield parsed[0], {**common, "field": field, "text_span": {"start": token.start(), "end": token.end()},
                                          "value": token.group(), "numeric_value": str(parsed[0]), "value_role": role}
        elif kind == "result":
            columns = data.get("columns") or []
            for field in ("rows", "sample_rows"):
                rows = data.get(field)
                if not isinstance(rows, list):
                    continue
                for row_index, row in enumerate(rows):
                    cells = [row.get(column) for column in columns] if isinstance(row, dict) and columns else list(row.values()) if isinstance(row, dict) else row if isinstance(row, (list, tuple)) else [row]
                    for column_index, value in enumerate(cells):
                        parsed = _parsed(value)
                        key = (source, row_index, column_index)
                        if parsed and key not in seen:
                            seen.add(key)
                            yield parsed[0], {**common, "row_index": row_index, "column_index": column_index,
                                              "column": columns[column_index] if column_index < len(columns) else None,
                                              "value": value, "numeric_value": str(parsed[0])}


def _rounding(answer, data, parsed):
    value, quantum, explicit_decimal = parsed
    start = data["start"]
    prefix = answer[max(0, start - 16):start]
    # An approximation marker must belong to this occurrence's immediate clause.
    prefix = re.split(r"[。；;\n|，,]", prefix)[-1]
    approximate = bool(re.search(r"(?:约|大约|大致|近似|approximately|approx\.?|about)\s*[*_`（(]*\s*$", prefix, re.I))
    tolerance = quantum / 2 if explicit_decimal or approximate else Decimal(0)
    return value, tolerance, {"mode": "ROUND_HALF_UP" if tolerance else "exact", "quantum": str(quantum),
                              "tolerance": str(tolerance), "explicit_decimal_precision": explicit_decimal,
                              "approximation_marker": approximate}


def _matches(value, target, tolerance):
    if value == target:
        return True
    # Half-up tie handling: the interval endpoint farther from zero is excluded.
    difference = value - target
    return abs(difference) < tolerance or (tolerance > 0 and abs(difference) == tolerance and
                                           ((target > 0 and difference < 0) or (target < 0 and difference > 0)))


def _ordinal_occurrence(answer, data):
    """A failed row-ordinal receipt cannot be rescued with measure arithmetic."""
    left = answer.rfind("\n", 0, data["start"]) + 1
    right = answer.find("\n", data["end"])
    line = answer[left:right if right >= 0 else len(answer)]
    cells = list(re.finditer(r"\|([^|]*)", line))
    if not cells or not (left + cells[0].start(1) <= data["start"] < data["end"] <= left + cells[0].end(1)):
        return False
    previous = answer[:left].splitlines()
    for preceding in reversed(previous):
        if not preceding.lstrip().startswith("|"):
            break
        first = preceding.split("|", 2)[1].strip().strip("*_` ").casefold()
        if first in {"排名", "序号", "名次", "rank", "no", "no.", "number"}:
            return True
    return False


def _compatible(left, right, operator):
    # Knowledge bodies contain many independent profiles. Do not manufacture an
    # arithmetic match by combining arbitrary numbers from unrelated profiles.
    if left["kind"] == right["kind"] == "result":
        return True
    if left["kind"] in {"knowledge", "definition"} and right["kind"] in {"knowledge", "definition"}:
        return (operator == "/" and left["source_id"] == right["source_id"] and
                left.get("value_role") == "value_frequency" and right.get("value_role") == "row_count")
    return operator == "/" and left["kind"] == "result" and right.get("value_role") == "row_count"


def _find_reproduction(operands, ordered, values, target, tolerance, allowed_operators, mentioned, grouped_average):
    for value, source in ordered[bisect_left(values, target - tolerance):bisect_right(values, target + tolerance)]:
        if tolerance and source["kind"] != "result":
            continue  # Approximate knowledge constants are too easy to match accidentally.
        if _matches(value, target, tolerance):
            return {"basis": "recorded_knowledge_numeric_value" if source["kind"] in {"knowledge", "definition"} else "recorded_numeric_rounding",
                    "source_id": source["source_id"], "sources": [source], "calculation": str(value), "reproduced_value": str(value)}
    low, high = target - tolerance, target + tolerance
    # Ratios precede other operations; exact reproductions are searched in a
    # separate pass before any approximate match, regardless of source ordering.
    for operator in ("/", "-", "+", "*"):
        if operator not in allowed_operators:
            continue
        for left, left_source in operands:
            if operator == "+":
                lower, upper = low - left, high - left
            elif operator == "-":
                lower, upper = left - high, left - low
            elif operator == "*" and left:
                lower, upper = sorted((low / left, high / left))
            elif operator == "/" and left and low * high > 0:
                lower, upper = sorted((left / low, left / high))
            else:
                continue
            for right, right_source in ordered[bisect_left(values, lower):bisect_right(values, upper)]:
                if left_source == right_source or not _compatible(left_source, right_source, operator) or (operator == "/" and not right):
                    continue
                if (operator == "/" and left_source["kind"] == right_source["kind"] == "result"
                        and (left_source["source_id"] != right_source["source_id"]
                             or left_source["row_index"] != right_source["row_index"])
                        and (grouped_average or not {left, right} <= mentioned)):
                    # Matching row offsets across results do not establish group correspondence.
                    continue
                if left_source["kind"] == "result" and right_source["kind"] != "result" and not ({left, right} <= mentioned):
                    continue
                try:
                    result = {"+": lambda: left + right, "-": lambda: left - right,
                              "*": lambda: left * right, "/": lambda: left / right}[operator]()
                except DecimalException:
                    continue
                if _matches(result, target, tolerance):
                    return {"basis": "recorded_one_step_arithmetic", "source_id": left_source["source_id"],
                            "sources": [left_source, right_source], "operator": operator,
                            "calculation": f"{left} {operator} {right}", "reproduced_value": str(result)}
    return None


def recorded_numeric_receipts(chain: dict, numbers: list[dict]) -> list[dict]:
    """Return one reproducible receipt per unresolved answer occurrence.

    Search is limited to direct recorded numbers or two recorded operands with
    one +, -, *, / operation; computed results never become new operands.
    """
    answer = chain.get("actual_answer_text", "")
    query_tables = {str(table).strip('"`[] ').lower().rsplit(".", 1)[-1] for record in _records(chain) if record.get("kind") == "sql"
                    for table in record.get("data", {}).get("tables", []) if isinstance(table, str)}
    operands = sorted(_operands(chain), key=lambda item: (
        item[1]["kind"] != "result", not item[1].get("adopted"),
        str(item[1].get("table") or "").lower().rsplit(".", 1)[-1] not in query_tables,
        item[1].get("value_role") != "row_count"))
    ordered = sorted(operands, key=lambda item: item[0])
    values = [item[0] for item in ordered]
    receipts = []
    with localcontext() as context:
        context.prec = 50
        for node in numbers:
            data = node["data"]
            parsed = _parsed(data.get("shown"))
            if not parsed or _ordinal_occurrence(answer, data):
                continue
            target, tolerance, rounding = _rounding(answer, data, parsed)
            base = {"number_node_id": node["id"], "value": str(data["shown"]),
                    "answer_span": {"start": data["start"], "end": data["end"]}, "rounding": rounding,
                    "numeric_reproduction_only": True, "not_a_business_semantics_verdict": True}
            sentence = str(data.get("sentence") or answer[max(0, data["start"] - 80):data["end"] + 40])
            mentioned = {parsed[0] for token in _TOKEN.finditer(sentence) if (parsed := _parsed(token.group()))}
            grouped_average = bool(re.search(r"平均|均值|客单|每单|每家|每店|元[/／](?:单|店)", sentence))
            receipt = _find_reproduction(operands, ordered, values, target, Decimal(0), {"+", "-", "*", "/"}, mentioned, grouped_average)
            if receipt is None and tolerance:
                allowed = set()
                if "%" in str(data["shown"]).replace("％", "%") or re.search(r"平均|均值|客单|每单|每家|每店|元[/／](?:单|店)|占比|比例|比率|百分比|除以|÷", sentence):
                    allowed.add("/")
                if re.search(r"差额|差值|相差|减去|减掉|减少额|增加额|净增|差距", sentence):
                    allowed.add("-")
                if re.search(r"合计|加上|相加|加总|总和|求和|\+", sentence):
                    allowed.add("+")
                if re.search(r"乘以|乘积|相乘|乘上|×", sentence):
                    allowed.add("*")
                receipt = _find_reproduction(operands, ordered, values, target, tolerance, allowed, mentioned, grouped_average)
            if receipt:
                kind = "已读知识值" if receipt["basis"] == "recorded_knowledge_numeric_value" else "已读记录的一步推算" if receipt.get("operator") else "返回值按回答精度舍入"
                receipt.update(base)
                if receipt.get("operator"):
                    symbols = {"/": "÷", "*": "×", "-": "−", "+": "+"}
                    left, right = receipt["sources"]
                    receipt["display_label"] = f"由 {left['numeric_value']} {symbols[receipt['operator']]} {right['numeric_value']} 推算"
                else:
                    receipt["display_label"] = kind + "：" + receipt["calculation"]
                receipt["source_label"] = "；".join(("知识 " + str(s["knowledge_id"]) + "（" + s["source_id"] + "）") if "knowledge_id" in s else
                                                    s["source_id"] + f" 第{s['row_index'] + 1}行第{s['column_index'] + 1}列" for s in receipt["sources"])
                receipts.append(receipt)
    return receipts
