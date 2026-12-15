"""Label-aware numeric matching over the bounded, recorded model-visible tier."""
from __future__ import annotations

import bisect
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from functools import lru_cache

MATCHER_VERSION = 3
CATEGORIES = ("direct", "python", "derived", "ambiguous", "not_found")
NUMBER = re.compile(r"[-+−]?\d+(?:[,，]\d{3})*(?:\.\d+)?(?:[ \t]*[万亿])?(?:[ \t]*[%％])?")
_CITATION_MARK = re.compile(r"(?<!\\)\[([0-9]+)\](?!\()")
ID_COLUMN = re.compile(r"(?:^id$|_id$|[\u3400-\u9fff]id$|编号|序号|^rn$|^row_?number$)", re.I)
PERCENT_COLUMN = re.compile(r"percent|percentage|pct|占比|百分|比例|比率", re.I)
DECLINE = re.compile(r"减少|下降|降低|少了|降幅|decrease|decline|lower", re.I)


@lru_cache(maxsize=4096)
def _quantity(shown):
    clean = re.sub(r"\s|[,，]", "", str(shown)).replace("−", "-").replace("％", "%")
    percent = clean.endswith("%")
    clean = clean.rstrip("%")
    unit = clean[-1:] if clean[-1:] in {"万", "亿"} else ""
    clean = clean.rstrip("万亿")
    digits = len(clean.partition(".")[2])
    scale = Decimal(10000 if unit == "万" else 100000000 if unit == "亿" else 1)
    if percent:
        scale /= 100
    return Decimal(clean) * scale, scale / (10 ** digits)


def _numeric(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        if isinstance(value, str):
            if not re.fullmatch(r"\s*[-+−]?\d+(?:[,，]\d{3})*(?:\.\d+)?\s*[万亿]?\s*[%％]?\s*", value):
                return None
            result = _quantity(value)[0]
        else:
            result = Decimal(str(value))
        return result if result.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def _bounds(target, quantum):
    # Union of half-up rounding and truncation toward zero.
    return (target - quantum / 2, target + quantum) if target >= 0 else (target - quantum, target + quantum / 2)


def _matches(value, target, quantum):
    lo, hi = _bounds(target, quantum)
    return lo <= value < hi if target >= 0 else lo < value <= hi


@lru_cache(maxsize=2048)
def _exclusions(text):
    spans = []
    for pattern in (
        r"```[\s\S]*?(?:```|\Z)", r"~~~[\s\S]*?(?:~~~|\Z)", r"`[^`\n]*`",
        r"(?<!\d)(?:19|20)\d{2}[-/.年]\d{1,2}(?:[-/.月]\d{1,2}日?)?(?!\d)",
        r"(?<!\d)(?:19|20)\d{2}\s*年", r"(?<!\d)\d{1,2}:\d{2}(?::\d{2})?(?!\d)",
        r"(?i)(?:\b(?:year|FY|in|during)\s*[:：]?\s*|(?:年份|年度)\s*[:：]?\s*)(?:19|20)\d{2}(?!\d)",
        r"(?m)^\s*(?:#{1,6}\s+)?(?:19|20)\d{2}(?=\s*(?:$|[,，:：]))",
        r"(?<!\d)\d{1,2}\s*[点时]\s*(?:\d{1,2}\s*分)?(?:\d{1,2}\s*秒)?",
        r"\d{1,2}\s*月\s*\d{1,2}\s*[日号]", r"第\s*\d+\s*(?:步|名|位|个|条|章|节|次|页|项)",
        r"(?:步骤|step)\s*\d+",
        # A SQL fragment inside a fence cannot swallow prose after that fence
        # merely because its optional terminal semicolon was omitted.
        r"(?im)^\s*(?:SELECT|WITH|INSERT|UPDATE|DELETE|CREATE)\b(?:(?!^\s*(?:```|~~~))[^;])*(?:;|(?=^\s*(?:```|~~~))|\Z)",
        # A decimal at the start of an answer is a result, not a list marker.
        # Dot markers may adjoin prose, but cannot consume the decimal point.
        r"(?im)^\s*(?:\d+\.(?!\d)|\d+[)\u3001]|\(\d+\)|（\d+）)\s*", r"\b\d+(?:st|nd|rd|th)\b",
        # One mixed token is one identifier, including all of its digit runs.
        r"(?<![A-Za-z0-9_])[A-Za-z0-9_][A-Za-z0-9_.+/-]*[A-Za-z_][A-Za-z0-9_.+/-]*",
        r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_.+/-]*",
    ):
        spans.extend(m.span() for m in re.finditer(pattern, text))
    for m in re.finditer(r"\[[^\]\n]*\]\([^\n)]*\)", text):
        spans.append((m.start() + m.group().index("](") + 2, m.end()))
    return spans


def _sentence(text, start, end):
    left = max(text.rfind(mark, 0, start) for mark in ("\n", "。", "！", "？", ";", "；", "!", "?")) + 1
    ends = [pos for mark in ("\n", "。", "！", "？", ";", "；", "!", "?") if (pos := text.find(mark, end)) >= 0]
    return text[left:min(ends) + 1 if ends else len(text)].strip()


def _matching_context(text, start, sentence, *, target_only=False):
    left = text.rfind("\n", 0, start) + 1
    right = text.find("\n", start)
    line = text[left:right if right >= 0 else len(text)]
    if "|" not in line:
        if target_only:
            left_context = text[:start]
            left_edge = max(left_context.rfind(c) for c in ("\n", "，", ",", "。", "；", ";")) + 1
            match = NUMBER.match(text, start)
            end = match.end() if match else start
            right_edges = [p for c in ("\n", "，", ",", "。", "；", ";") if (p := text.find(c, end)) >= 0]
            return text[left_edge:min(right_edges) if right_edges else len(text)]
        return sentence
    column = text[left:start].count("|") - int(line.lstrip().startswith("|"))
    before = text[:left].splitlines()
    for index in range(len(before) - 1, -1, -1):
        if re.match(r"^\s*\|?\s*:?-{3,}", before[index]):
            if index:
                headings = before[index - 1].strip().strip("|").split("|")
                if 0 <= column < len(headings):
                    cells = line.strip().strip("|").split("|")
                    return headings[column].strip() + " " + (cells[column] if target_only and column < len(cells) else line)
            break
        if not before[index].strip() or "|" not in before[index]:
            break
    return line


def _identity(cell):
    return (cell.get("run_id"), cell.get("result_id") or cell.get("frame_id") or cell.get("call_id") or cell.get("sql"),
            cell.get("column"), cell.get("row_index"), str(cell.get("cell_value")), cell.get("source_type", "cell"))


@lru_cache(maxsize=8192)
def _tokens(text):
    # Keep orders_00 distinct from orders_01 and Chinese labels containing digits.
    return re.findall(r"[A-Za-z_][A-Za-z_0-9.-]*|[\u3400-\u9fff0-9]+", str(text).lower())


def _context_score(cell, context):
    return _score_fields(str(cell.get("column", "")), str(cell.get("row_context", "")),
                         str(cell.get("source_type", "")), context)


@lru_cache(maxsize=16384)
def _score_fields(column, row_context, source_type, context):
    context = context.lower()
    score = 0
    for field, value in (("column", column), ("row_context", row_context)):
        for token in _tokens(value):
            if len(token) > 1 and token in context:
                score += len(token) * (2 if field == "column" else 3)
    if re.search(r"行数|记录数|笔数|条数|总数|数量|count|records|rows", context, re.I):
        if re.search(r"count|数量|笔数|条数|行数|^n$", column, re.I) and not re.search(r"distinct|去重", column, re.I):
            score += 12
    if re.search(r"[%％]|占比|比例", context) and PERCENT_COLUMN.search(column):
        score += 12
    if re.search(r"差额|差值|相差|高出|多出|超出|少了|difference|diff", context, re.I) and re.search(r"diff|差", column, re.I):
        score += 12
    if source_type == "row_count" and re.search(r"行|条|个区域|地区|records|rows|regions", context, re.I):
        score += 20
    return score


def _identifier_allowed(cell, context):
    column = str(cell.get("column", ""))
    identifier = bool(cell.get("identifier") or ID_COLUMN.search(column))
    if not identifier:
        return True
    context = re.sub(r"第\s*[\d,，]+\s*(?:条|行|笔|步|个)", "", context)
    if re.search(r"\d[\d,，]*(?:\.\d+)?\s*(?:\*\*)?\s*(?:行|条|笔|元|天|[%％]|个区域|个地区)", context):
        return False
    if re.search(r"编号|序号|标识|identifier|\bid\b|_id\b", context, re.I):
        return True
    if re.search(r"account_id$", column, re.I) and re.search(r"账户\s*(?:为|是|[:：=])?\s*\d", context):
        return True
    if re.search(r"customer_id$", column, re.I) and re.search(r"客户\s*(?:为|是|[:：=])?\s*\d", context):
        return True
    if re.search(r"[\u3400-\u9fff]id$", column, re.I) and re.search(re.escape(column[:-2]) + r"\s*(?:为|是|[:：=])?\s*\d", context):
        return True
    return bool(column and len(column) > 2 and re.search(r"(?<![A-Za-z0-9_])" + re.escape(column) + r"(?![A-Za-z0-9_])", context, re.I))


def prepare_cells(cells):
    """Identify consecutive columns and coalesce repeated complete result identities."""
    groups = defaultdict(list)
    for cell in cells:
        key = (cell.get("run_id"), cell.get("result_id") or cell.get("frame_id") or cell.get("call_id") or cell.get("step"))
        groups[key].append(cell)
    aliases = {}
    seen_sql = {}
    for key, group in groups.items():
        columns = defaultdict(dict)
        for cell in group:
            value = _numeric(cell.get("cell_value"))
            if value is not None:
                columns[cell.get("column")][cell.get("row_index")] = value
        for column, values in columns.items():
            numbers = list(values.values())
            if len(numbers) >= 3 and all(v == v.to_integral_value() for v in numbers) and len(set(numbers)) == len(numbers) and max(numbers) - min(numbers) == len(numbers) - 1:
                for cell in group:
                    if cell.get("column") == column:
                        cell["identifier"] = True
        sql = group[0].get("sql")
        if not sql:
            continue
        signature = (sql, tuple(sorted((str(c.get("column")), c.get("row_index", -1), str(c.get("cell_value")), str(c.get("row_context", ""))) for c in group)))
        if signature in seen_sql:
            previous = seen_sql[signature]
            prior_order = max(c.get("read_order", c.get("step", 0)) for c in groups[previous])
            order = max(c.get("read_order", c.get("step", 0)) for c in group)
            latest, old = (key, previous) if order >= prior_order else (previous, key)
            aliases[old] = latest
            seen_sql[signature] = latest
        else:
            seen_sql[signature] = key
    return [c for key, group in groups.items() if key not in aliases for c in group]


def _prefer(cells, context, *, small=False, identifier_context=None):
    unique = {}
    for cell in cells:
        if not _identifier_allowed(cell, identifier_context if identifier_context is not None else context):
            continue
        regions = set(re.findall(r"[东西南北中][东西南北]?区", context))
        row_regions = set(re.findall(r"[东西南北中][东西南北]?区", str(cell.get("row_context", ""))))
        if len(regions) == 1 and row_regions and not regions.intersection(row_regions):
            continue
        key = _identity(cell)
        if key not in unique or cell.get("visibility") == "model" or cell.get("read_order", 0) > unique[key].get("read_order", 0):
            unique[key] = cell
    candidates = list(unique.values())
    if not candidates:
        return []
    if small:
        filtered = []
        comparison_numbers = {}
        for cell in candidates:
            # A line can describe two different accounts/transactions in two
            # clauses. Only the clause naming this identifier constrains its
            # row; metric values still use the complete table row/answer line.
            comparison = identifier_context if identifier_context is not None and (cell.get("identifier") or ID_COLUMN.search(str(cell.get("column", "")))) else context
            if comparison not in comparison_numbers:
                excluded = _exclusions(comparison)
                comparison_numbers[comparison] = [_quantity(m.group())[0] for m in NUMBER.finditer(comparison) if not any(a < m.end() and m.start() < b for a, b in excluded)]
            other = comparison_numbers[comparison]
            row_values = cell.get("row_values") or {}
            numeric = {_numeric(v) for v in row_values.values()} - {None}
            current = _numeric(cell.get("cell_value"))
            rest = [v for v in other if v != current]
            if not numeric or not rest or all(v in numeric for v in rest):
                filtered.append(cell)
        candidates = filtered
        if not candidates:
            return []
    best_context = max(_context_score(c, context) for c in candidates)
    candidates = [c for c in candidates if _context_score(c, context) == best_context]
    # Small detail values without label evidence stay ambiguous rather than
    # allowing a newer unrelated detail query to supply a definition.
    if not (small and best_context == 0):
        latest = max(c.get("read_order", c.get("step", 0)) for c in candidates)
        candidates = [c for c in candidates if c.get("read_order", c.get("step", 0)) == latest]
    return candidates


def _direct_value_matches(value, target, quantum, shown, context):
    if _matches(value, target, quantum):
        return "identity"
    if shown.rstrip().endswith(("%", "％")) and _matches(value / 100, target, quantum):
        return "percentage_points"
    if target >= 0 and DECLINE.search(context) and _matches(-value, target, quantum):
        return "decrease_magnitude"
    return None


def direct_candidates(item, cells, context, semantic=None):
    target, quantum = _quantity(item["shown"])
    candidates = []
    row_count_context = re.search(r"\d[\d,]*(?:\s*\*\*)?\s*(?:行|条|个区域|个地区|regions|rows|records)", context, re.I)
    for cell in cells:
        if not _identifier_allowed(cell, semantic or context):
            continue
        if cell.get("source_type") == "row_count" and not row_count_context:
            continue
        value = _numeric(cell.get("cell_value"))
        if value is None:
            continue
        transform = _direct_value_matches(value, target, quantum, item["shown"], context)
        if transform:
            candidates.append({**cell, **({"value_transform": transform} if transform != "identity" else {})})
    small = target == target.to_integral_value() and abs(target) <= 31
    return _prefer(candidates, context, small=small, identifier_context=semantic)


def _operations(context, shown):
    ops = []
    patterns = {
        "growth_rate": r"增长|增幅|降幅|同比|环比|growth|(?:高|低|下降|减少).*[%％]|increase|decrease|decline",
        "share": r"占比|占.*[%％]|份额|share|proportion|percentage of",
        "difference": r"相差|差额|差值|高出|多出|超出|少了|减少|晚.*天|difference|gap|higher by|lower by",
        "sum": r"合计|总计|共计|总和|sum|combined|total",
        "ratio": r"倍|比率|ratio|times",
    }
    for op, pattern in patterns.items():
        if re.search(pattern, context, re.I):
            ops.append(op)
    # A bare percent next to "高" describes growth, not an arbitrary ratio.
    if shown.endswith(("%", "％")) and re.search(r"高|低", context):
        if "growth_rate" not in ops:
            ops.append("growth_rate")
    return ops or ["difference", "sum"]


def _derive(target, quantum, cells, context, shown, semantic=None):
    grouped = defaultdict(list)
    for cell in cells:
        if cell.get("source_type") == "row_count" or not _identifier_allowed(cell, semantic or context):
            continue
        value = _numeric(cell.get("cell_value"))
        if value is not None:
            grouped[value].append(cell)
    values = sorted(grouped)
    formulas = {}
    operations = _operations(context, shown)
    decline = bool(DECLINE.search(context)) and target >= 0
    excluded = _exclusions(context)
    numeric_in_context = [_quantity(m.group())[0] for m in NUMBER.finditer(context)
                          if not any(a < m.end() and m.start() < b for a, b in excluded)]
    numeric_in_context = [v for v in numeric_in_context if v != target]

    def add(operation, operands, value, expression, alternatives=None):
        if not _matches(value, target, quantum) and not (decline and _matches(-value, target, quantum)):
            return
        key_op = "ratio" if operation in {"ratio", "share"} else operation
        key = (key_op, tuple(_numeric(c.get("cell_value")) for c in operands))
        formulas[key] = {"operation": operation, "expression": expression, "operands": operands, "value": float(value)}
        if alternatives and any(len(items) > 1 for items in alternatives):
            formulas[key]["operand_candidates"] = alternatives
            formulas[key]["distinct_operands"] = True

    for operation in operations:
        if operation in {"ratio", "share", "growth_rate"} and target == target.to_integral_value() and abs(target) <= 31:
            continue
        if operation == "sum":
            columns = defaultdict(dict)
            for value, items in grouped.items():
                for cell in items:
                    columns[(cell.get("run_id"), cell.get("result_id") or cell.get("frame_id"), cell.get("column"))][_identity(cell)] = (value, cell)
            for column in columns.values():
                if len(column) > 2:
                    parts = list(column.values())
                    add(operation, [p[1] for p in parts], sum(p[0] for p in parts), " + ".join(str(p[0]) for p in parts))
        for a in values:
            lo, hi = _bounds(target, quantum)
            if operation == "difference":
                low, high = a - hi, a - lo
            elif operation == "sum":
                low, high = lo - a, hi - a
            else:
                if operation == "growth_rate":
                    lo, hi = (1 - hi, 1 - lo) if decline else (lo + 1, hi + 1)
                if lo <= 0 <= hi:
                    continue
                low, high = sorted((a / lo, a / hi))
            for b in values[bisect.bisect_left(values, low):bisect.bisect_right(values, high)]:
                if operation in {"ratio", "share", "growth_rate"} and b == 0:
                    continue
                value = a - b if operation == "difference" else a + b if operation == "sum" else (b-a)/b if operation == "growth_rate" and decline else (a-b)/b if operation == "growth_rate" else a/b
                if not _matches(value, target, quantum) and not (decline and _matches(-value, target, quantum)):
                    continue
                if operation == "sum" and a > b:
                    continue
                if a == b:
                    unique = {_identity(c): c for c in grouped[a]}
                    ordered = sorted(unique.values(), key=lambda c: (_context_score(c, context), c.get("read_order", c.get("step", 0))), reverse=True)
                    if len(ordered) < 2:
                        continue
                    second_rank = (_context_score(ordered[1], context), ordered[1].get("read_order", ordered[1].get("step", 0)))
                    choices = [c for c in ordered if (_context_score(c, context), c.get("read_order", c.get("step", 0))) >= second_rank]
                    ca_list = cb_list = choices
                    ca, cb = ordered[:2]
                else:
                    ca_list = _prefer(grouped[a], context, identifier_context=semantic)
                    cb_list = _prefer(grouped[b], context, identifier_context=semantic)
                    if not ca_list or not cb_list:
                        continue
                    ca, cb = ca_list[0], cb_list[0]
                expr = f"{a} - {b}" if operation == "difference" else f"{a} + {b}" if operation == "sum" else f"({b} - {a}) / {b}" if operation == "growth_rate" and decline else f"({a} - {b}) / {b}" if operation == "growth_rate" else f"{a} / {b}"
                add(operation, [ca, cb], value, expr, [ca_list, cb_list])
    found = list(formulas.values())
    if found:
        def rank(formula):
            operands = formula["operands"]
            anchored = sum(_numeric(c.get("cell_value")) in numeric_in_context for c in operands)
            return (anchored, sum(_context_score(c, context) for c in operands), min(c.get("read_order", c.get("step", 0)) for c in operands))
        best = max(rank(f) for f in found)
        found = [f for f in found if rank(f) == best]
    return found


def citation_labels(citations):
    return frozenset(str(number) for citation in citations or () if isinstance(citation, dict)
                     and type(number := citation.get("number")) is int and number > 0)


def citation_spans(text, labels):
    if not labels:
        return []
    return [match.span() for match in _CITATION_MARK.finditer(text) if match[1].lstrip("0") in labels]


def eligible_numbers(text, question, *, citations=()):
    exclusions = _exclusions(text) + citation_spans(text, citations)
    asked = {_quantity(m.group())[0] for m in NUMBER.finditer(question)}
    output = []
    for match in NUMBER.finditer(text):
        start, end = match.span()
        shown = match.group().rstrip()
        end = start + len(shown)
        if any(a < end and start < b for a, b in exclusions) or _quantity(shown)[0] in asked:
            continue
        sentence = _sentence(text, start, end)
        output.append({"start": start, "end": end, "start_utf16": len(text[:start].encode("utf-16-le"))//2,
                       "end_utf16": len(text[:end].encode("utf-16-le"))//2, "shown": shown,
                       "sentence": sentence, "category": "not_found"})
    return output


def apply_direct(item, candidates):
    if len(candidates) > 1:
        item.update(category="ambiguous", candidates=candidates)
    elif candidates:
        item.update(category="python" if candidates[0].get("tool") == "run_python" else "direct", sources=candidates)


def match_numbers(text, question, cells, *, citations=()):
    cells = prepare_cells(cells)
    output = eligible_numbers(text, question, citations=citations)
    for item in output:
        context = _matching_context(text, item["start"], item["sentence"])
        semantic = _matching_context(text, item["start"], item["sentence"], target_only=True)
        for tier in ("model", "complete"):
            candidates = direct_candidates(item, [c for c in cells if c.get("visibility", "model") == tier], context, semantic)
            if candidates:
                apply_direct(item, candidates)
                break
        else:
            target, quantum = _quantity(item["shown"])
            formulas = _derive(target, quantum, [c for c in cells if c.get("visibility", "model") == "model"], context, item["shown"], semantic)
            if len(formulas) > 1 or any(f.get("operand_candidates") for f in formulas):
                item.update(category="ambiguous", candidates=[{"formula": f} for f in formulas])
            elif formulas:
                item.update(category="derived", formula=formulas[0])
                operands = formulas[0]["operands"]
                cells.append({**operands[0], "column": "linked_answer_number", "row_index": item["start"],
                              "cell_value": formulas[0]["value"], "row_context": context,
                              "linked_number": {"start": item["start"], "end": item["end"], "formula": formulas[0]}})
    return output
