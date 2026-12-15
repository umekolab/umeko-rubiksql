"""Advisory numeric diagnostics against this block's returned evidence.

Never generate, replace or suppress model prose. Matching is permissive about
written precision and equivalent units, but does not invent sums, differences,
business counts or ranks. A diagnostic is a review hint, not a truth verdict.
"""

from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, ROUND_HALF_UP, localcontext
import re
import unicodedata

from .models import DashboardBlock


_ARABIC = r"[+\-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+\-]?\d+)?"
_CHINESE = r"[正负]?[零〇一二两三四五六七八九十百千万亿]+(?:点[零〇一二两三四五六七八九]+)?"
_UNIT = r"(?:亿元|万元|美元|人民币|个百分点|百分点|百分比|percent|pct|ratio|USD|CNY|亿|万|元|%|pt|件|人|个|条|次|家|单|笔|台|吨|公斤|千克|公里|米|[A-Za-z]+)"
_MENTION = re.compile(
    rf"\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}}(?:[ T]\d{{1,2}}:\d{{2}}(?::\d{{2}})?)?"
    rf"|\d{{4}}[-/]\d{{1,2}}(?![-/\d])"
    rf"|\d{{4}}年(?:\d{{1,2}}月(?:\d{{1,2}}日)?)?"
    rf"|\d{{1,2}}:\d{{2}}(?::\d{{2}})?"
    rf"|[A-Za-z][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*"
    rf"|百分之{_CHINESE}"
    rf"|(?:{_ARABIC}|{_CHINESE})\s*{_UNIT}?",
    re.IGNORECASE,
)
_CN_DIGITS = dict(zip("零〇一二两三四五六七八九", [0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9]))
_MONEY = {"元": Decimal(1), "万": Decimal(10000), "万元": Decimal(10000),
          "亿": Decimal(100000000), "亿元": Decimal(100000000)}
_CURRENCY = {"元", "万元", "亿元"}
_MAGNITUDE = {"万", "亿"}
_PERCENT_UNITS = {"%", "percent", "percentage", "pct", "百分比", "百分数"}
_RATIO_UNITS = {"ratio", "比例", "比率"}
_RANK_FIELDS = {"rank", "ranking", "ordinal", "排名", "名次", "序号"}


def _normal(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("−", "-").replace("，", ",")


def _unit(text: str) -> str:
    unit = _normal(text).strip().lower()
    if unit in _PERCENT_UNITS:
        return "%"
    return {"个百分点": "pt", "百分点": "pt", "人民币": "元", "cny": "元", "usd": "美元"}.get(unit, unit)


def _unit_pattern(units=()) -> str:
    declared = "|".join(re.escape(unit) for unit in sorted(set(units), key=len, reverse=True) if unit)
    return f"(?:{declared}|{_UNIT})" if declared else _UNIT


def _declared_unit(metric, field: str) -> str:
    unit = _unit(metric.unit) if metric else ""
    if unit in _RATIO_UNITS and metric.scale == 100:
        return "%"
    if unit:
        return unit
    # Only explicit unit markers in a field/label imply a percentage. A bare
    # numeric `share` or `rate` column is insufficient evidence.
    label = f"{field} {metric.label if metric else ''}"
    if re.search(r"%|百分比|(?:^|[_\s(])(?:pct|percent|percentage)(?:$|[_\s)])", _normal(label), re.I):
        return "%"
    return ""


def _date_normal(text: str) -> str:
    """Canonicalize the same written date grain, without inferring a day."""
    def replace(match):
        year, month = match.group(1, 2)
        day = match[3] or match[4]
        if not 1 <= int(month) <= 12 or (day and not 1 <= int(day) <= 31):
            return match[0]
        return f"{year}-{int(month):02d}" + (f"-{int(day):02d}" if day else "")
    return re.sub(r"(?<![A-Za-z0-9_-])(\d{4})(?:年|[-/])(\d{1,2})(?:月(?:(\d{1,2})日)?|(?:[-/](\d{1,2}))?)(?![A-Za-z0-9_-])",
                  replace, text)


def _chinese_number(text: str) -> Decimal:
    sign = -1 if text.startswith("负") else 1
    text = text.lstrip("正负")
    whole, _, fraction = text.partition("点")
    if all(c in _CN_DIGITS for c in whole):
        value = int("".join(str(_CN_DIGITS[c]) for c in whole))
    else:
        total = section = digit = 0
        for char in whole:
            if char in _CN_DIGITS:
                digit = _CN_DIGITS[char]
            elif char in "十百千":
                section += (digit or 1) * {"十": 10, "百": 100, "千": 1000}[char]
                digit = 0
            elif char == "万":
                section = (section + digit) * 10000
                digit = 0
            elif char == "亿":
                total += (section + digit) * 100000000
                section = digit = 0
        value = total + section + digit
    decimal = "".join(str(_CN_DIGITS[c]) for c in fraction)
    return sign * Decimal(f"{value}.{decimal}" if decimal else value)


def _number(text: str, units=()) -> tuple[Decimal, str] | None:
    text = _normal(text).strip()
    unit_pattern = _unit_pattern(units)
    match = re.fullmatch(rf"({_ARABIC})\s*({unit_pattern})?", text, re.IGNORECASE)
    if match:
        return Decimal(match[1].replace(",", "")), _unit(match[2] or "")
    if text.startswith("百分之"):
        try:
            return _chinese_number(text[3:]), "%"
        except (ValueError, KeyError, InvalidOperation):
            return None
    match = re.fullmatch(rf"({_CHINESE})\s*({unit_pattern})?", text, re.IGNORECASE)
    if match:
        try:
            return _chinese_number(match[1]), _unit(match[2] or "")
        except (ValueError, KeyError, InvalidOperation):
            return None
    return None


def _rounded(value: Decimal, decimals: int, rounding=ROUND_HALF_UP) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = max(64, len(value.as_tuple().digits) + abs(value.adjusted()) + decimals + 8)
        return value.quantize(Decimal(1).scaleb(-decimals), rounding=rounding)


def _matches(mention: tuple[Decimal, str], candidates: list[tuple[Decimal, str, int | None]]) -> bool:
    number, unit = mention
    for value, candidate_unit, decimals in candidates:
        if unit == candidate_unit:
            comparable = value
        elif unit in _MONEY and candidate_unit in _MONEY and (
                unit in _MAGNITUDE or candidate_unit in _CURRENCY):
            comparable = value * _MONEY[candidate_unit] / _MONEY[unit]
        elif unit in _MAGNITUDE and not candidate_unit:
            comparable = value / _MONEY[unit]
        elif not unit and candidate_unit in _MAGNITUDE:
            comparable = value * _MONEY[candidate_unit]
        else:
            continue
        # The prose itself declares precision; chart encoding.decimals does not
        # require a caption in 万/亿 to have that same number of decimal places.
        precision = max(0, -number.as_tuple().exponent)
        # A rendered value is already rounded. It supports exact equivalents
        # (3.83亿元 == 38300万元), never a second rounding of that intermediate
        # result. Only actual returned values can be rounded to prose precision.
        if number == comparable or (decimals is None and any(
                number == _rounded(comparable, precision, rounding)
                for rounding in (ROUND_HALF_EVEN, ROUND_HALF_UP))):
            return True
    return False


def _evidence(block: DashboardBlock) -> tuple[list[tuple[Decimal, str, int | None]], list[str]]:
    metrics = {metric.field: metric for metric in block.encoding.metrics}
    dimensions = set(block.encoding.dimensions)
    cells = [(field, row[index]) for row in block.data.rows
             for index, field in enumerate(block.data.columns)]
    cells.extend(block.data_note.totals.items())
    candidates: list[tuple[Decimal, str, int | None]] = []
    labels: list[str] = []
    for field, cell in cells:
        if cell is None or isinstance(cell, bool):
            continue
        metric = metrics.get(field)
        if metric is not None:
            displayed = _displayed_metric(cell, metric)
            if displayed is not None:
                value, unit = displayed
                unit = _declared_unit(metric, field)
                candidates.append((value, unit, metric.decimals))
                candidates.append((value, "", metric.decimals))
                # Returned values, after the declared scale/unit conversion,
                # also support precision written by the model. Diagnostics do
                # not turn display rounding into a restriction on raw evidence.
                raw = _number(str(cell))[0] * Decimal(str(metric.scale))
                candidates.extend([(raw, unit, None), (raw, "", None)])
            continue
        if field in dimensions:
            labels.append(_date_normal(_normal(str(cell))))
            continue
        parsed = _number(str(cell))
        if parsed is None:
            if isinstance(cell, str) and _MENTION.search(_normal(cell)):
                labels.append(_date_normal(_normal(cell)))
            continue
        value, unit = parsed
        candidates.append((value, unit or _declared_unit(None, field), None))
    return candidates, sorted(set(labels), key=len, reverse=True)


def _displayed_metric(cell, metric) -> tuple[Decimal, str] | None:
    parsed = _number(str(cell)) if cell is not None and not isinstance(cell, bool) else None
    if parsed is None or parsed[1]:
        return None
    value, scale = parsed[0], Decimal(str(metric.scale))
    with localcontext() as ctx:
        ctx.prec = max(64, len(value.as_tuple().digits) + len(scale.as_tuple().digits) + metric.decimals + 8)
        displayed = _rounded(value * scale, metric.decimals)
    return displayed, _normal(metric.unit).strip()


def _mentions(text: str, *, with_context=False, units=()):
    pattern = re.compile(_MENTION.pattern.replace(_UNIT, _unit_pattern(units)), re.IGNORECASE) if units else _MENTION
    for match in pattern.finditer(text):
        token = match[0].strip()
        # Single characters in ordinary words (一致、一般、唯一) are not counts.
        if len(token) == 1 and token in _CN_DIGITS:
            before = text[match.start() - 1:match.start()] if match.start() else ""
            after = text[match.end():match.end() + 1]
            word_neighbor = any("\u4e00" <= char <= "\u9fff" for char in before + after)
            if word_neighbor and before != "第" and after not in set("个条倍年月日季次笔项家人天"):
                continue
        yield (token, match.start(), match.end()) if with_context else token


def _unsupported(line: str, candidates, labels, block: DashboardBlock) -> list[str]:
    normalized = _date_normal(_normal(line))
    for label in labels:
        normalized = re.sub(
            rf"(?<![\dA-Za-z第]){re.escape(label)}(?![\dA-Za-z]|{_UNIT})",
            "", normalized, flags=re.IGNORECASE)
    unsupported = []
    units = {unit for _, unit, _ in candidates if unit}
    for token, start, end in _mentions(normalized, with_context=True, units=units):
        parsed = _number(token, units)
        prefix, suffix = normalized[:start], normalized[end:]
        if prefix.endswith("第"):
            ranks = [row[index] for index, field in enumerate(block.data.columns)
                     if field.lower() in _RANK_FIELDS for row in block.data.rows]
            if parsed is None or parsed[1] or not any(_number(str(rank)) == parsed for rank in ranks):
                unsupported.append(token)
            continue
        count = re.search(r"(?:共|总共|返回)\s*$", prefix)
        # Count only this result's rows. A business noun such as 客户 requires
        # its own evidence; an unrelated numeric metric cannot prove the count.
        count_unit = (parsed and parsed[1] in {"个", "条"}) or re.match(r"(?:个|条|行)", suffix)
        if count and count_unit and (parsed is None or parsed[1] in {"", "个", "条"}):
            tail = (parsed[1] if parsed else "") + suffix
            scoped = re.match(r"(?:个|条|行)(?:结果|记录|数据)?(?:[。,.，、；;!！?？\s]|$)", tail)
            total = block.data_note.total_rows
            row_count = total if total is not None else len(block.data.rows)
            declared_count = parsed and parsed[1] and _matches(parsed, candidates)
            if parsed is None or not scoped or (parsed[0] != row_count and not declared_count):
                unsupported.append(token)
            continue
        # An immediately preceding, explicit direction gives an unsigned
        # quantity its sign. Units still have to match declared evidence;
        # this never infers a ratio from an untyped numeric column.
        direction = re.search(r"(下降|下跌|减少|降低|回落|增长|增加|上升|提升|上涨)\s*$", normalized[:start])
        if parsed is not None and direction:
            sign = -1 if direction[1] in {"下降", "下跌", "减少", "降低", "回落"} else 1
            number, unit = parsed
            explicit = token.startswith(("+", "-", "正", "负"))
            if explicit and number and (number > 0) != (sign > 0):
                parsed = None
            elif not explicit:
                parsed = (abs(number) * sign, unit)
        if parsed is None or not _matches(parsed, candidates):
            unsupported.append(token)
    return unsupported


def unsupported_numbers(caption: str, block: DashboardBlock) -> list[str]:
    """Return review hints without mutating ``caption`` or ``block``.

    Explicit returned totals/differences can match. Arithmetic over unrelated
    rows and business rankings/counts are not inferred; those remain advisory.
    """
    candidates, labels = _evidence(block)
    return [token for line in caption.splitlines() for token in _unsupported(line, candidates, labels, block)]
