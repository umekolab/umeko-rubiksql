"""Concise Chinese validation details for public and model repair feedback.

These messages explain local output/argument validation with short submitted
value previews. They can be shown to the model, user or administrator; provider
failures still use the separate public error policy.
"""
from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

_ABSENT = object()
_TRUNCATED = "...（已截短）"
_TYPES = {
    "str": "字符串", "string": "字符串", "int": "整数", "integer": "整数",
    "float": "数字", "number": "数字", "bool": "布尔值（true 或 false）",
    "boolean": "布尔值（true 或 false）", "list": "数组", "array": "数组",
    "dict": "对象", "object": "对象", "null": "null", "tuple": "数组",
}
_APPLICATION_ERRORS = {
    "layout exceeds the twelve-column grid": ((), "布局超出 12 列网格；x + w 不能大于 12"),
    "result column names must be unique": (("columns",), "结果列名不能重复"),
    "result rows must match the columns": (("rows",), "每行的值个数必须与 columns 列数相同"),
    "trend fields are absent from the trend result": ((), "x 和 y 绑定的字段必须存在于趋势查询结果中"),
    "chart field is absent from the result": (("encoding",), "图表绑定的字段必须存在于真实结果列中"),
    "query source is absent from block sources": (("queries",), "查询的 source_id 必须在当前区块的 source_ids 中"),
    "trend query source is absent from block sources": (("trend_series", "query", "source_id"), "趋势查询的 source_id 必须在当前区块的 source_ids 中"),
    "plan requires blocks with unique IDs": (("blocks",), "blocks 必须包含区块，且每个区块的 id 不能重复"),
    "dashboard block IDs must be unique": (("blocks",), "blocks 中每个区块的 id 不能重复"),
    "block source is absent from dashboard sources": (("blocks",), "区块的数据源 source_ids 必须来自看板允许的数据源 source_ids"),
    "fill_periods requires period_field, period_grain, start and end": (("value_handling",), "fill_periods 必须同时提供 period_field、period_grain、start 和 end"),
    "Period field is absent from result": (("value_handling", "period_field"), "period_field 必须是结果中的真实列"),
    "Period start must not be after end": (("value_handling",), "start 不能晚于 end"),
    "Calendar range exceeds supported dates": (("value_handling",), "日历范围超出了支持的日期范围"),
    "Grouping field is absent from result": (("encoding", "dimensions"), "分组字段必须存在于结果列中"),
    "Declared grouping field is absent from the result": (("encoding", "dimensions"), "声明的分组字段必须存在于结果列中"),
    "Existing period falls outside the declared range": (("value_handling",), "结果中的时间超出了声明的 start 和 end 范围"),
    "Multiple rows in one period/group require explicit aggregation": (("encoding",), "同一时间和分组存在多行，请先在 SQL 中明确聚合"),
    "KPI aggregates must use zero=keep, not calendar fill_periods": (("value_handling", "zero"), "KPI 汇总必须使用 zero=keep，不能使用 fill_periods 补日历"),
    "An ungrouped KPI requires one aggregate row; declare dimensions for grouped KPIs": (("encoding", "dimensions"), "未分组的 KPI 必须只有一行汇总结果；分组 KPI 需要声明 dimensions"),
    "Declare one categorical/time axis; multiple dimensions with metric x/y are ambiguous": (("encoding",), "请声明一个分类或时间轴；多个维度与数值 x/y 同时使用时含义不明确"),
    "Declare plotted numeric fields in encoding.metrics with their units": (("encoding", "metrics"), "请在 encoding.metrics 中声明绘图的数值字段及其单位"),
    "series must identify a group, not a numeric metric": (("encoding", "series"), "series 必须是分组字段，不能是数值指标"),
    "Calendar period_field must be the encoded time axis, not an auxiliary date column": (("value_handling", "period_field"), "period_field 必须是图表绑定的时间轴，不能是辅助日期列"),
    "Multiple rows share the displayed group; aggregate in SQL or declare a distinct series/group": (("encoding",), "展示的同一分组存在多行，请在 SQL 中聚合，或明确不同的 series/分组"),
    "Contribution metric scale must be nonzero": (("encoding", "metrics"), "contribution 指标的 scale 不能为 0"),
    "intervals need an x-axis column in the block result": (("intervals",), "intervals 必须使用当前区块结果中的 x 轴列"),
    "interval start must not come after its end on the x axis": (("intervals",), "区间 start 在 x 轴上的位置不能晚于 end"),
    "trend rows must have one row per period; aggregate in SQL": (("trend",), "trend 每个时间段只能有一行，请先在 SQL 中聚合"),
    "Numeric month labels cannot identify a multi-year range": (("value_handling",), "纯数字月份不能区分跨年范围，请使用能确定年份的时间列"),
}


def _short(value: Any, limit: int) -> str:
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    return text if len(text) <= limit else text[:max(0, limit)] + _TRUNCATED


def _path(loc: Any) -> str:
    if isinstance(loc, str):
        return loc or "参数"
    result = ""
    for part in loc or ():
        if isinstance(part, int):
            result += f"[{part}]"
        elif re.fullmatch(r"[\w$]+", str(part)):
            result += ("." if result else "") + str(part)
        else:
            result += "[" + json.dumps(str(part), ensure_ascii=False) + "]"
    return result or "参数"


def _at(value: Any, loc: Any) -> Any:
    if isinstance(loc, str):
        loc = (loc,)
    for part in loc or ():
        try:
            value = value[part]
        except (KeyError, IndexError, TypeError):
            return _ABSENT
    return value


def _explanation(issue: dict) -> str:
    kind = str(issue.get("type", ""))
    context = issue.get("ctx") or {}
    message = str(issue.get("msg") or "参数不符合要求")
    if kind in {"missing", "required"}:
        return "缺少必填字段，请补上该字段"
    if kind in {"extra_forbidden", "additionalProperties", "unexpected_keyword_argument"}:
        return "不允许这个额外字段，请删除该字段或使用契约中的字段名"
    if kind in {"literal_error", "enum", "const"}:
        expected = context.get("expected", _ABSENT)
        if expected is not _ABSENT:
            choices = _short(expected, 500) if not isinstance(expected, str) else expected
            return f"只能是以下允许值：{choices}"
    if kind == "json_invalid":
        return "JSON 格式不正确；" + _json_reason(str(context.get("error", message)))
    base = kind.removesuffix("_type").removesuffix("_parsing")
    if base in _TYPES and (kind.endswith(("_type", "_parsing")) or context.get("expected_type")):
        return f"必须是{_TYPES[base]}" + ("，当前值无法解析为该类型" if kind.endswith("_parsing") else "")
    if kind == "type":
        wanted = context.get("expected_type", "契约要求的类型")
        if isinstance(wanted, list):
            wanted = "或".join(_TYPES.get(item, str(item)) for item in wanted)
        else:
            wanted = _TYPES.get(str(wanted), str(wanted))
        return f"必须是{wanted}"
    bounds = {
        "greater_than": ("必须大于", "gt"), "greater_than_equal": ("必须大于或等于", "ge"),
        "less_than": ("必须小于", "lt"), "less_than_equal": ("必须小于或等于", "le"),
        "minimum": ("必须大于或等于", "limit"), "maximum": ("必须小于或等于", "limit"),
        "exclusiveMinimum": ("必须大于", "limit"), "exclusiveMaximum": ("必须小于", "limit"),
    }
    if kind in bounds:
        label, key = bounds[kind]
        return f"{label}{context.get(key)}"
    if kind in {"too_short", "too_long", "minItems", "maxItems", "minLength", "maxLength"}:
        lower = kind in {"too_short", "minItems", "minLength"}
        key = "min_length" if lower else "max_length"
        limit = context.get(key, context.get("limit"))
        return f"长度{'至少' if lower else '最多'}为 {limit}"
    if kind in {"int_from_float", "finite_number"}:
        return "必须是整数，不能带小数" if kind == "int_from_float" else "必须是有限数字，不能是 NaN 或无穷大"
    if kind == "string_pattern_mismatch":
        return f"字符串格式不正确；要求匹配：{context.get('pattern', '')}"
    if kind == "union_tag_invalid":
        return f"类型标记不正确；允许的类型：{context.get('expected_tags', '')}"
    if kind == "union_tag_not_found":
        return f"缺少类型标记：{context.get('discriminator', '')}"
    # Keep application-specific requirements, stripping Pydantic's wrapper only.
    message = message.removeprefix("Value error, ")
    if message in _APPLICATION_ERRORS:
        return _APPLICATION_ERRORS[message][1]
    translations = {
        "code must be non-empty Python source": "code 必须是非空的 Python 代码字符串",
        "input_ids must be a list of saved result IDs": "input_ids 必须是已保存结果 ID 的数组",
        "citations must be a list of document references": "citations 必须是文档引用对象组成的数组",
        "document citations are unavailable in this question scope": "当前问题范围内不能使用文档引用 citations",
        "The selected frame has no complete saved input": "所选结果帧没有完整保存的输入，请选择已有的完整结果",
        "Python output must contain complete positional rows matching its columns": "Python 输出必须包含完整数据行，每行的值须与 columns 列一一对应",
        "Python output is incomplete; no sampled table was published": "Python 输出不完整，未发布采样表格，请返回完整结果",
        "read arguments must be an object": "续读参数必须是 JSON 对象",
    }
    return translations.get(message, message)


def format_issues(issues: list[dict], *, submitted: Any = _ABSENT,
                  max_errors: int = 6, max_value_chars: int = 20) -> str:
    """Show paths, Chinese requirements and bounded actual input values.

    Public errors and model repair turns share this presentation. The formatter
    does not repair input or change the caller's validation/retry policy.
    """
    count = len(issues)
    limit = max(1, max_errors)
    lines = [f"参数校验失败，共 {count} 项" + (f"，仅显示前 {limit} 项：" if count > limit else "：")]
    for index, issue in enumerate(issues[:limit], 1):
        loc = issue.get("loc", ())
        value = issue.get("input", _at(submitted, loc) if submitted is not _ABSENT else _ABSENT)
        message = str(issue.get("msg", "")).removeprefix("Value error, ")
        if message in _APPLICATION_ERRORS:
            suffix = _APPLICATION_ERRORS[message][0]
            prefix = (loc,) if isinstance(loc, str) else tuple(loc or ())
            if suffix and prefix[-len(suffix):] == suffix:
                suffix = ()
            loc = (*prefix, *suffix)
            affected = _at(value, suffix)
            if affected is not _ABSENT:
                value = affected
        explanation = _explanation(issue)
        if issue.get("type") in {"missing", "required"}:
            snippet = "未提供"
            if value is not _ABSENT:
                snippet += f"（所在对象：{_short(value, max_value_chars)}）"
        else:
            snippet = _short(value, max_value_chars) if value is not _ABSENT else "未提供"
        lines.append(f"{index}. {_path(loc)}：{explanation}；提交值：{snippet}")
    return "\n".join(lines)


def _json_reason(message: str) -> str:
    for source, translated in (
        ("Expecting property name enclosed in double quotes", "对象字段名必须使用双引号"),
        ("Expecting ':' delimiter", "字段名后缺少冒号"),
        ("Expecting ',' delimiter", "值之间缺少逗号，或括号未闭合"),
        ("Unterminated string", "字符串未闭合，请检查双引号"),
        ("Expecting value", "缺少合法的 JSON 值"),
        ("Extra data", "JSON 结束后还有多余内容"),
        ("Invalid \\escape", "字符串中有不合法的转义字符"),
        ("Invalid control character", "字符串中有未转义的控制字符"),
        ("EOF while parsing", "内容没有写完，字符串或括号未闭合"),
    ):
        if source in message:
            return translated
    return "请检查双引号、逗号和括号；具体原因：" + message


def _schema_issues(exc: Any) -> list[dict]:
    """Adapt a jsonschema-style error without requiring jsonschema as a dependency."""
    loc = tuple(exc.absolute_path)
    kind, expected, instance = exc.validator, exc.validator_value, exc.instance
    base = {"loc": loc, "type": kind, "msg": exc.message, "input": instance}
    if kind == "required" and isinstance(instance, dict):
        return [{**base, "loc": (*loc, key)} for key in expected if key not in instance]
    if kind == "additionalProperties" and isinstance(instance, dict) and isinstance(exc.schema, dict):
        properties, patterns = exc.schema.get("properties", {}), exc.schema.get("patternProperties", {})
        return [{**base, "loc": (*loc, key), "input": value}
                for key, value in instance.items()
                if key not in properties and not any(re.search(pattern, key) for pattern in patterns)] or [base]
    base["ctx"] = {"expected": expected, "expected_type": expected, "limit": expected}
    return [base]


def _plain_issues(exc: Exception, submitted: Any) -> list[dict]:
    message = str(exc)
    if isinstance(exc, (KeyError, IndexError)) and isinstance(submitted, dict) and "field" in submitted:
        return [{"loc": ("field",), "type": "value_error",
                 "msg": "读取路径不存在，请使用工具返回的 field 或 next_args 中的路径",
                 "input": submitted["field"]}]
    if message in _APPLICATION_ERRORS:
        loc = _APPLICATION_ERRORS[message][0]
        value = _at(submitted, loc)
        return [{"loc": loc, "type": "value_error", "msg": message,
                 "input": submitted if value is _ABSENT else value}]
    missing = re.search(r"missing \d+ required (?:positional|keyword-only) argument[s]?: (.+)", message)
    if missing:
        return [{"loc": (name,), "type": "missing", "msg": message}
                for name in re.findall(r"'([^']+)'", missing.group(1))]
    unexpected = re.search(r"unexpected keyword argument '([^']+)'", message)
    if unexpected:
        name = unexpected.group(1)
        return [{"loc": (name,), "type": "extra_forbidden", "msg": message,
                 "input": _at(submitted, (name,))}]
    # Existing product checks generally put the offending field first.
    field = re.match(r"([A-Za-z_]\w*(?:\[\d+\]|\.[A-Za-z_]\w*)*)\s+(?:必须|不能为空|需要|must\b)", message)
    loc = field.group(1) if field else ()
    value = _at(submitted, (loc,)) if loc else submitted
    if value is _ABSENT:
        value = submitted
    invalid_int = re.search(r"invalid literal for int\(\) with base \d+: (.+)", message)
    if invalid_int:
        message = "无法解析为整数，请使用不带小数的整数值"
        if isinstance(submitted, dict):
            for name, candidate in submitted.items():
                if repr(candidate) == invalid_int.group(1):
                    loc, value = (name,), candidate
                    break
    period_axis = re.fullmatch(r"Calendar period_field must be the encoded time axis, not an auxiliary date column; encoded time axis is (.+)", message)
    if period_axis:
        loc = ("value_handling", "period_field")
        supplied = _at(submitted, loc)
        correction = "period_field 必须是图表绑定的时间轴，不能是辅助日期列；当前实际绑定的时间轴列为 " + period_axis[1]
        if isinstance(supplied, str):
            correction += f"。把当前的 {supplied!r} 改成 {period_axis[1]}"
        correction += (
            "。fill_periods 要求该轴的值能确定真实日历期间；只改列名不能把分类标签变成日期。"
            "若保留分类标签轴，且 SQL 已返回完整期间，请在本次 finish 中显式提交 "
            "value_handling.zero='keep'。若仍需补日历，请让 encoding.x 与 period_field "
            "同时指向结果中可确定日期的同一列，并核对各 series 的 start/end 适用范围。"
            "请提交完整的 value_handling；省略该对象会沿用计划中的声明。"
        )
        return [{"loc": loc, "type": "value_error",
                 "msg": correction, "input": supplied}]
    dynamic = (
        (r"Invalid (?:or ambiguous )?(\w+) period: (.+)", ("value_handling",), "时间值格式不正确或含义不明确；请按声明的 period_grain 提供能确定日期的值"),
        (r"Unsupported period grain: (.+)", ("value_handling", "period_grain"), "不支持该时间粒度；只能使用 day、week、month、quarter 或 year"),
        (r"Unsupported period display: (.+)", ("value_handling", "period_field"), "不支持该时间值显示格式，请使用明确的日期格式"),
        (r"Metric fields absent from result: (.+)", ("encoding", "metrics"), "指标字段必须存在于真实结果列中"),
        (r"Numeric metric (.+) contains a non-finite or nonnumeric value; use NULL for an undefined ratio", ("encoding", "metrics"), "数值指标含有非数字或无穷大；未定义的比率请使用 NULL"),
        (r"Contribution total mismatch for (.+): (.+)", ("encoding", "metrics"), "contribution 指标之和与声明的总量不一致，请核对真实结果、scale 和总量"),
        (r"interval bounds must be actual values of x column (.+): (.+)", ("intervals",), "区间边界必须是当前结果 x 轴列中实际存在的值"),
        (r"trend value column (.+) must be numeric", ("trend", "y"), "趋势的 y 列必须是数字列"),
    )
    for pattern, affected, chinese in dynamic:
        if re.fullmatch(pattern, message):
            loc = affected
            candidate = _at(submitted, loc)
            if candidate is not _ABSENT:
                value = candidate
            message = chinese
            break
    return [{"loc": loc, "type": "value_error", "msg": message, "input": value}]


def format_validation_error(exc: Exception, *, submitted: Any = _ABSENT,
                            max_errors: int = 6, max_value_chars: int = 20,
                            json_location_separator: str = "，") -> str:
    """Explain field paths, requirements and short actual values in Chinese.

    ``submitted`` supplies values for Python argument errors and malformed JSON;
    Pydantic/jsonschema errors already carry their offending input values.
    The same details may be returned publicly or used in a model repair turn.
    """
    if str(exc).startswith(("参数校验失败，共 ", "参数不是合法 JSON：")):
        return str(exc)
    if isinstance(exc, json.JSONDecodeError):
        value = exc.doc if submitted is _ABSENT else submitted
        return (f"参数不是合法 JSON：第 {exc.lineno} 行{json_location_separator}第 {exc.colno} 列"
                f"（字符位置 {exc.pos}）：{_json_reason(exc.msg)}；"
                f"提交值：{_short(value, max_value_chars)}")
    if isinstance(exc, ValidationError):
        issues = exc.errors(include_input=True, include_url=False)
        located = []
        for issue in issues:
            data = issue.get("input")
            message = str(issue.get("msg", "")).removeprefix("Value error, ")
            if message == "block source is absent from dashboard sources" and isinstance(data, dict):
                invalid_sources = []
                for block_index, block in enumerate(data.get("blocks", [])):
                    sources = block.get("source_ids", []) if isinstance(block, dict) else getattr(block, "source_ids", [])
                    for source_index, source_id in enumerate(sources):
                        if source_id not in data.get("source_ids", []):
                            invalid_sources.append({"loc": (*issue["loc"], "blocks", block_index, "source_ids", source_index),
                                "type": "value_error", "msg": _APPLICATION_ERRORS[message][1], "input": source_id})
                if invalid_sources:
                    located.extend(invalid_sources)
                    continue
            located.append(issue)
        issues = located
    elif all(hasattr(exc, attr) for attr in ("absolute_path", "validator", "validator_value", "instance", "schema", "message")):
        issues = _schema_issues(exc)
    else:
        issues = _plain_issues(exc, submitted)
    # The sentinel is private; omit absent values rather than serializing it.
    for issue in issues:
        if issue.get("input") is _ABSENT:
            issue.pop("input")
    return format_issues(issues, submitted=submitted, max_errors=max_errors, max_value_chars=max_value_chars)
