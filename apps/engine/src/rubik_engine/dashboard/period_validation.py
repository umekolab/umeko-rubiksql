"""Reject cross-series calendar labels; never repair executed frames or SQL."""

import re
from datetime import date, timedelta

from .data_rules import _floor_period, _next_period
from .models import DashboardBlock

_ISO = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")
_CHINESE_DATE = re.compile(r"(?<!\d)(\d{4})年(\d{1,2})月(\d{1,2})日")
_SHORT_RANGE = re.compile(r"^(\d{2}-\d{2})\s*(?:~|～|至|–|—|/)\s*(\d{2}-\d{2})$")
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_CALENDAR_PERIODS = (
    (r"(\d{4})-(\d{2})", "month", lambda m: date(int(m[1]), int(m[2]), 1)),
    (r"(\d{4})年(\d{1,2})月", "month", lambda m: date(int(m[1]), int(m[2]), 1)),
    (r"(\d{4})-?Q([1-4])", "quarter", lambda m: date(int(m[1]), 1 + (int(m[2]) - 1) * 3, 1)),
    (r"(\d{4})-?W(\d{2})", "week", lambda m: date.fromisocalendar(int(m[1]), int(m[2]), 1)),
)


def _date(value):
    try:
        return date.fromisoformat(str(value))
    except (ValueError, TypeError):
        return None


def _year_range(start, end, year):
    def shift(value, delta):
        try:
            return value.replace(year=value.year + delta)
        except ValueError:
            return value.replace(year=value.year + delta, day=28)
    delta = year - start.year
    return shift(start, delta), shift(end, delta)


def _bounds(value, first, last):
    """Only recognize unambiguous calendar values, never relative W01/month ordinals."""
    text = str(value).strip()
    dates = _ISO.findall(text)
    if dates:
        parsed = [_date(item) for item in dates]
        if any(item is None for item in parsed):
            raise ValueError("无效日历日期")
        return parsed[0], parsed[-1], len(parsed) > 1
    chinese_dates = _CHINESE_DATE.findall(text)
    if chinese_dates:
        parsed = [_date(f"{year}-{int(month):02d}-{int(day):02d}") for year, month, day in chinese_dates]
        if any(item is None for item in parsed):
            raise ValueError("无效日历日期")
        return parsed[0], parsed[-1], len(parsed) > 1
    match = _SHORT_RANGE.fullmatch(text)
    if match:
        candidates = []
        for year in range(first.year - 1, last.year + 1):
            a = _date(f"{year}-{match[1]}")
            b = _date(f"{year + int(match[2] < match[1])}-{match[2]}")
            if a and b:
                candidates.append((a, b, True))
        if not candidates:
            raise ValueError("无效日历区间")
        return max(candidates, key=lambda item: (min(item[1], last) - max(item[0], first)).days)
    for pattern, grain, build in _CALENDAR_PERIODS:
        match = re.fullmatch(pattern, text)
        if match:
            try:
                start = build(match)
                return start, _next_period(start, grain) - timedelta(days=1), True
            except ValueError as exc:
                raise ValueError("无效日历周期") from exc
    return None


def _calendar_cell(value):
    text = str(value).strip()
    return (_ISO.search(text) or _CHINESE_DATE.search(text) or _SHORT_RANGE.fullmatch(text) or
            any(re.fullmatch(pattern, text) for pattern, _grain, _build in _CALENDAR_PERIODS))


def validate_series_periods(block: DashboardBlock) -> None:
    """Check every calendar-valued column against its own series' declared scope.

    Explicit scopes cover arbitrary periods and labels. Legacy year-labelled
    comparisons derive their scopes from the block's existing current range.
    Boundary bucket starts and full natural boundary buckets remain legal.
    """
    data, encoding = block.data, block.encoding
    if not data.rows:
        return
    long = bool(encoding.series and encoding.series in data.columns)
    series_index = data.columns.index(encoding.series) if long else None
    metrics = {metric.field for metric in encoding.metrics}
    declared = {item.series: item for item in block.series_periods}
    if len(declared) != len(block.series_periods):
        raise ValueError("series_periods 的 series 必须唯一")
    if long:
        series = list(dict.fromkeys(str(row[series_index]) for row in data.rows))
        if len(series) < 2:
            return
        year_labels = [_YEAR.findall(label) for label in series]
        if not declared and (any(len(labels) != 1 for labels in year_labels) or
                             len({labels[0] for labels in year_labels}) < 2 or
                             not any(_calendar_cell(cell) for row in data.rows
                                     for i, cell in enumerate(row) if i != series_index)):
            return
    else:
        series = list(declared)
        metric_years = {metric.field: set(_YEAR.findall(metric.field + " " + metric.label)) for metric in encoding.metrics}
        years = set().union(*(values for values in metric_years.values() if len(values) == 1))
        calendar_fields = [field for i, field in enumerate(data.columns) if field not in metrics and
                           any(_calendar_cell(row[i]) for row in data.rows)]
        if not declared:
            if len(years) > 1 and calendar_fields:
                raise ValueError("宽表跨时间段结果日期校验失败；字段=" + repr(sorted(metrics)) +
                    "，日期字段=" + repr(calendar_fields) +
                    "；请声明 series_periods:[{series:数值列字段,start:该系列实际开始日期,end:该系列实际结束日期,"
                    "period_fields:[该系列对应的实际日期及周期标签列]}]，公共相对周序号保留原样。")
            return
        missing = sorted(field for field, values in metric_years.items() if len(values) == 1 and field not in declared)
        if len(years) > 1 and missing:
            raise ValueError(f"series={missing!r}，字段=series_periods，期望范围=分别声明这些宽表数值列的 start/end 和 period_fields")
        for label, spec in declared.items():
            if label not in metrics or label not in data.columns:
                raise ValueError(f"series={label!r}，字段=series_periods.series，期望范围=宽表实际数值列字段")
            absent = [field for field in spec.period_fields if field not in data.columns]
            if not spec.period_fields or absent:
                raise ValueError(f"series={label!r}，字段=period_fields，期望范围=该系列实际存在的日期及周期标签列；缺失={absent!r}")
        # A wide date column cannot silently stand for two different actual periods.
        owners = {}
        for label, spec in declared.items():
            for field in spec.period_fields:
                prior = owners.get(field)
                if prior and (prior.start, prior.end) != (spec.start, spec.end):
                    raise ValueError(f"series={label!r}，字段={field!r}，期望范围={spec.start} 至 {spec.end}；"
                                     f"该列已归属 series={prior.series!r} 的不同期间，须分别返回各系列自己的日期列")
                owners[field] = spec
    start, end = _date(block.value_handling.start), _date(block.value_handling.end)
    grain = block.value_handling.period_grain
    scopes = {}
    for label in series:
        spec = declared.get(label)
        if spec:
            first, last = _date(spec.start), _date(spec.end)
            if first is None or last is None or first > last:
                raise ValueError(f"series={label!r}，字段=series_periods，期望范围=有效且 start<=end 的 YYYY-MM-DD 日期")
            scopes[label] = (first, last, spec)
        elif start and end and start <= end and len(_YEAR.findall(label)) == 1:
            first, last = _year_range(start, end, int(_YEAR.findall(label)[0]))
            scopes[label] = (first, last, None)
        elif len(_YEAR.findall(label)) == 1:
            raise ValueError(f"series={label!r}，字段=series_periods，期望范围=为该时间系列声明真实 start/end，不能从缺失的本块期间推测")
    findings = {}
    def finding(label, field, message):
        findings.setdefault((label, field), message)

    row_scopes = ((str(row[series_index]), row) for row in data.rows) if long else (
        (label, row) for label in series for row in data.rows)
    for label, row in row_scopes:
        if label not in scopes:
            # Categorical series do not automatically imply period comparison.
            if declared:
                finding(label, "series_periods", f"series={label!r}，字段=series_periods，期望范围=为该 series 声明 start/end")
            continue
        first, last, spec = scopes[label]
        align = set(spec.alignment_fields if spec else [])
        invalid_align = [field for field in align if not re.search(r"align|对齐", field, re.I)]
        if invalid_align:
            finding(label, "alignment_fields", f"series={label!r}，字段={invalid_align!r}，期望范围=对齐坐标须在字段名中明确写明 align/对齐")
        selected_fields = set(data.columns) if long else set(spec.period_fields)
        anchor = None
        for i, field in enumerate(data.columns):
            if field not in selected_fields or field == encoding.series or field in align or row[i] is None:
                continue
            point = _date(row[i])
            if point and first <= point <= last:
                anchor = point
                break
        for i, field in enumerate(data.columns):
            if field not in selected_fields or field == encoding.series or field in align or row[i] is None:
                continue
            try:
                bounds = _bounds(row[i], first, last)
            except ValueError as exc:
                finding(label, field, f"series={label!r}，字段={field!r}，实际值={row[i]!r}，期望范围={first} 至 {last}；{exc}")
                continue
            if not bounds:
                continue
            a, b, is_span = bounds
            allowed_first = _floor_period(first, grain) if grain else first
            allowed_last = _next_period(_floor_period(last, grain), grain) - timedelta(days=1) if grain else last
            valid = (first <= a <= last) if not is_span else (a <= b and b >= first and a <= last and a >= allowed_first and b <= allowed_last)
            if not is_span and grain and a == allowed_first and spec is None:
                valid = True  # A natural-week start can precede a selected quarter.
            expected = f"{first} 至 {last}"
            # A row's period dimension must describe that row's own bucket,
            # including yearless labels; auxiliary peak/summary labels only need scope checks.
            period_fields = set(spec.period_fields if spec else []) | set(encoding.dimensions)
            if valid and is_span and grain and anchor and field in period_fields:
                bucket_start = _floor_period(anchor, grain)
                bucket_end = _next_period(bucket_start, grain) - timedelta(days=1)
                valid = (a, b) in {(bucket_start, bucket_end), (max(first, bucket_start), min(last, bucket_end))}
                expected += f"；该行周期 {max(first, bucket_start)} 至 {min(last, bucket_end)}（或完整自然周期）"
            if not valid:
                finding(label, field, f"series={label!r}，字段={field!r}，实际值={row[i]!r}，期望范围={expected}")
    if findings:
        raise ValueError("跨时间段结果日期校验失败；请修改 SQL 后重新查询并提交，程序不会改写结果。\n" + "\n".join(findings.values()))
