"""Apply only the null/period policies and numeric relations a plan declares."""

import re
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from numbers import Real

from .models import BlockData, BlockPlan, DashboardBlock


def _numeric(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (str, Real, Decimal)):
        return False
    try:
        return Decimal(str(value)).is_finite()
    except InvalidOperation:
        return False


def _parse_period(value, grain: str, year: int | None = None) -> date:
    """Read calendar representations without treating an ISO date as a month."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"Invalid {grain} period: {value!r}")
    text = str(value)
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            return date.fromisoformat(text)
        if grain in {"month", "quarter", "year"} and re.fullmatch(r"\d{4}-\d{2}", text):
            return date.fromisoformat(text + "-01")
        if grain == "week" and re.fullmatch(r"\d{4}-W\d{2}", text):
            return date.fromisocalendar(int(text[:4]), int(text[-2:]), 1)
        if grain == "quarter" and re.fullmatch(r"\d{4}-Q[1-4]", text):
            return date(int(text[:4]), 1 + (int(text[-1]) - 1) * 3, 1)
        if grain == "year" and re.fullmatch(r"\d{4}", text):
            return date(int(text), 1, 1)
        if grain == "month" and year is not None and re.fullmatch(r"\d{1,2}", text):
            return date(year, int(text), 1)
    except ValueError as error:
        raise ValueError(f"Invalid {grain} period: {value!r}") from error
    raise ValueError(f"Invalid or ambiguous {grain} period: {value!r}")


def _floor_period(value: date, grain: str) -> date:
    if grain == "day":
        return value
    if grain == "week":
        return value - timedelta(days=value.weekday())
    if grain == "month":
        return value.replace(day=1)
    if grain == "quarter":
        return value.replace(month=1 + 3 * ((value.month - 1) // 3), day=1)
    if grain == "year":
        return value.replace(month=1, day=1)
    raise ValueError(f"Unsupported period grain: {grain}")


def _next_period(value: date, grain: str) -> date:
    if grain in {"day", "week"}:
        return value + timedelta(days=1 if grain == "day" else 7)
    months = {"month": 1, "quarter": 3, "year": 12}[grain]
    month_index = value.year * 12 + value.month - 1 + months
    return date(month_index // 12, month_index % 12 + 1, 1)


def _format_period(value: date, sample, grain: str, start: date, end: date):
    text = str(sample)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return value.isoformat()
    if re.fullmatch(r"\d{4}-\d{2}", text):
        return value.strftime("%Y-%m")
    if re.fullmatch(r"\d{4}-W\d{2}", text):
        iso_year, week, _ = value.isocalendar()
        return f"{iso_year:04}-W{week:02}"
    if re.fullmatch(r"\d{4}-Q[1-4]", text):
        return f"{value.year:04}-Q{(value.month - 1) // 3 + 1}"
    if grain == "year" and re.fullmatch(r"\d{4}", text):
        return value.year if isinstance(sample, int) else str(value.year)
    if grain == "month" and re.fullmatch(r"\d{1,2}", text):
        if start.year != end.year:
            raise ValueError("Numeric month labels cannot identify a multi-year range")
        if isinstance(sample, int):
            return value.month
        return str(value.month).zfill(len(text))
    raise ValueError(f"Unsupported period display: {sample!r}")


def normalize_data(data: BlockData, block: BlockPlan) -> BlockData:
    """Return new data with the plan's explicit null and calendar policies.

    Existing numbers and labels are preserved. Both missing periods and SQL
    NULLs use each metric's missing_value declaration, defaulting to no value.
    Legacy block-wide null=zero does not assign meaning to undeclared metrics.
    """
    columns = data.columns
    metric_fields = {metric.field for metric in block.encoding.metrics}
    absent = metric_fields - set(columns)
    if absent:
        raise ValueError(f"Metric fields absent from result: {sorted(absent)}")
    metric_indices = {columns.index(field) for field in metric_fields}
    for index in metric_indices:
        if any(row[index] is not None and not _numeric(row[index]) for row in data.rows):
            raise ValueError(f"Numeric metric {columns[index]} contains a non-finite or nonnumeric value; use NULL for an undefined ratio")
    zero_indices = {
        columns.index(metric.field) for metric in block.encoding.metrics
        if metric.missing_value == "zero"
    }
    policy = block.value_handling
    rows = []
    excluded_rows = []
    for original in data.rows:
        row = list(original)
        if policy.null == "exclude" and any(row[index] is None for index in metric_indices):
            excluded_rows.append(row)
            continue
        for index in zero_indices:
            if row[index] is None:
                row[index] = 0
        rows.append(row)
    if policy.zero != "fill_periods":
        return BlockData(columns=list(columns), rows=rows)
    if not all([policy.period_field, policy.period_grain, policy.start, policy.end]):
        raise ValueError("fill_periods requires period_field, period_grain, start and end")
    if policy.period_field not in columns:
        raise ValueError("Period field is absent from result")
    grain = policy.period_grain
    start = _floor_period(_parse_period(policy.start, grain), grain)
    end = _floor_period(_parse_period(policy.end, grain), grain)
    if start > end:
        raise ValueError("Period start must not be after end")
    timeline = []
    period = start
    while True:
        timeline.append(period)
        if period == end:
            break
        try:
            period = _next_period(period, grain)
        except (ValueError, OverflowError) as error:
            raise ValueError("Calendar range exceeds supported dates") from error
    period_index = columns.index(policy.period_field)
    group_fields = list(dict.fromkeys([
        field for field in block.encoding.dimensions + [block.encoding.series]
        if field and field != policy.period_field and field not in metric_fields
    ]))
    if any(field not in columns for field in group_fields):
        raise ValueError("Grouping field is absent from result")
    group_indices = [columns.index(field) for field in group_fields]
    groups = {}
    group_samples = {}
    # Excluded real observations remain period markers so zero-filling cannot
    # silently replace a deliberately excluded NULL observation with a zero.
    observations = [(row, False) for row in rows] + [(row, True) for row in excluded_rows]
    for row, excluded in observations:
        key = tuple(row[index] for index in group_indices)
        bucket = _floor_period(_parse_period(row[period_index], grain, start.year), grain)
        if not start <= bucket <= end:
            raise ValueError("Existing period falls outside the declared range")
        group = groups.setdefault(key, {})
        group_samples.setdefault(key, row[period_index])
        if bucket in group:
            raise ValueError("Multiple rows in one period/group require explicit aggregation")
        group[bucket] = None if excluded else row
    if not observations and not group_indices:
        groups[()] = {}
    filled = []
    for key, existing in groups.items():
        sample = group_samples.get(key, policy.start)
        # Validate ambiguous month styles even when no row needs to be inserted.
        _format_period(start, sample, grain, start, end)
        for period in timeline:
            if period in existing:
                if existing[period] is not None:
                    filled.append(existing[period])
                continue
            row = [None] * len(columns)
            row[period_index] = _format_period(period, sample, grain, start, end)
            for index, val in zip(group_indices, key):
                row[index] = val
            for index in zero_indices:
                row[index] = 0
            filled.append(row)
    return BlockData(columns=list(columns), rows=filled)


def validate_display_grain(data: BlockData, block: BlockPlan) -> None:
    """Reject ambiguous plotting/period roles through the existing finish loop.

    Do not choose a dimension, sum measures or rewrite rows on the model's
    behalf. SQL/encoding must declare the actual grain before publication.
    """
    encoding = block.encoding
    metrics = {metric.field for metric in encoding.metrics}
    policy = block.value_handling
    if block.type == "kpi":
        if policy.zero == "fill_periods":
            raise ValueError("KPI aggregates must use zero=keep, not calendar fill_periods")
        keys = encoding.dimensions
        if data.rows and not keys and len(data.rows) != 1:
            raise ValueError("An ungrouped KPI requires one aggregate row; declare dimensions for grouped KPIs")
    elif block.type in {"line", "area", "bar", "hbar", "pareto"}:
        dimensions = [field for field in encoding.dimensions if field not in metrics]
        if block.type == "hbar" and len(encoding.y) == 1 and encoding.y[0] in dimensions and encoding.x in metrics:
            category = encoding.y[0]
            plotted = [encoding.x]
        else:
            category = encoding.x if encoding.x and encoding.x not in metrics else dimensions[0] if len(dimensions) == 1 else None
            plotted = encoding.y or [metric.field for metric in encoding.metrics]
        if not category:
            raise ValueError("Declare one categorical/time axis; multiple dimensions with metric x/y are ambiguous")
        if not plotted or any(field not in metrics for field in plotted):
            raise ValueError("Declare plotted numeric fields in encoding.metrics with their units")
        if encoding.series in metrics:
            raise ValueError("series must identify a group, not a numeric metric")
        if policy.zero == "fill_periods" and policy.period_field != category:
            raise ValueError("Calendar period_field must be the encoded time axis, not an auxiliary date column"
                             f"; encoded time axis is {category!r}")
        keys = [category] + ([encoding.series] if encoding.series else [])
    else:
        return
    if any(field not in data.columns for field in keys):
        raise ValueError("Declared grouping field is absent from the result")
    indices = [data.columns.index(field) for field in keys]
    seen = set()
    for row in data.rows:
        key = tuple(str(row[index]) if row[index] is not None else "" for index in indices)
        if key in seen:
            raise ValueError("Multiple rows share the displayed group; aggregate in SQL or declare a distinct series/group")
        seen.add(key)


def validate_numeric_relations(block: DashboardBlock) -> None:
    """Check only contribution totals explicitly supplied in data_note.totals.

    Values use raw-data units. Half of the final displayed decimal, translated
    through the metric's scale, is the allowed total rounding difference.
    Captions and other totals do not imply an arithmetic relationship.
    """
    for metric in block.encoding.metrics:
        if metric.role != "contribution" or metric.field not in block.data_note.totals:
            continue
        total = block.data_note.totals[metric.field]
        index = block.data.columns.index(metric.field)
        values = [row[index] for row in block.data.rows]
        if not _numeric(total) or not values or not all(_numeric(value) for value in values):
            continue
        if metric.scale == 0:
            raise ValueError("Contribution metric scale must be nonzero")
        tolerance = Decimal("0.5") * Decimal(10) ** (-metric.decimals) / abs(Decimal(str(metric.scale)))
        actual = sum((Decimal(str(value)) for value in values), Decimal(0))
        if abs(actual - Decimal(str(total))) > tolerance:
            raise ValueError(
                f"Contribution total mismatch for {metric.field}: {actual} != {total}"
            )


def validate_intervals(block: DashboardBlock) -> None:
    """Highlighted intervals mark a stretch of real x-axis values; they are never invented.

    Both ends must be values present in the block's x column so the renderer can shade
    exactly the published categories, and the start must not come after the end.
    """
    if not block.intervals or block.status != "ready":
        return
    field = block.encoding.x or (block.encoding.dimensions[0] if block.encoding.dimensions else None)
    if not field or field not in block.data.columns:
        raise ValueError("intervals need an x-axis column in the block result")
    index = block.data.columns.index(field)
    values = [str(row[index]) for row in block.data.rows if row[index] is not None]
    for interval in block.intervals:
        missing = [bound for bound in (interval.start, interval.end) if bound not in values]
        if missing:
            raise ValueError(f"interval bounds must be actual values of x column {field}: {', '.join(missing)}")
        if values.index(interval.start) > len(values) - 1 - values[::-1].index(interval.end):
            raise ValueError("interval start must not come after its end on the x axis")


def validate_trend(block: DashboardBlock) -> None:
    """A KPI trend line plots one numeric value per period from its own executed query."""
    series = block.trend_series
    if series is None:
        return
    if series.x not in series.data.columns or series.y not in series.data.columns:
        raise ValueError("trend fields are absent from the trend result")
    index = series.data.columns.index(series.y)
    if not all(row[index] is None or _numeric(row[index]) for row in series.data.rows):
        raise ValueError(f"trend value column {series.y} must be numeric")
    x = series.data.columns.index(series.x)
    keys = [str(row[x]) for row in series.data.rows]
    if len(set(keys)) != len(keys):
        raise ValueError("trend rows must have one row per period; aggregate in SQL")
