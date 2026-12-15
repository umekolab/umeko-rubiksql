"""Calendar density and edge coverage facts, without choosing a display policy.

Draft bounds describe the requested calendar span. Paired SQL date MIN/MAX
add measured bounds for that query's scope, without modifying its result.
"""
from __future__ import annotations

from datetime import date, timedelta

from pydantic import ValidationError
import sqlglot
from sqlglot import exp

from .data_rules import _floor_period, _next_period, _parse_period
from .models import DashboardPlan, DashboardTemplate


GRAINS = ("day", "week", "month", "quarter", "year")


def period_coverage(first: date, last: date, grain: str) -> dict:
    """Describe inclusive edge coverage, without selecting a display policy."""
    if first > last:
        raise ValueError("period coverage requires ordered date bounds")

    def edge(value):
        start = _floor_period(value, grain)
        end = _next_period(start, grain) - timedelta(days=1)
        covered_start, covered_end = max(first, start), min(last, end)
        days = (covered_end - covered_start).days + 1
        full_days = (end - start).days + 1
        return {"period_start": start.isoformat(), "period_end": end.isoformat(),
                "covered_start": covered_start.isoformat(), "covered_end": covered_end.isoformat(),
                "covered_days": days, "full_days": full_days, "incomplete": days < full_days}

    return {"first_date": first.isoformat(), "last_date": last.isoformat(),
            "grain": grain, "first_period": edge(first), "last_period": edge(last)}


def queried_period_facts(sql: str, columns: list[str], rows: list) -> list[dict]:
    """Add calendar facts to paired date MIN/MAX observations from the same SQL.

    Match aggregate expressions, independently of physical names or SQL aliases.
    The original SQL result remains untouched and defines the observation scope.
    """
    if len(rows) != 1 or len(rows[0]) != len(columns):
        return []
    try:
        query = sqlglot.parse_one(sql)
    except sqlglot.errors.SqlglotError:
        return []
    if not isinstance(query, exp.Select) or query.args.get("group"):
        return []
    bounds = {}
    for index, projection in enumerate(query.expressions):
        aggregate = projection.unalias()
        if not isinstance(aggregate, (exp.Min, exp.Max)) or index >= len(columns):
            continue
        value = rows[0][index]
        try:
            # Date/time drivers may return timestamps, whereas numeric MIN/MAX
            # must never be interpreted as calendar observations.
            parsed = date.fromisoformat(str(value)[:10])
        except (TypeError, ValueError):
            continue
        operand = aggregate.this.sql()
        bounds.setdefault(operand, {})["first" if isinstance(aggregate, exp.Min) else "last"] = parsed
    facts = []
    for operand, pair in bounds.items():
        if "first" not in pair or "last" not in pair or pair["first"] > pair["last"]:
            continue
        try:
            coverage = {grain: period_coverage(pair["first"], pair["last"], grain) for grain in GRAINS}
        except OverflowError:
            continue
        facts.append({"date_expression": operand, "coverage_by_grain": coverage,
                      "basis": "实际日期来自这条 SQL 同一时间表达式的 MIN/MAX；范围和筛选以该 SQL 为准。首尾之间可能有缺失日期，覆盖天数表示日历跨度，不是有记录的不同日期数。"})
    return facts


def planning_period_facts(draft: DashboardPlan | dict) -> dict | None:
    """Expose partial calendar edges even when a draft already fits the preview."""
    try:
        plan = DashboardPlan.model_validate(draft)
    except (ValidationError, TypeError, ValueError):
        return None
    blocks = []
    for block in plan.blocks:
        if block.type not in {"line", "area", "bar", "kpi"}:
            continue
        policy = block.value_handling
        grain = block.trend.period_grain if block.type == "kpi" and block.trend else policy.period_grain
        if not grain:
            continue
        start = policy.start or plan.data_range.start
        end = policy.end or plan.data_range.end
        try:
            first, last = _parse_period(start, grain), _parse_period(end, grain)
            if len(end) != 10:
                last = _next_period(_floor_period(last, grain), grain) - timedelta(days=1)
            # A bucket label names a calendar period, while page bounds can
            # cut through that period. Keep the exact overlap as calendar facts.
            if plan.data_range.start:
                first = max(first, date.fromisoformat(plan.data_range.start))
            if plan.data_range.end:
                last = min(last, date.fromisoformat(plan.data_range.end))
            coverage = {key: period_coverage(first, last, key) for key in GRAINS}
        except (TypeError, ValueError, OverflowError):
            continue
        if not any(coverage[grain][edge]["incomplete"] for edge in ("first_period", "last_period")):
            continue
        blocks.append({"block_id": block.id, "declared_grain": grain,
                       "coverage_by_grain": coverage})
    if not blocks:
        return None
    return {"kind": "planned_period_coverage_facts", "blocks": blocks,
            "basis": "首尾日期来自草案声明的包含首尾日期范围，覆盖天数按日历计算。它们不是数据库 MIN/MAX 的测量，不能证明该范围内每天都有记录。周按周一至周日。",
            "action": "结合各比较期实际数据日期分别复核首尾周期。遵循已有的边界口径；尚未确定时，由你决定省略边界周期、在标题或图例标明不完整，或采用相同已覆盖天数的比较。同步统计口径、标题与 value_handling 的范围。保留整页请求范围；周期展示选择仅作用于相关趋势。程序只提供日期与天数事实，不选择方案。"}


def _calendar_positions(first: date, last: date, grain: str) -> int:
    """Count inclusive period buckets using the same floors as normalize_data."""
    start, end = _floor_period(first, grain), _floor_period(last, grain)
    if grain == "day":
        return (end - start).days + 1
    if grain == "week":
        return (end - start).days // 7 + 1
    months = (end.year - start.year) * 12 + end.month - start.month
    return months // {"month": 1, "quarter": 3, "year": 12}[grain] + 1


def planning_density_facts(template: DashboardTemplate | None, draft: DashboardPlan | dict) -> dict | None:
    """Report only drafts denser than their matched preview; leave validation to its owner."""
    if template is None:
        return None
    try:
        plan = DashboardPlan.model_validate(draft)
    except (ValidationError, TypeError, ValueError):
        # The caller still owns its ordinary validation/error response. A partial
        # function result must not be converted into a density-feedback round.
        return None

    from .template_reader import example_point_counts

    blocks = []
    for block, example in zip(plan.blocks, template.example.blocks):
        if block.type not in {"line", "area", "bar"} or example.type != block.type:
            continue
        policy = block.value_handling
        if not all((policy.period_grain, policy.start, policy.end)):
            continue
        try:
            first = _parse_period(policy.start, policy.period_grain)
            last = _parse_period(policy.end, policy.period_grain)
            if first > last:
                continue
            positions = {grain: _calendar_positions(first, last, grain) for grain in GRAINS}
        except (TypeError, ValueError, OverflowError):
            continue
        preview = example_point_counts(template, example)
        current = positions[policy.period_grain]
        if not preview or current <= max(preview.values()):
            continue
        blocks.append({
            "block_id": block.id,
            "template_block_id": example.id,
            "type": block.type,
            "declared_range": {"start": policy.start, "end": policy.end},
            "parsed_date_bounds": {"start": first.isoformat(), "end": last.isoformat()},
            "declared_grain": policy.period_grain,
            "planned_calendar_positions": current,
            "preview_points_per_line": preview,
            "calendar_positions_by_grain": positions,
        })
    if not blocks:
        return None
    return {
        "kind": "planned_density_facts",
        "basis": "calendar positions 是按草案声明的包含首尾日期范围及现有日历分桶契约计算的规划估计，不是 SQL 实际点数；各粒度都按相同日期端点计数，边界可落在不完整周期。",
        "blocks": blocks,
        "action": "这份模型草案尚未向用户确认，草案里的粒度和均线窗口不等于用户固定要求。模板首屏的点密度也是设计参考；均线或平滑只改变纵轴值，不会减少横轴时间点，不能代替点密度适配。请对照自己的草案与模板预览，在用户要求的完整范围内自行选择聚合粒度与平滑窗口，并同步 title、metric_definition、value_handling 及相关趋势定义。用户明确固定粒度时保留该要求。不要截取末尾若干期凑点数；程序只提供事实，不替你选择或改写。",
    }
