"""Explain chart/column mismatches to the block's existing finish loop.

These checks never select fields, rewrite encodings, aggregate or alter rows.
Numeric dimensions (hours, period numbers and identifiers) remain valid.
"""
from __future__ import annotations

import json

from .data_rules import _numeric
from .models import BlockData, BlockPlan


def column_profiles(data: BlockData) -> list[dict]:
    """Observed result types and a few real values, not guessed database types."""
    profiles = []
    for index, name in enumerate(data.columns):
        values = [row[index] for row in data.rows if row[index] is not None]
        profiles.append({"field": name, "observed_types": sorted({type(value).__name__ for value in values}),
                         "samples": list(dict.fromkeys(values))[:3],
                         "numeric": bool(values) and all(_numeric(value) for value in values)})
    return profiles


def validate_chart_binding(data: BlockData, block: BlockPlan) -> None:
    """Check the roles actually consumed by the renderer; return facts on failure."""
    encoding = block.encoding
    metrics = {metric.field for metric in encoding.metrics}
    problems = []
    categories, measures = [], []
    needs = "度量列须为数值；维度与度量的角色须分开声明。"
    if block.type == "heatmap":
        needs = "热力图需要两个不同的维度轴 x、y[0]，以及数值颜色列 value；小时、星期等数字也可以是维度。"
        categories = [encoding.x, encoding.y[0] if len(encoding.y) == 1 else None]
        measures = [encoding.value]
        if not all(categories) or len(set(categories)) != 2:
            problems.append("热力图须明确两个不同的维度轴，y 只放一个维度列")
        if not encoding.value:
            problems.append("热力图缺少颜色度量 encoding.value")
    elif block.type in {"line", "area", "bar", "hbar", "pareto", "pie", "ring", "funnel", "radar", "boxplot", "candlestick", "waterfall"}:
        needs = "分类/时间轴使用维度列，数值轴使用数值度量列。hbar 若 x 为数值、y 为类别，须声明 orientation=horizontal；也可用 x=类别、y=度量。"
        horizontal = (block.type == "hbar" and encoding.orientation == "horizontal"
                      and encoding.x in metrics and len(encoding.y) == 1
                      and encoding.y[0] in encoding.dimensions)
        categories = [encoding.y[0] if horizontal else encoding.x or next(iter(encoding.dimensions), None)]
        measures = [encoding.x] if horizontal else encoding.y or ([encoding.value] if encoding.value else [m.field for m in encoding.metrics])
        if not categories[0]:
            problems.append("缺少分类/时间轴")
        ordered_fields = {"candlestick": ("open", "close", "low", "high"),
                          "boxplot": ("min", "q1", "median", "q3", "max")}.get(block.type)
        if ordered_fields and (len(encoding.y) != len(ordered_fields) or len(set(encoding.y)) != len(ordered_fields)):
            problems.append("encoding.y 必须按 " + "、".join(ordered_fields)
                            + f" 的顺序声明 {len(ordered_fields)} 个不同的真实数值列；不能依赖 SQL 结果列的位置")
    elif block.type == "scatter":
        needs = "散点图 x 与 y 都是数值坐标，可以把数值度量放在 x。"
        measures = [encoding.x, *encoding.y]
        if not encoding.y:
            problems.append("散点图缺少数值 y 坐标")
    elif block.type == "sankey":
        categories, measures = [encoding.source, encoding.target], [encoding.value]
        needs = "桑基图需要 source、target 两列节点，以及数值 value。"
    elif block.type in {"treemap", "sunburst"}:
        categories = [encoding.x or next(iter(encoding.dimensions), None)]
        measures = [encoding.value or next(iter(encoding.y), None) or next((metric.field for metric in encoding.metrics), None)]
        needs = "层级图需要节点维度和数值度量，parent 可以为空。"
    elif block.type in {"kpi", "gauge"}:
        measures = encoding.y or ([encoding.value] if encoding.value else [metric.field for metric in encoding.metrics])
    else:
        return
    if not measures:
        problems.append("缺少数值度量列")
    for field in categories:
        if not field:
            problems.append("缺少分类/节点列")
        elif field in metrics or field in measures:
            problems.append(f"分类/时间轴 {field} 同时被声明为度量，会把数值当作类别")
    if encoding.series and encoding.series in metrics:
        problems.append(f"series={encoding.series} 是度量，不能同时作为分组")
    for field in measures:
        if not field or field not in data.columns:
            problems.append(f"缺少真实数值列：{field}")
        elif any(row[data.columns.index(field)] is not None and not _numeric(row[data.columns.index(field)]) for row in data.rows):
            problems.append(f"数值位置 {field} 含非数值结果")
    if problems:
        raise ValueError(json.dumps({"error": "dashboard_chart_binding", "chart_kind": block.type,
            "problems": problems, "needs": needs, "columns": column_profiles(data),
            "action": "根据真实列的类型、样本和本块含义，自行修正 encoding 或查询后重新 finish；程序没有替你选列或改数据。"}, ensure_ascii=False))
