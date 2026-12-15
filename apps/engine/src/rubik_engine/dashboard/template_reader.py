"""Let the planner and block runs look at the template the user picked.

The template's example dashboard (header, filters, each block's encoding,
units, sample rows and one-line reading) is returned as text. The rendered
preview image of the same example is attached separately, because some
customer models cannot read images; the text alone stays complete.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

from .models import DashboardTemplate

TOOL_NAME = "read_dashboard_template"
PREVIEW_DIR = Path(__file__).with_name("previews")
#: Enough rows to show how values, labels and series look; the image shows the rest.
SAMPLE_ROWS = 12

TOOL = {"type": "function", "function": {
    "name": TOOL_NAME,
    "description": "查看用户所选看板模板的示例看板：页头、筛选标签、每块的类型、标题、位置、编码（字段、显示名、单位、换算、小数位、对比项）、"
                   "示例数据和每块下方的一句话解读；可用时还附上这张示例看板的预览图。示例数据是虚构的，只用来理解模板的样子。",
    "parameters": {"type": "object", "properties": {}, "required": []},
}}


def template_text(template: DashboardTemplate, *, image: bool) -> str:
    """Describe the text example and actual preview density, without user data."""
    example = template.example
    blocks = []
    for block in example.blocks:
        encoding = block.encoding.model_dump(exclude_defaults=True)
        if block.encoding.metrics:
            # Every display property of a metric matters, including the defaults.
            encoding["metrics"] = [metric.model_dump() for metric in block.encoding.metrics]
        item = {"id": block.id, "type": block.type, "title": block.title,
                "layout": block.layout.desktop.model_dump(), "encoding": encoding,
                "data": {"columns": block.data.columns, "rows": block.data.rows[:SAMPLE_ROWS],
                         "total_rows": len(block.data.rows)}}
        points = example_point_counts(template, block)
        if points:
            item["points_per_line"] = points
        if block.data_note.kind != "complete":
            item["data_note"] = {"kind": block.data_note.kind, "text": block.data_note.text}
        if block.intervals:
            item["intervals"] = [interval.model_dump() for interval in block.intervals]
        if block.trend is not None:
            item["trend"] = block.trend.model_dump()
        if block.insight:
            item["insight"] = block.insight
        if block.text:
            item["text"] = block.text
        blocks.append(item)
    body = {
        "template": {"id": template.id, "name": template.name, "scenario": template.scenario,
                     "approach": template.approach, "structure": template.structure},
        "page": {"title": example.title, "description": example.data_range.description,
                 "data_range": example.data_range.model_dump(),
                 "filters": example.data_range.filters, "theme": example.theme},
        "blocks": blocks,
        "notes": ["示例数字、名称、数据源都是虚构的，只用来说明模板长什么样。",
                  "points_per_line 来自模板实际预览的折线和指标卡迷你线；文字示例数据可能较短，data.total_rows 不是每条线的点数。",
                  "page.data_range 是示例期间，points_per_line 是该示例每条线的点数；结合用户完整期间比较密度，由模型选择实际粒度与平滑方式，不照抄示例日期或均线窗口。",
                  "显示值 = 原始值 × scale，按 decimals 保留小数，后面跟 unit；如 382000000 × 0.00000001 显示为 3.82 亿元。",
                  "预览图随后作为图片给出。" if image else "本次没有附带预览图，按上面的结构理解模板。"],
    }
    return json.dumps(body, ensure_ascii=False)


def line_point_counts(block) -> dict[str, int]:
    """Count distinct x positions per drawn series, rather than result rows."""
    if block.type == "kpi":
        trend = block.trend_series
        if trend is None:
            return {}
        data, x, series, labels = trend.data, trend.x, None, ["trend"]
    elif block.type == "pareto":
        # The renderer creates one cumulative-share line point per x category.
        data, x, series, labels = block.data, block.encoding.x, None, ["累计占比"]
    elif block.type in {"line", "area", "bar"}:
        data, x, series = block.data, block.encoding.x, block.encoding.series
        labels = block.encoding.y or [metric.field for metric in block.encoding.metrics]
    else:
        return {}
    if not x or x not in data.columns:
        return {}
    xi = data.columns.index(x)
    si = data.columns.index(series) if series and series in data.columns else None
    groups = {}
    for row in data.rows:
        for label in ([str(row[si])] if si is not None else labels):
            groups.setdefault(label, set()).add(row[xi])
    return {label: len(values) for label, values in groups.items()}


def example_point_counts(template: DashboardTemplate, block) -> dict[str, int]:
    # Generated from actual web fixture arrays by update_dashboard_preview_points.py.
    # The text example can use fewer rows than the rendered preview.
    counts = json.loads(Path(__file__).with_name("preview-point-counts.json").read_text(encoding="utf-8"))
    count = counts.get(template.id, {}).get(block.id)
    if isinstance(count, dict):
        return count
    if block.type == "kpi" and isinstance(count, int):
        return {"trend": count}
    return line_point_counts(block)


def density_feedback(template, plan, block, result) -> dict | None:
    """Facts for one model review; no density threshold or resampling policy."""
    if template is None:
        return None
    index = next((i for i, item in enumerate(plan.blocks) if item.id == block.id), None)
    if index is None or index >= len(template.example.blocks):
        return None
    example = template.example.blocks[index]
    if example.type != block.type:
        return None
    reference, actual = example_point_counts(template, example), line_point_counts(result)
    if not reference or not actual or max(actual.values()) <= max(reference.values()):
        return None
    return {"template_points_per_line": reference, "result_points_per_line": actual,
            "requested_range": plan.data_range.model_dump(),
            "template_range": template.example.data_range.model_dump(),
            "action": "本次线比对应模板示例更密。请比较示例期间与本块完整期间，结合用途决定聚合粒度；可重新聚合查询并同步 title、value_handling 或 trend.period_grain，同时保持本块已确认的指标和平滑定义一致。保留要求的范围，不截取最后若干期凑点数。若当前粒度确有必要，也可保留并再次 finish；程序不改选、不删点。"}


def preview_data_url(template_id: str) -> str | None:
    """The full rendered example page, or None when no image was bundled."""
    path = PREVIEW_DIR / f"tpl-{template_id}.png"
    if not path.is_file():
        return None
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def image_message(data_url: str, name: str) -> dict:
    """A user turn carrying the preview; tool messages stay plain text for every wire."""
    return {"role": "user", "content": [
        {"type": "text", "text": f"（系统附件，不是用户说的话）{TOOL_NAME} 返回的模板「{name}」示例看板预览图："},
        {"type": "image_url", "image_url": {"url": data_url}},
    ]}


def with_preview_images(messages: list[dict], data_url: str, name: str) -> list[dict]:
    """Insert the preview after each batch of tool results that answered a template read."""
    ids: set[str] = set()
    answered = False
    out: list[dict] = []
    for index, message in enumerate(messages):
        out.append(message)
        if message.get("role") == "assistant":
            ids = {call.get("id") for call in message.get("tool_calls") or []
                   if (call.get("function") or {}).get("name") == TOOL_NAME}
            answered = False
        elif message.get("role") == "tool":
            answered = answered or message.get("tool_call_id") in ids
            following = messages[index + 1] if index + 1 < len(messages) else None
            # After the whole batch of tool results: providers expect them contiguous.
            if answered and (following is None or following.get("role") != "tool"):
                out.append(image_message(data_url, name))
                answered = False
    return out


def rejects_image(exc: BaseException) -> bool:
    """A request-level rejection, which for a request that only added an image means no image input."""
    return getattr(exc, "status_code", None) in {400, 413, 415, 422}
