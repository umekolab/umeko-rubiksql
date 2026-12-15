"""Read the permitted catalog and return evidence about drafted metric inputs."""

import logging

from ..hb.main_runtime import relation_id
from ..hb.projected_rows import source_rows

log = logging.getLogger(__name__)


def source_catalog(source) -> list[dict]:
    tables = source.visible_tables
    cards = {relation_id(table): {"name": source.relation_name(table), "column_count": table.columns}
             for table in tables}
    if not cards:
        return []
    try:
        columns = source_rows(source.ws, source.ws.entities.Column, source.id,
                              ["table_name", "name", "datatype_orig", "desc"],
                              equal={"disabled": False}, members={"table_name": set(cards)})
    except Exception:
        log.warning("Dashboard planner could not read column catalog for %s", source.id, exc_info=True)
        return list(cards.values())

    for card in cards.values():
        card["columns"] = []
    for column in columns:
        card = cards.get(column["table_name"])
        if card is not None and column["name"]:
            card["columns"].append({"name": column["name"], "type": column.get("datatype_orig") or "",
                                    "description": column.get("desc") or ""})
    return list(cards.values())


def _input_findings(block: dict, sources: dict, rule_titles: dict) -> list[dict]:
    findings = []
    for reference in block.get("metric_inputs", ()):
        source_id = reference["source_id"]
        source = sources.get(source_id)
        if source is None:
            findings.append({"input": reference, "finding": "来源未出现在本次读取的数据源目录里"})
            continue
        table, field, rule = (reference.get(key) for key in ("table", "field", "rule"))
        if table:
            match = source.get(table)
            if match is None:
                findings.append({"input": reference, "finding": "当前可用表目录中无同名表"})
            elif field and "columns" in match and all(column["name"] != field for column in match["columns"]):
                findings.append({"input": reference, "finding": "已读取的该表字段目录中无同名字段"})
        if rule and rule not in rule_titles.get(source_id, ()):
            findings.append({"input": reference, "finding": "本次取得的规则中未见同名规则，检索未命中不等于规则不存在"})
    return findings


def planning_input_facts(draft: dict, knowledge: dict) -> dict | None:
    """The model alone decides whether to keep a block or submit another metric."""
    sources = {source["id"]: {table["name"]: table for table in source["tables"]}
               for source in knowledge.get("sources", ())}
    rule_titles = {entry["source_id"]: {row.get("title") for row in entry.get("rules", ()) if isinstance(row, dict)}
                   for entry in knowledge.get("retrieved_rules", ())}
    blocks = []
    checks = []
    for block in draft["blocks"]:
        if block.get("ambiguity"):
            blocks.append({key: block[key] for key in ("id", "title", "metric_definition", "ambiguity")})
        findings = _input_findings(block, sources, rule_titles) if sources else []
        if findings:
            checks.append({"block_id": block["id"], "title": block["title"], "findings": findings})
    if not blocks and not checks:
        return None
    return {
        "blocks": blocks,
        "input_checks": checks,
        "action": "对照所选来源的目录、规则和你自己的待确认说明，逐块核对计划中的计算输入。"
                  "如果待确认说明指出某项输入缺失，尤其要核对该块是否仍依赖它。"
                  "仅为填模板槽位、且确实缺少计算依据时，请原位改用有数据且能回答原请求的指标，保持槽位原有类型和位置。"
                  "在需求摘要的 chart_approach 中说明换成了什么及原因，同步更新标题、口径和输入。"
                  "若用户明确要求原指标，或同类型槽位没有可计算的替代，请说明缺项。"
                  "仅有口径选择时，可以保留可执行的指标和具体待确认说明。请由你作决定并提交规划。",
    }
