"""Public rule edits reuse version publication; owner-tagged rows stay separate."""
from __future__ import annotations

import json
import math

from rubiksql_hb.tools.knowledge import description_target, rule_owner

from ..errors import Unprocessable, ValidationError
from ..hb.chroma_persist import prepare_collection_for_write
from ..hb.entities import rule_desc_text, rule_title_text


def public_rule(row):
    return rule_owner(row.get("tags")) is None and not description_target(row.get("tags"))


def rule_key(title):
    return json.dumps({"kind": "rule", "title": title}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def rule_value(value):
    if not isinstance(value, dict):
        raise ValidationError("请填写公共规则内容")
    desc, example = value.get("desc"), value.get("example", "")
    if not isinstance(desc, str) or not desc.strip() or len(desc) > 2000 or "\x00" in desc:
        raise ValidationError("公共规则正文必须非空且不超过2000字")
    if not isinstance(example, str) or len(example) > 2000 or "\x00" in example:
        raise ValidationError("规则示例最多2000字")
    triggers = value.get("triggers", [])
    if not isinstance(triggers, list) or len(triggers) > 20 or any(
        not isinstance(word, str) or not word.strip() or len(word) > 100 or "\x00" in word for word in triggers
    ):
        raise ValidationError("触发词最多20个，每个非空且不超过100字")
    scope = value.get("scope", "database")
    if scope not in {"database", "global"}:
        raise ValidationError("规则范围必须为 database 或 global")
    return {"desc": desc.strip(), "example": example.strip(), "triggers": list(dict.fromkeys(word.strip() for word in triggers)), "scope": scope}


def merge_public_rules(rows, edits):
    """Applied manual values/tombstones win over uploaded public rows on rebuild."""
    merged = {row["title"]: dict(row) for row in rows}
    for title, value in (edits or {}).items():
        if title in merged and not public_rule(merged[title]):
            raise Unprocessable("公共规则修改不能覆盖个人条目")
        if value is None:
            merged.pop(title, None)
        else:
            merged[title] = {**value, "title": title}
    return [merged[title] for title in sorted(merged)]


def apply_rule(ws, source_id, title, value, embed, dimension):
    """Edit one detached candidate, reusing vectors whose source text is identical."""
    existing = ws.rows(ws.entities.Rule, {"db_id": {"$eq": source_id}, "title": {"$eq": title}})
    if any(not public_rule(row) for row in existing):
        raise Unprocessable("公共规则修改不能覆盖个人条目")
    if value is None:
        ids = [row["object_id"] for row in existing]
        if ids and not all(ws.delete_many(ws.entities.Rule, ids)):
            raise Unprocessable("公共规则未完整删除，本次修改未发布")
        return []
    previous = existing[0] if existing else {}
    row = {"db_id": source_id, "title": title, **value}
    for field, text, old_text in (
        ("title_vec", rule_title_text(title), rule_title_text(previous.get("title", ""))),
        ("desc_vec", rule_desc_text(value["desc"], value.get("example", "")), rule_desc_text(previous.get("desc", ""), previous.get("example", ""))),
    ):
        vector = previous[field] if text == old_text and previous.get(field) is not None else embed(text)
        if getattr(vector, "text", text.strip()) != text.strip() or len(vector) != dimension or not all(math.isfinite(v) for v in vector) or not any(vector):
            raise Unprocessable("公共规则检索向量无效，本次修改未发布")
        row[field] = vector
    first_rule = not ws.rows(ws.entities.Rule, select=["object_id"], limit=1)
    if first_rule:
        prepare_collection_for_write(ws, ws.entities.Rule, 2)
    ids = ws.upsert_many(ws.entities.Rule, [row])
    if len(ids) != 1:
        raise Unprocessable("公共规则未完整写入，本次修改未发布")
    row["object_id"] = ids[0]
    if first_rule:
        ws.upsert_many(ws.entities.Rule, [row])
    return [row]
