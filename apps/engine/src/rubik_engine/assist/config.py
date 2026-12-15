"""问答体验的配置：形状、默认值、归一与落库读回。纯函数，不依赖任何服务，`catalog` 读行时直接用。

配置形状（对外与落库同形，项目与数据源相同）：

    {"starter": {"mode", "questions": [...], "generated_at", "generated_model"}, "followups": {"mode"}, "chart": {"mode"}}
    mode ∈ on | off | inherit（跟随上一级：数据源 → 项目 → 系统默认；系统默认存在 web）

三项开关各自继承、清单不继承；哪一级生效由 web 按用户选中的范围解析（决策记录 0913-002、0916-003）。
"""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

from ..errors import ValidationError
from ..storage.db import loads

MAX_QUESTIONS = 12
MAX_QUESTION_CHARS = 120
MODES = ("on", "off", "inherit")
SWITCHES = ("starter", "followups", "chart")
STARTER_METADATA = ("origin", "items", "overview", "auto", "error", "note", "version")


def _starter_default() -> dict[str, Any]:
    return {"mode": "inherit", "questions": [], "generated_at": None, "generated_model": None}


def assist_default() -> dict[str, Any]:
    """项目与数据源同一份默认：三项都跟随上一级。"""
    return {"starter": _starter_default(), "followups": {"mode": "inherit"}, "chart": {"mode": "inherit"}}


# 旧名保留：调用方按层级取默认，两级现在相同
project_default = assist_default
source_default = assist_default


def normalize_questions(raw: Any) -> list[str]:
    """去空、去首尾空白、去重、限长限量；不是列表一律视为空。"""
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        text = re.sub(r"\s+", " ", str(item or "")).strip()
        if not text or text in out:
            continue
        if len(text) > MAX_QUESTION_CHARS:
            raise ValidationError(f"每条推荐问题不超过 {MAX_QUESTION_CHARS} 字")
        out.append(text)
    if len(out) > MAX_QUESTIONS:
        raise ValidationError(f"推荐问题最多 {MAX_QUESTIONS} 条")
    return out


def normalize_assist(current: dict[str, Any] | None, patch: dict[str, Any] | None, *, level: str = "project") -> dict[str, Any]:
    """在 `current`（已是合法形状）上应用局部更新 `patch`，返回完整形状。`level` 只为兼容旧调用方保留，两级规则相同。"""
    base = assist_default()
    if current:
        for key in SWITCHES:
            base[key].update({k: v for k, v in (current.get(key) or {}).items() if k in base[key]})
        for key in STARTER_METADATA:
            if key in (current.get("starter") or {}):
                base["starter"][key] = deepcopy(current["starter"][key])
        for key in ("table_examples", "table_examples_version", "table_examples_by_version", "generation", "generation_attempted_versions"):
            if key in current:
                base[key] = deepcopy(current[key])
    patch = patch or {}
    if not isinstance(patch, dict):
        raise ValidationError("assist 必须是对象")
    for key in SWITCHES:
        item = patch.get(key)
        if item is None:
            continue
        if not isinstance(item, dict):
            raise ValidationError(f"assist.{key} 必须是对象")
        if "mode" in item:
            if item["mode"] not in MODES:
                raise ValidationError(f"assist.{key}.mode 只能是 {' / '.join(MODES)}")
            base[key]["mode"] = item["mode"]
        if key == "starter" and "questions" in item:
            base["starter"]["questions"] = normalize_questions(item["questions"])
            base["starter"]["origin"] = "admin"
            # A manual list has no verified SQL unless it is retained verbatim.
            by_question = {i.get("question"): i for i in base["starter"].get("items", []) if isinstance(i, dict)}
            for generated in item.get("items", []) if isinstance(item.get("items"), list) else []:
                if (isinstance(generated, dict) and isinstance(generated.get("question"), str)
                    and isinstance(generated.get("sql"), str) and isinstance(generated.get("tables"), list)
                    and all(isinstance(table, str) for table in generated["tables"])):
                    by_question[generated["question"]] = {k: deepcopy(generated[k]) for k in ("question", "sql", "tables", "kind", "source_id") if k in generated}
            base["starter"]["items"] = [deepcopy(by_question[q]) for q in base["starter"]["questions"] if q in by_question]
            # 清单一旦被人改过，生成信息只描述「上次生成」，不再代表当前清单；由调用方决定是否更新
            if "generated_at" in item:
                base["starter"]["generated_at"] = item["generated_at"] or None
                base["starter"]["generated_model"] = item.get("generated_model") or None
    # 旧数据里的非法值不带出去：回到默认（跟随）
    for key in SWITCHES:
        if base[key]["mode"] not in MODES:
            base[key]["mode"] = "inherit"
    base["starter"]["questions"] = normalize_questions(base["starter"]["questions"])
    return base


def load_assist(text: str | None, *, level: str = "project") -> dict[str, Any]:
    try:
        stored = loads(text, None)
    except (ValueError, TypeError):
        stored = None
    try:
        return normalize_assist(stored if isinstance(stored, dict) else None, None, level=level)
    except ValidationError:
        return assist_default()
