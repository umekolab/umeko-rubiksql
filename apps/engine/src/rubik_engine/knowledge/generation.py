"""引擎更新后，老知识库该不该重建：三层判断，从硬到软。

- 结构版本 `KNOWLEDGE_SCHEMA_VERSION`（hb/entities.py）：实体结构或向量文本拼法变了，旧知识库读不了 → 必须重建，重建前不可查询。
- 内容代 `KNOWLEDGE_GENERATION`（这里）：描述、取值、规则的生成方式有值得重建的改进，旧知识库照样能用 → 建议重建。
- 引擎构建号 `engine_build()`：当前代码的标识。与知识库记录的不同就说明引擎更新过；没触到上面两层就明说「无需重建」。

改引擎时的规矩：改了实体结构 → 升结构版本；改了知识内容的生成质量 → 升内容代，在 GENERATION_NOTES 写一句给管理员看的话，
在 GENERATION_SINCE 记下合入时间（老知识库没记内容代，按构建时间估）；其它改动什么都不用做，构建号自己变。
提示文案只在这里写一份，前端照原样显示：列表、详情、重建确认框三处一致。
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from .meta import KnowledgeMeta

KNOWLEDGE_GENERATION = 1
#: 每一代改进了什么（给管理员看的原因）
GENERATION_NOTES = {
    1: "字段描述不再重复说明与统计、没有说明资料时字段向量带上统计描述、MySQL / PostgreSQL 也采集字段统计",
}
#: 每一代合入的时间：没记内容代的老知识库，构建时间晚于它就当作已包含这一代
GENERATION_SINCE = {1: datetime.fromisoformat("2026-09-17T18:30:38+08:00")}

REBUILD_CHOICE = {"action": "rebuild", "title": "重建知识库",
                  "description": "按当前引擎重新读取结构、生成描述与向量。重建期间旧知识库继续提供查询，完成后自动切换；失败不影响现状。"}
#: required 这一级旧知识库本来就读不了，「重建期间仍可查询」是假话，换一句说清什么时候恢复可查
REBUILD_CHOICE_REQUIRED = {"action": "rebuild", "title": "重建知识库",
                           "description": "按当前引擎重新读取结构、生成描述与向量。重建完成后这个数据源才能重新查询；失败不影响现状。"}


def effective_generation(meta: KnowledgeMeta) -> int:
    """知识库包含到哪一代：记了就用记的；老知识库按构建时间估（晚于某代合入时间就算包含那一代）。"""
    if meta.generation:
        return meta.generation
    try:
        built = datetime.fromisoformat(meta.built_at.replace("Z", "+00:00"))
    except ValueError:
        return 0
    if built.tzinfo is None:
        built = built.replace(tzinfo=UTC)
    return max((g for g, since in GENERATION_SINCE.items() if built >= since), default=0)


@lru_cache(maxsize=1)
def engine_build() -> str:
    """当前引擎的构建号：在 git 检出里跑就是提交号；否则是两个包源码的指纹。进程内只算一次。"""
    if getattr(sys, "frozen", False):
        version = Path(__file__).resolve().parents[1] / ".build_version"
        return version.read_text("ascii").strip() if version.is_file() else "frozen"
    src = Path(__file__).resolve().parents[2]
    try:
        out = subprocess.run(["git", "-C", str(src), "rev-parse", "--short=12", "HEAD"], capture_output=True,
                             stdin=subprocess.DEVNULL, text=True, timeout=5, check=False,
                             creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    digest = hashlib.sha256()
    for package in ("rubik_engine", "rubiksql_hb"):
        for file in sorted((src / package).rglob("*")):
            if file.is_file() and "__pycache__" not in file.parts:
                digest.update(str(file.relative_to(src)).encode())
                digest.update(file.read_bytes())
    return digest.hexdigest()[:12]


def rebuild_hint(state: str, issue: str | None, meta: KnowledgeMeta | None) -> dict[str, Any] | None:
    """给管理员的重建提示。level：required（重建前不可查询）/ recommended（可查询，建议重建）/ info（引擎更新过，无需重建）；
    choices 是「重建」与「暂不重建」各自的后果，recommended 标出建议的那个。没有可说的返回 None。"""
    if state in ("outdated", "mismatch"):
        return _hint("required", issue or "知识库需要重建后才能查询", keep="在重建之前，这个数据源无法查询。", recommend="rebuild")
    if state != "ready" or meta is None:
        return None
    have = effective_generation(meta)
    if have < KNOWLEDGE_GENERATION:
        notes = "；".join(GENERATION_NOTES[g] for g in range(have + 1, KNOWLEDGE_GENERATION + 1) if g in GENERATION_NOTES)
        return _hint("recommended", f"引擎已更新，知识库内容的生成方式有改进（{notes}）。现有知识库仍可查询，建议方便时重建一次。",
                     keep="继续使用现有知识库，查询照常；只是用不上这次改进。", recommend="rebuild")
    if meta.engine_build != engine_build():
        return _hint("info", "引擎已更新；本次更新不涉及知识库内容，无需重建。", keep="继续使用现有知识库，查询照常，不受影响。", recommend="keep")
    return None


def _hint(level: str, message: str, *, keep: str, recommend: str) -> dict[str, Any]:
    rebuild = REBUILD_CHOICE_REQUIRED if level == "required" else REBUILD_CHOICE
    return {"level": level, "message": message, "choices": [
        {**rebuild, "recommended": recommend == "rebuild"},
        {"action": "keep", "title": "暂不重建", "description": keep, "recommended": recommend == "keep"},
    ]}
