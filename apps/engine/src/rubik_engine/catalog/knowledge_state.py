"""知识库状态：`knowledge.state` 只在这里算一次：none / building / ready / outdated / mismatch；`queryable` 由它派生。

`knowledge.hint` 是给管理员的重建提示（要不要重建、两个选择各自的后果），文案由 knowledge/generation.py 统一给出。
版本目录一经发布不再改，所以 meta 按 (source_id, version) 缓存；删除数据源时由 catalog 调 `forget`。
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..hb.entities import KNOWLEDGE_SCHEMA_VERSION
from ..knowledge.generation import rebuild_hint
from ..knowledge.meta import KnowledgeMeta
from ..knowledge.versions import version_dir

QUERYABLE_STATES = frozenset({"ready", "building"})
ISSUES = {
    "outdated": "引擎已升级，知识库需要重建后才能查询",
    "mismatch": "检索模型已变化，知识库需要重建后才能查询",
}


class KnowledgeState:
    def __init__(self, knowledge_dir: Path) -> None:
        self.knowledge_dir = knowledge_dir
        #: (source_id, version) → meta；版本目录一经发布不再改
        self._meta: dict[tuple[str, int], KnowledgeMeta | None] = {}
        #: Live instance facts are process-local and bound to actual connection values.
        self._instance_names: dict[str, tuple[str, dict[str, Any], int]] = {}

    def instance_meta(self, source_id: str, spec, meta: KnowledgeMeta | None) -> KnowledgeMeta | None:
        """Only a fact observed for this connection can authorize a MySQL read.

        Published versions do not record which connection produced their boolean.
        Keep that history intact, but learn the current instance at the ordinary
        connection boundary before using the original grants.
        """
        if meta is None or spec.kind_def.sql.identifier_case != "mysql-server":
            return meta
        cached = getattr(self, "_instance_names", {}).get(source_id)
        if cached is not None:
            kind, connection, setting = cached
            if kind == spec.kind and connection == dict(spec.connection):
                return replace(meta, case_sensitive_names=setting == 0)
            # A connection edit must never borrow the previous server's setting.
            self._instance_names.pop(source_id, None)
        return replace(meta, case_sensitive_names=None)

    def remember_source_info(self, source_id: str, spec, source_info) -> bool:
        """Retain only a confirmed MySQL mode, with secrets kept solely in memory."""
        setting = (source_info or {}).get("lower_case_table_names")
        if spec.kind_def.sql.identifier_case != "mysql-server" or str(setting) not in {"0", "1", "2"}:
            return False
        if not hasattr(self, "_instance_names"):
            self._instance_names = {}
        self._instance_names[source_id] = (spec.kind, deepcopy(dict(spec.connection)), int(setting))
        return True

    def load_meta(self, source_id: str, version: int) -> KnowledgeMeta | None:
        key = (source_id, version)
        if key not in self._meta:
            try:
                self._meta[key] = KnowledgeMeta.load(version_dir(self.knowledge_dir, source_id, version))
            except Exception:  # noqa: BLE001 —— 目录被手工清理时按「没有知识库」处理
                self._meta[key] = None
        return self._meta[key]

    def table_names(self, source_id: str, version: int, *, spec=None) -> list[dict[str, str]] | None:
        """活动版本里的表名清单（只读 meta.json，不打开工作区）；meta 缺失时 None。按 (schema_name, name) 排序。"""
        meta = self.load_meta(source_id, version)
        if meta is None:
            return None
        if spec is not None:
            from ..sources.identifier_case import configured_meta
            meta = self.instance_meta(source_id, spec, meta)
            meta = configured_meta(spec, meta)
        return [{"schema_name": t.schema or "", "name": t.name} for t in sorted(meta.tables, key=lambda t: (t.schema or "", t.name))]

    def describe(self, row: Any, job: Any, active_dimension: int | None, *, spec=None) -> dict[str, Any]:
        """知识库状态：无活动版本 → none；有任务在跑 → building；结构版本不符 → outdated；维度不符 → mismatch；否则 ready。
        `hint`：需要 / 建议 / 无需重建的提示与选择说明（见 knowledge/generation.py）；没有可说的为 None。"""
        version = row["active_version"]
        meta = self.load_meta(row["id"], version) if version else None
        if meta is not None and spec is not None:
            from ..sources.identifier_case import configured_meta
            meta = self.instance_meta(row["id"], spec, meta)
            meta = configured_meta(spec, meta)
        info: dict[str, Any] = {
            "state": "none", "issue": None, "hint": None, "version": version,
            "built_at": meta.built_at if meta else None, "model": meta.model if meta else None,
            "dimension": meta.dimension if meta else None, "table_count": len(meta.tables) if meta else 0,
        }
        reason = row["embedding_rebuild_reason"] if "embedding_rebuild_reason" in row.keys() else None
        if reason:
            info["state"], info["issue"] = "mismatch", reason
            info["hint"] = rebuild_hint("mismatch", reason, meta)
            return info
        if version is None or meta is None:
            if job and job["status"] == "failed":
                info["issue"] = job["error"]
            return info
        if job and job["status"] in ("queued", "running", "pausing", "paused"):
            info["state"] = "building"
        elif meta.schema_version != KNOWLEDGE_SCHEMA_VERSION:
            info["state"], info["issue"] = "outdated", ISSUES["outdated"]
        elif active_dimension is not None and meta.dimension != active_dimension:
            info["state"], info["issue"] = "mismatch", ISSUES["mismatch"]
        else:
            info["state"] = "ready"
        info["hint"] = rebuild_hint(info["state"], info["issue"], meta)
        return info

    def forget(self, source_id: str) -> None:
        self._meta = {k: v for k, v in self._meta.items() if k[0] != source_id}
        getattr(self, "_instance_names", {}).pop(source_id, None)
