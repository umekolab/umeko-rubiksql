"""知识库版本目录里引擎自己的 meta.json。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

META_FILE = "meta.json"


@dataclass
class TableMeta:
    schema: str
    name: str
    columns: int
    row_count: int | None


@dataclass
class KnowledgeMeta:
    source_id: str
    version: int
    built_at: str
    source_kind: str
    embedding_model_id: str
    model: str
    dimension: int
    #: 实体结构与向量文本拼法的版本（hb/entities.py::KNOWLEDGE_SCHEMA_VERSION）；旧版本只能重建
    schema_version: int
    tables: list[TableMeta] = field(default_factory=list)
    source_metadata: dict = field(default_factory=dict)
    #: 知识内容的代（knowledge/generation.py::KNOWLEDGE_GENERATION）；旧代仍可查询，只是建议重建。0 = 老知识库没记
    generation: int = 0
    #: 构建它的引擎构建号（knowledge/generation.py::engine_build）；空 = 老知识库没记
    engine_build: str = ""
    applied_public_revision: int = 0
    base_version: int | None = None
    public_compiler: int = 0
    #: Resolved source relation policy; None is a legacy version, matched conservatively.
    case_sensitive_names: bool | None = None

    @property
    def table_names(self) -> set[str]:
        names: set[str] = set()
        for t in self.tables:
            names.add(t.name)
            if t.schema:
                names.add(f"{t.schema}.{t.name}")
        return names

    def save(self, directory: Path) -> None:
        (directory / META_FILE).write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> KnowledgeMeta:
        raw = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
        tables = [TableMeta(**t) for t in raw.pop("tables", [])]
        raw.pop("entity_text_version", None)  # 第一代 meta 的键名；没有 schema_version 即视为 0
        raw.setdefault("schema_version", 0)
        raw.setdefault("generation", 0)
        raw.setdefault("engine_build", "")
        return cls(tables=tables, **raw)
