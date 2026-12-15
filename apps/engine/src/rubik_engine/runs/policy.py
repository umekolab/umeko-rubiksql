"""表策略：web 按用户权限算出的「本次能用哪些表」，引擎据此裁剪范围。

形状（``POST /v1/runs.table_policy[source_id]``）：
- ``{"mode": "all", "deny": [...]}``：全部表减去 deny；
- ``{"mode": "listed", "allow": [...]}``：只有 allow 里的表。

引擎不认识用户，只认表名；策略里知识库没有的表名忽略（表可能刚被重建掉）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..errors import ValidationError
from ..knowledge.meta import KnowledgeMeta
from ..sources.kinds import names_case_sensitive

__all__ = ["TablePolicy", "parse_policies"]


@dataclass(frozen=True, slots=True)
class TablePolicy:
    mode: str  # all | listed
    allow: tuple[str, ...] = field(default=())
    deny: tuple[str, ...] = field(default=())

    @classmethod
    def parse(cls, raw: Any, *, source_id: str = "") -> TablePolicy:
        where = f"table_policy[{source_id}]" if source_id else "table_policy"
        if not isinstance(raw, dict):
            raise ValidationError(f"{where} 必须是对象")
        mode = raw.get("mode")
        if mode not in ("all", "listed"):
            raise ValidationError(f"{where}.mode 必须是 all 或 listed")
        allow = _names(raw.get("allow"), f"{where}.allow")
        deny = _names(raw.get("deny"), f"{where}.deny")
        if mode == "listed" and raw.get("allow") is None:
            raise ValidationError(f"{where}.allow 在 listed 模式下必填")
        return cls(mode=mode, allow=allow, deny=deny)

    def resolve(self, meta: KnowledgeMeta) -> tuple[set[str], set[str]]:
        """返回 ``(permitted, denied)``：远程源只用 schema.table，SQLite 用裸名。"""
        exact = names_case_sensitive(meta.source_kind, meta)

        def fold(value: str) -> str:
            return value if exact else value.casefold()

        def canonical(table) -> str:  # noqa: ANN001
            return f"{table.schema}.{table.name}" if table.schema else table.name

        qualified: dict[str, set[str]] = {}
        bare: dict[str, list[str]] = {}
        for table in meta.tables:
            name = canonical(table)
            qualified.setdefault(fold(name), set()).add(name)
            bare.setdefault(fold(table.name), []).append(name)

        def resolve_names(names: tuple[str, ...]) -> set[str]:
            resolved: set[str] = set()
            for name in names:
                if "." in name:
                    resolved.update(qualified.get(fold(name), ()))
                    continue
                candidates = bare.get(fold(name), ())
                if len(candidates) > 1:
                    options = ", ".join(sorted(candidates))
                    raise ValidationError(f"表名 {name!r} 在多个 Schema 中存在（{options}），请写成 schema.table")
                if candidates:
                    resolved.add(candidates[0])
            return resolved

        allowed = resolve_names(self.allow)
        blocked = resolve_names(self.deny)

        permitted: set[str] = set()
        denied: set[str] = set()
        for t in meta.tables:
            name = canonical(t)
            if self.mode == "all":
                ok = name not in blocked
            else:
                ok = name in allowed and name not in blocked
            (permitted if ok else denied).add(name)
        return permitted, denied


def _names(raw: Any, where: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise ValidationError(f"{where} 必须是字符串列表")
    # Names come from physical catalog metadata. Whitespace can distinguish
    # two tables, so a policy must never silently grant the trimmed neighbor.
    return tuple(dict.fromkeys(x for x in raw if x))


def parse_policies(raw: Any) -> dict[str, TablePolicy] | None:
    """整份 ``table_policy``：None 表示不限制。"""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValidationError("table_policy 必须是对象")
    return {str(sid): TablePolicy.parse(p, source_id=str(sid)) for sid, p in raw.items()}
