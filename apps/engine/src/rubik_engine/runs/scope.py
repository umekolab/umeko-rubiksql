"""一次提问的数据范围：范围内每个数据源的知识库工作区、连接句柄、表清单。"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field
from typing import Any

from ..hb.workspace import KnowledgeWorkspace
from ..knowledge.meta import KnowledgeMeta, TableMeta
from ..sources import DatabaseHandle, SourceSpec
from ..sources.kinds import get as get_kind
from .threads import Threads


class _DeniedNames(set[str]):
    """A normal mutable permission set with a lazily folded membership index."""

    def __init__(self, names=()):
        super().__init__(names)
        self.folded: set[str] | None = None
        self.fold_policy: str | None = None

    def _mutate(self, operation, *args):
        self.folded = None
        return operation(*args)

    def add(self, value):
        return self._mutate(super().add, value)

    def update(self, *values):
        return self._mutate(super().update, *values)

    def clear(self):
        return self._mutate(super().clear)

    def discard(self, value):
        return self._mutate(super().discard, value)

    def remove(self, value):
        return self._mutate(super().remove, value)

    def pop(self):
        return self._mutate(super().pop)

    def difference_update(self, *values):
        return self._mutate(super().difference_update, *values)

    def intersection_update(self, *values):
        return self._mutate(super().intersection_update, *values)

    def symmetric_difference_update(self, value):
        return self._mutate(super().symmetric_difference_update, value)

    def __ior__(self, value):
        return self._mutate(super().__ior__, value)

    def __iand__(self, value):
        return self._mutate(super().__iand__, value)

    def __isub__(self, value):
        return self._mutate(super().__isub__, value)

    def __ixor__(self, value):
        return self._mutate(super().__ixor__, value)


@dataclass
class ScopedSource:
    id: str
    name: str
    kind: str
    spec: SourceSpec
    ws: KnowledgeWorkspace
    meta: KnowledgeMeta
    sql_timeout_s: float
    #: 本次执行有权限的表：远程源用 ``schema.table``，SQLite 用裸名；缺省 = 全部
    permitted: set[str] | None = None
    #: 存在但无权限的表；模型引用它们时守卫以 permission_denied 拒绝
    denied: set[str] = field(default_factory=set)
    _handle: DatabaseHandle | None = field(default=None, repr=False)
    #: 表 → {列名小写: 原始类型}，run_sql 的类型检查按需从知识库读一次
    _column_types: dict[str, dict[str, str | None]] = field(default_factory=dict, repr=False)
    #: 连接观测回调（0918-003）：第一次真正建连成功 / 从未建连就失败时各报一次
    link: Any = field(default=None, repr=False)
    database_max_connections: int = 4
    hive_query_pool: bool = True
    hive_query_pool_idle_s: float = 300.0
    _query_lease: Any = field(default=None, repr=False)
    _open_cancelled: Any = field(default_factory=threading.Event, repr=False)
    _open_lock: Any = field(default_factory=threading.Lock, repr=False)
    #: 当前版本和可见表集合的措辞名缓存引用；工作区写入后按 epoch 作废。
    _wording_name_cache: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.permitted is None:
            self.permitted = {self.relation_name(table) for table in self.meta.tables}
        # Keep caller grants independent of the initially observed source mode.
        # visible_tables applies the current configuration on every read.
        self.denied = _DeniedNames(self.denied)

    @property
    def effective_denied(self) -> set[str]:
        from ..sources.identifier_case import configured_tables, source_case
        configured = {self.relation_name(table) for table in configured_tables(self.spec, self.meta, mode=source_case(self))}
        return set(self.denied) | {self.relation_name(table) for table in self.meta.tables
                                  if self.relation_name(table) not in configured}

    def _folded_denied(self) -> set[str]:
        if not isinstance(self.denied, _DeniedNames):
            self.denied = _DeniedNames(self.denied)
        from ..sources.identifier_case import source_case
        mode = source_case(self)
        if self.denied.folded is None or self.denied.fold_policy != mode:
            self.denied.folded = {self._fold(name) for name in self.effective_denied}
            self.denied.fold_policy = mode
        return self.denied.folded

    def _fold(self, value: str) -> str:
        from ..sources.identifier_case import source_case
        return value.casefold() if source_case(self) == "insensitive" else value

    @staticmethod
    def relation_name(table: TableMeta) -> str:
        return f"{table.schema}.{table.name}" if table.schema else table.name

    def _selected(self, table: TableMeta, names: set[str], folded: set[str] | None = None) -> bool:
        canonical = self._fold(self.relation_name(table))
        if folded is None:
            folded = {self._fold(name) for name in names}
        if canonical in folded:
            return True
        # Accept a legacy bare internal set only when it identifies one relation.
        if table.schema and self._fold(table.name) in folded:
            same_name = [t for t in self.meta.tables if self._fold(t.name) == self._fold(table.name)]
            return len(same_name) == 1
        return False

    def _matches(self, table: TableMeta, ref: str) -> bool:
        if "." in ref:
            return self._fold(self.relation_name(table)) == self._fold(ref)
        return self._fold(table.name) == self._fold(ref)

    async def handle(self, threads: Threads) -> DatabaseHandle:
        """惰性打开连接：首次读取源信息或执行 SQL 时连库。"""
        if self._handle is None:
            try:
                await threads.run(self._open_handle)
            except asyncio.CancelledError:
                self._open_cancelled.set()
                raise
        assert self._handle is not None
        return self._handle

    def _open_handle(self) -> None:
        """Shared synchronous open, called from the existing SQL/knowledge worker."""
        # Register the handle here so cancellation can still dispose it.
        with self._open_lock:
            if self._handle is not None:
                return
            self._handle, self._query_lease = self.open_query_handle(
                timeout_s=self.sql_timeout_s, cancelled=self._open_cancelled, link=self.link)

    def open_query_handle(self, *, timeout_s: float, cancelled: threading.Event, link: Any = None) -> tuple[Any, Any]:
        """问答与导出执行 SQL 的句柄，返回 ``(句柄, 租约或 None)``。

        连接器给了逐条借还会话的执行句柄（Hive：等模型时不占物理连接，句柄自己能取消在途游标）就用它；
        其余类型借一个句柄用到 dispose。
        """
        from ..hb.database.connectors import CONNECTORS

        handle = CONNECTORS[self.kind].execution_handle(self)
        if handle is not None:
            return handle, None
        from ..hb.database.query_pool import borrow_query_handle
        from .source_query import sql_probe_allowlist
        lease = borrow_query_handle(self.kind, self.spec.connection, source_id=self.id, timeout_s=timeout_s, link=link,
                                    max_connections=self.database_max_connections, enabled=self.hive_query_pool,
                                    idle_s=self.hive_query_pool_idle_s, cancelled=cancelled,
                                    source_allowlist=sql_probe_allowlist(self))
        return lease.handle, lease

    def cancel_sql(self) -> None:
        self._open_cancelled.set()
        cancel = getattr(self._handle, "cancel", None)
        if callable(cancel):
            # 只有逐条借还的执行句柄有 cancel（取消在途游标）；普通句柄靠 _open_cancelled 与超时
            cancel()

    def dispose(self) -> None:
        if self._query_lease is not None:
            self._query_lease.release()
            self._query_lease = None
            self._handle = None
        elif self._handle is not None:
            self._handle.dispose()
            self._handle = None

    @property
    def allowed_tables(self) -> set[str]:
        return {self.relation_name(table) for table in self.visible_tables}

    @property
    def visible_tables(self) -> list[TableMeta]:
        """知识库里、且本次有权限的表；所有面向模型的表清单都从这里出发。"""
        permitted = self.permitted or set()
        # Fold the same permission set once per read, not once per table. This
        # remains a live permission read rather than a potentially stale cache.
        folded = {self._fold(name) for name in permitted}
        blocked = {self._fold(name) for name in self.denied} if get_kind(self.kind).sql.identifier_case == "mysql-server" else set()
        from ..sources.identifier_case import configured_tables, source_case
        return [t for t in configured_tables(self.spec, self.meta, mode=source_case(self))
                if self._selected(t, permitted, folded)
                and (not blocked or not self._selected(t, self.denied, blocked))]

    @property
    def visible_table_keys(self) -> set[tuple[str, str]]:
        """可见表的精确 ``(schema, table)`` 身份，供知识查询在读取前过滤。"""
        return {(t.schema, t.name) for t in self.visible_tables}

    def match_visible(self, ref: str) -> list[TableMeta]:
        return [t for t in self.visible_tables if self._matches(t, ref)]

    def column_type(self, table_ref: str, column: str) -> str | None:
        """SQL 里写的表引用 + 列名 → 知识库记录的原始类型（如 VARCHAR(36)）；表对不上、列不存在都返回 None。"""
        matches = self.match_visible(table_ref)
        if len(matches) != 1:
            return None
        from ..hb.main_runtime import relation_id

        key = relation_id(matches[0])
        types = self._column_types.get(key)
        if types is None:
            rows = self.ws.rows(self.ws.entities.Column, {"table_name": {"$eq": key}}, select=["name", "datatype_orig"])
            from ..sources.identifier_case import column_key
            types = self._column_types[key] = {column_key(self.kind, str(r.get("name") or "")): r.get("datatype_orig") for r in rows}
        from ..sources.identifier_case import column_key
        return types.get(column_key(self.kind, column))

    def table_row_count(self, table_ref: str) -> int | None:
        """表引用 → 知识库记录的行数估计；表对不上或未记录返回 None。"""
        matches = self.match_visible(table_ref)
        if len(matches) != 1:
            return None
        value = matches[0].row_count
        return value if type(value) is int and value >= 0 else None

    def match_denied(self, ref: str) -> list[TableMeta]:
        folded = self._folded_denied()
        return [t for t in self.meta.tables if self._selected(t, self.denied, folded) and self._matches(t, ref)]

    @property
    def denied_display(self) -> list[str]:
        """无权限的表的展示名（远程库带 schema），按表清单顺序。"""
        out: list[str] = []
        folded = self._folded_denied()
        for t in self.meta.tables:
            if self._selected(t, self.denied, folded):
                out.append(self.relation_name(t))
        return out

    def is_denied(self, table: str) -> bool:
        return bool(self.match_denied(table))

    def summary(self, max_tables: int = 40) -> dict[str, Any]:
        tables = [{"name": self.relation_name(t), "columns": t.columns, "rows": t.row_count} for t in self.visible_tables]
        out: dict[str, Any] = {"id": self.id, "name": self.name, "kind": self.kind, "tables": tables[:max_tables], "table_count": len(tables)}
        from ..sources.identifier_case import configured_meta, source_case
        current_meta = configured_meta(self.spec, self.meta, mode=source_case(self))
        metadata = current_meta.source_metadata if isinstance(current_meta.source_metadata, dict) else {}
        notes = [
            value.strip()
            for key in ("description", "meaning")
            if isinstance((value := metadata.get(key)), str) and value.strip()
        ]
        legacy = metadata.get("legacy_summary")
        if not notes and isinstance(legacy, str) and legacy.strip():
            notes.append(legacy.strip())
        if notes:
            text = "；".join(dict.fromkeys(notes))
            out["description"] = text if len(text) <= 500 else text[:500] + "…（已截断；可用 get_db_info 读取数据源概览）"
        return out


class Scope:
    def __init__(self, sources: list[ScopedSource], *, workspace_leases: Any = None) -> None:
        self.sources = sources
        self._workspace_leases = workspace_leases

    def resolve(self, ref: str | None) -> ScopedSource:
        if not ref:
            if len(self.sources) == 1:
                return self.sources[0]
            names = ", ".join(s.name for s in self.sources)
            raise LookupError(f"范围内有多个数据源，请用 db_id 指明其一：{names}")
        for s in self.sources:
            if ref == s.id:
                return s
        for matches in (
            [s for s in self.sources if ref == s.name],
            [s for s in self.sources if ref.casefold() == s.name.casefold()],
        ):
            if len(matches) == 1:
                return matches[0]
            if matches:
                ids = ", ".join(s.id for s in matches)
                raise LookupError(f"数据源名称 {ref!r} 对应多个数据源，请用 db_id 指明其一：{ids}")
        names = ", ".join(s.name for s in self.sources)
        raise LookupError(f"数据源 {ref!r} 不在本次范围内，可选：{names}")

    def _source_qualified(self, ref: str) -> list[tuple[ScopedSource, str]]:
        """拆出可选 source 前缀；无前缀时保留所有源。"""
        # IDs are exact stable keys. A display name must never capture an ID
        # prefix, and dotted aliases use their longest matching prefix.
        for attribute, fold in (("id", False), ("name", False), ("name", True)):
            matches = []
            for source in self.sources:
                alias = getattr(source, attribute)
                candidate, marker = (ref.casefold(), alias.casefold()) if fold else (ref, alias)
                if candidate.startswith(marker + "."):
                    matches.append((source, alias))
            if not matches:
                continue
            longest = max(len(alias) for _, alias in matches)
            matches = [(source, alias) for source, alias in matches if len(alias) == longest]
            if len(matches) != 1:
                ids = ", ".join(source.id for source, _ in matches)
                raise LookupError(f"数据源前缀有歧义，请用 db_id 指明其一：{ids}")
            source, alias = matches[0]
            return [(source, ref[len(alias) + 1 :])]
        return []

    def find_table(self, table: str) -> list[tuple[ScopedSource, TableMeta]]:
        """按 table / schema.table / source.table / source.schema.table 找可见关系。"""
        targets = self._source_qualified(table)
        if not targets:
            targets = [(source, table) for source in self.sources]
        return [(source, match) for source, ref in targets for match in source.match_visible(ref)]

    def is_denied(self, table: str) -> bool:
        """这张表在某个数据源的知识库里存在、但本次无权限（``find_table`` 找不到时用来区分「不存在」与「无权限」）。"""
        targets = self._source_qualified(table)
        if not targets:
            targets = [(source, table) for source in self.sources]
        return any(source.is_denied(ref) for source, ref in targets)

    @property
    def has_denied(self) -> bool:
        return any(s.effective_denied for s in self.sources)

    def dispose(self) -> None:
        try:
            for s in self.sources:
                s.dispose()
        finally:
            if self._workspace_leases is not None:
                self._workspace_leases.close()
                self._workspace_leases = None
