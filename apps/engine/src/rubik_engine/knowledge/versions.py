"""知识库版本缓存：按数据与常驻列索引的估算字节数做 LRU，运行中的提问持有租约。

预算不是进程 RSS 限制：持久化数据大小只是 HB/Chroma 内存占用的近似，不包含
Python/数据库运行时、临时查询结果或其他服务。租约可使缓存暂时超预算。
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ..errors import Conflict, NotFound
from ..hb.entities import KNOWLEDGE_SCHEMA_VERSION, entity_set
from ..hb.workspace import KnowledgeWorkspace, open_workspace, prepare_workspace, workspace_open_lock
from ..hb.vector_index import index_memory_budget_bytes
from .meta import META_FILE, KnowledgeMeta

log = logging.getLogger(__name__)


def version_dir(knowledge_root: Path, source_id: str, version: int) -> Path:
    return knowledge_root / source_id / f"v{version}"


def workspace_id(source_id: str, version: int) -> str:
    return f"{source_id}-v{version}"


def estimated_workspace_bytes(ws: KnowledgeWorkspace, directory: Path) -> int:
    """实际版本文件字节数 + 已加载列索引的数组/字符串容器大小；不为了估算加载向量。"""
    disk = 0
    def walk_error(error: OSError) -> None:
        # Sidecar publication can rename a directory before recursion enters it.
        # Keep walking its siblings; pathlib also ignored unreadable directories.
        if not isinstance(error, (FileNotFoundError, PermissionError)):
            raise error
    for parent, _, files in os.walk(directory, onerror=walk_error, followlinks=False):
        for name in files:
            path = Path(parent) / name
            try:
                if path.is_file():
                    disk += path.stat().st_size
            except OSError:
                continue
    index = getattr(ws, "_column_index", None)
    resident = 0
    if index is not None:
        resident += int(index.matrix.nbytes) + int(index.db_ids.nbytes)
        resident += sys.getsizeof(index.object_ids) + sum(sys.getsizeof(x) for x in index.object_ids)
        resident += sys.getsizeof(index.rows_by_table)
        resident += sum(sys.getsizeof(name) + int(rows.nbytes) for name, rows in index.rows_by_table.items())
    manager = getattr(ws, "_value_sidecar_manager", None)
    sidecar = getattr(manager, "_ready", None)
    enum_index = getattr(sidecar, "_index", None)
    if enum_index is not None:
        resident += enum_index.nbytes + sys.getsizeof(enum_index.object_ids)
        resident += sum(sys.getsizeof(value) for value in enum_index.object_ids)
        for groups in (enum_index.rows_by_db, enum_index.rows_by_table, enum_index.rows_by_column or {}):
            resident += sys.getsizeof(groups) + sum(sys.getsizeof(name) + rows.nbytes for name, rows in groups.items())
    # Catalogs and scalar identities are resident too. Count shared containers
    # once even when a personal view points at the public version's rows.
    seen = set()
    def size(value):
        identity = id(value)
        if identity in seen:
            return 0
        seen.add(identity)
        result = sys.getsizeof(value)
        if isinstance(value, dict):
            result += sum(size(key) + size(item) for key, item in value.items())
        elif isinstance(value, (list, tuple, set, frozenset)):
            result += sum(size(item) for item in value)
        return result
    for attribute in ("_table_catalogs", "_metadata_cache", "_metadata_generations", "_wording_names"):
        value = getattr(ws, attribute, None)
        if value is not None:
            resident += size(value)
    manager = getattr(ws, "_knowledge_sidecar_manager", None)
    if manager is not None:
        measured = getattr(manager, "resident_nbytes", None)
        if measured is None:
            knowledge_index = getattr(manager, "_ready", None)
            measured = knowledge_index.resident_nbytes if knowledge_index is not None else 0
        resident += measured
    return max(1, disk + resident)


@dataclass
class _Entry:
    ws: KnowledgeWorkspace
    meta: KnowledgeMeta
    at: float
    size: int
    users: int = 0
    retired: bool = False


class WorkspaceCache:
    def __init__(self, knowledge_root: Path, capacity: int | None = None, idle_s: float | None = None,
                 *, budget_bytes: int | None = None) -> None:
        self.root = knowledge_root
        # capacity 仅保留显式旧调用方的可选限制；产品默认只按预算，不再限制源数量。
        self.capacity = max(1, capacity) if capacity is not None else None
        self.budget_bytes = max(1, index_memory_budget_bytes() if budget_bytes is None else budget_bytes)
        self.idle_s = idle_s if idle_s else None
        self._items: OrderedDict[tuple[str, int], _Entry] = OrderedDict()
        self._lock = threading.RLock()
        self._source_pins: dict[str, int] = {}

    @contextmanager
    def pin_source(self, source_id: str):
        """Keep a source's facades alive for its existing save/publish mutex."""
        with self._lock:
            self._source_pins[source_id] = self._source_pins.get(source_id, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                count = self._source_pins[source_id] - 1
                if count:
                    self._source_pins[source_id] = count
                else:
                    self._source_pins.pop(source_id)
                released = self._evict_locked()
            self._release(released)

    def open(self, source_id: str, version: int, *, expected_dimension: int | None,
             lease: bool = False) -> tuple[KnowledgeWorkspace, KnowledgeMeta]:
        """取工作区。提问传 lease=True，并在所有工具线程结束后调用 release。"""
        directory = version_dir(self.root, source_id, version)
        with workspace_open_lock(directory):
            with self._lock:
                hit = self._items.get((source_id, version))
                if hit is not None:
                    from ..hb.index_recovery import STATE_FILE
                    import json

                    state_path = directory / STATE_FILE
                    if state_path.is_file():
                        state = json.loads(state_path.read_text(encoding="utf-8"))
                        if state["status"] in {"pending", "recovering"} and not (hit.users or self._source_pins.get(source_id)):
                            stale = self._detach((source_id, version))
                            hit = None
                        else:
                            stale = None
                    else:
                        stale = None
                else:
                    stale = None
            if stale is not None:
                stale.release()
            if hit is None and (directory / META_FILE).is_file():
                # Recovery may wait minutes. Never hold the cache-wide mutex
                # while preparing this one version; its path lock excludes opens.
                prepare_workspace(directory, workspace_id(source_id, version))
            return self._open_cached(source_id, version, expected_dimension=expected_dimension, lease=lease)

    def _open_cached(self, source_id: str, version: int, *, expected_dimension: int | None,
                     lease: bool) -> tuple[KnowledgeWorkspace, KnowledgeMeta]:
        key = (source_id, version)
        with self._lock:
            hit = self._items.get(key)
            if hit is None:
                directory = version_dir(self.root, source_id, version)
                if not (directory / META_FILE).is_file():
                    raise NotFound(f"知识库版本不存在：{source_id} v{version}")
                meta = KnowledgeMeta.load(directory)
            else:
                meta = hit.meta
            if expected_dimension is not None and meta.dimension != expected_dimension:
                raise Conflict(
                    f"知识库由 {meta.model}（{meta.dimension} 维）构建，与当前检索模型（{expected_dimension} 维）不一致，请重建",
                    code="embedding_mismatch",
                )
            if meta.schema_version != KNOWLEDGE_SCHEMA_VERSION:
                raise Conflict("知识库由旧版本引擎构建，请重新初始化该数据源", code="knowledge_outdated")
            if hit is None:
                ws = open_workspace(directory, workspace_id(source_id, version), entity_set(meta.dimension))
                hit = _Entry(ws, meta, time.monotonic(), estimated_workspace_bytes(ws, directory))
                self._items[key] = hit
                # Existing versions prepare their sidecar while the source is
                # opening; reads retain the old path until it is ready.
                prepare_sidecar = getattr(ws, "value_sidecar", None)
                if callable(prepare_sidecar):
                    prepare_sidecar()
                prepare_knowledge = getattr(ws, "knowledge_sidecar", None)
                if callable(prepare_knowledge):
                    prepare_knowledge()
            hit.at = time.monotonic()
            hit.users += int(lease)
            self._items.move_to_end(key)
            released = self._evict_locked(protect=key)
        self._release(released)
        return hit.ws, hit.meta

    def release(self, source_id: str, version: int) -> None:
        with self._lock:
            key = (source_id, version)
            entry = self._items.get(key)
            if entry is None or entry.users <= 0:
                return
            entry.users -= 1
            if not entry.users:
                entry.size = estimated_workspace_bytes(entry.ws, version_dir(self.root, *key))
                if entry.retired and not self._source_pins.get(source_id):
                    released = [self._detach(key)]
                else:
                    released = []
            else:
                released = []
            # # A completed question must retain the version it just warmed. Other
            # idle versions can still be retired to admit a different version.
            released.extend(self._evict_locked(protect=key))
        self._release(released)

    def adopt(self, source_id: str, version: int, ws: KnowledgeWorkspace, meta: KnowledgeMeta) -> None:
        """Take ownership of a completed, reconnected candidate without opening HB again."""
        key = (source_id, version)
        directory = version_dir(self.root, source_id, version)
        try:
            if ws.directory.resolve() != directory.resolve() or ws.id != workspace_id(*key):
                raise ValueError("workspace does not belong to the candidate version")
            if meta.dimension != ws.entities.dimension or meta.schema_version != KNOWLEDGE_SCHEMA_VERSION:
                raise ValueError("workspace does not match the candidate metadata")
            with self._lock:
                previous = self._items.get(key)
                if previous is not None and (previous.users or self._source_pins.get(source_id)):
                    raise Conflict("候选知识库正在使用，不能替换工作区")
                if previous is not None:
                    previous_ws = self._detach(key)
                else:
                    previous_ws = None
                self._items[key] = _Entry(ws, meta, time.monotonic(), estimated_workspace_bytes(ws, directory))
                released = self._evict_locked(protect=key)
            self._release(([previous_ws] if previous_ws else []) + released)
        except BaseException:
            ws.release()
            raise

    def in_use_versions(self, source_id: str) -> set[int]:
        with self._lock:
            return {version for (sid, version), entry in self._items.items()
                    if sid == source_id and (entry.users or self._source_pins.get(sid))}

    def warm(self, targets: Iterable[tuple[str, int]], *, reason: str) -> dict[tuple[str, int], float]:
        opened: dict[tuple[str, int], float] = {}
        for source_id, version in targets:
            started = time.perf_counter()
            leased = False
            try:
                ws, _ = self.open(source_id, version, expected_dimension=None, lease=True)
                leased = True
                opened_at = time.perf_counter()
                index = ws.column_index()
                opened[(source_id, version)] = time.perf_counter() - started
                log.info("预热知识库（%s）：%s v%s 打开 %.1f 秒，列向量索引 %d 列 %.1f 秒", reason, source_id, version,
                         opened_at - started, index.size, opened[(source_id, version)] - (opened_at - started))
            except Exception as exc:  # noqa: BLE001
                log.warning("预热知识库失败（%s）：%s v%s：%s", reason, source_id, version, exc)
            finally:
                if leased:
                    self.release(source_id, version)
        return opened

    def _detach(self, key: tuple[str, int]):
        entry = self._items.pop(key, None)
        return entry.ws if entry is not None else None

    @staticmethod
    def _release(items) -> None:
        for ws in items or ():
            if ws is not None:
                ws.release()

    def _evict_locked(self, *, protect: tuple[str, int] | None = None):
        released = []
        now = time.monotonic()
        for key, entry in list(self._items.items()):
            if key != protect and not entry.users and not self._source_pins.get(key[0]) and (entry.retired or self.idle_s is not None and now - entry.at > self.idle_s):
                released.append(self._detach(key))
        total = sum(entry.size for entry in self._items.values())
        for key, entry in list(self._items.items()):
            if total <= self.budget_bytes and (self.capacity is None or len(self._items) <= self.capacity):
                break
            if key == protect or entry.users or self._source_pins.get(key[0]):
                continue
            total -= entry.size
            released.append(self._detach(key))
        return released

    def drop(self, source_id: str, version: int | None = None, *, except_version: int | None = None) -> None:
        released = []
        with self._lock:
            for key, entry in list(self._items.items()):
                if key[0] == source_id and key[1] != except_version and (version is None or key[1] == version):
                    if entry.users or self._source_pins.get(source_id):
                        entry.retired = True
                    else:
                        released.append(self._detach(key))
        self._release(released)

    def close_all(self) -> None:
        released = []
        with self._lock:
            for key, entry in list(self._items.items()):
                if entry.users or self._source_pins.get(key[0]):
                    entry.retired = True
                else:
                    released.append(self._detach(key))
        self._release(released)
