"""知识库版本目录 = 一个 HB 工作区（默认 main=SQLite 文件、vec=Chroma 目录），带着它那一套实体类。"""

from __future__ import annotations

import logging
import json
import threading
import time
import warnings
import weakref
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from rubiksql_hb.chroma_batch import batch_chroma_backend
from rubiksql_hb.sql_batch import batch_sql_backend
from rubiksql_hb.query_policy import validate_query_spec

from .column_index import ColumnIndex
from .context import ensure_context
from .entities import EntitySet
from .index_recovery import STATE_FILE, guard_backend, recover_pending, state_error
from .persisted_generation import (DEPENDENCIES, bump_generation, entity_name,
                                   generation_token, writing_generation)
from .chroma_freshness import (bind_native_freshness, native_operation, native_path,
                               native_write, reconnect_native_freshness, unbind_native_freshness)

log = logging.getLogger(__name__)

# HB releases its facade without retiring Chroma's System. Track engine facades
# so the final release can retire it without stopping another facade (including
# a same-version incoming cache replacement). Do not close individual clients:
# Chroma refcounts are keyed only by path, so a stale client from a reset System
# would decrement the replacement System's references.
_lifecycle_lock = threading.RLock()
_live_workspaces: dict[Path, weakref.WeakSet] = {}
_open_locks: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def workspace_open_lock(directory: Path):
    """Serialize one version's open/recovery without blocking other paths."""
    target = (directory / CHROMA_DIR).resolve()
    with _lifecycle_lock:
        lock = _open_locks.get(target)
        if lock is None:
            lock = threading.RLock()
            _open_locks[target] = lock
        return lock


def prepare_workspace(directory: Path, ws_id: str) -> None:
    with workspace_open_lock(directory):
        state_path = directory / STATE_FILE
        if not state_path.is_file():
            return
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["status"] not in {"pending", "recovering"}:
            return
        target = (directory / CHROMA_DIR).resolve()
        with _lifecycle_lock:
            if _live_workspaces.get(target):
                raise state_error(directory, state)
            from .chroma_persist import reset_chroma_system

            reset_chroma_system(target)
        # Only this path's lock is held during subprocess reads and replay.
        recover_pending(directory, ws_id)


class KnowledgeWorkspace:
    """对 HB 工作区的薄封装：只暴露引擎需要的读写与检索。"""

    def __init__(self, ws: Any, ws_id: str, directory: Path, entities: EntitySet) -> None:
        batch_sql_backend(ws.backends.get("main"))
        batch_chroma_backend(ws.backends.get("vec"))
        self._ws = ws
        self.id = ws_id
        self.directory = directory
        self.entities = entities
        self._column_index: ColumnIndex | None = None
        self._table_catalogs: dict[tuple, Any] = {}
        self._index_lock = threading.Lock()
        self._wording_names: dict[tuple, Any] = {}
        self._wording_names_epoch = 0
        self._wording_names_lock = threading.Lock()
        self._value_sidecar_manager = None
        self._released = False
        self._registered_chroma_directory: Path | None = None
        guard_backend(self.vec_backend(), directory)
        self._knowledge_sidecar_manager = None
        self._metadata_cache: dict[tuple, Any] = {}
        self._metadata_lock = threading.RLock()
        self._metadata_generations: dict[tuple, tuple] = {}
        self._local_generations: dict[str, int] = {}
        self._column_generation = None
        bind_native_freshness(self)

    # ---- 写 ----
    def upsert_many(self, entity: type, rows: list[dict[str, Any]]) -> list[str]:
        if not rows:
            return []
        from heavenbase.workspace.catalog.entity import Catalog

        # Keep HB's lock order so the absence check and write share the same
        # workspace boundary. Only explicit, unchanged object IDs qualify.
        with native_write(self) as commit, writing_generation(getattr(self, "directory", None), entity, observer=commit), self._ws._lock:
            schema = entity.schema()
            replay_single = False
            if entity is getattr(getattr(self, "entities", None), "Rule", None) and any(
                isinstance(row, dict) and row.get("desc_vec") is not None for row in rows
            ):
                backend = self.vec_backend()
                collection = backend._collection(schema.entity_id) if getattr(backend, "identifier", "") == "chroma" else None
                if collection is not None and collection.count() == 0:
                    # Personal rules can be the first writes after publication.
                    # Configure their writer before it exists, just as Builder
                    # does for columns/enums; never modify a live rule writer.
                    from .chroma_persist import prepare_first_rule_write

                    replay_single = prepare_first_rule_write(self, entity, len(rows), collection)
            object_ids = [row.get("object_id") if isinstance(row, dict) else None for row in rows]
            mode = "merge"
            if schema.pk_name == "object_id" and all(isinstance(value, str) and value for value in object_ids):
                mode = "fresh"
                # Match HB's bounded ID-lookup size; never bind an entire large
                # entity group. Query projection is public, not SQL pushdown.
                for start in range(0, len(object_ids), 500):
                    found = self._ws.query(Catalog).where({
                        "target_entity": {"$eq": schema.entity_id},
                        "target_id": {"$in": object_ids[start:start + 500]},
                    }).select("target_id").limit(1).execute().rows()
                    if any(found):
                        mode = "merge"
                        break
            # One call retains HB's complete-batch validation and merge behavior
            # on resumed/mixed batches, including existing Catalog lifecycle.
            written = list(self._ws.upsert_many(entity, rows, catalog_mode=mode))
            if replay_single:
                self._ws.upsert_many(entity, rows, catalog_mode="merge")
        self.invalidate_indexes(entity, _published=True)
        return written

    def delete_many(self, entity: type, object_ids: list[str]) -> list[bool]:
        if not object_ids:
            return []
        with native_write(self) as commit, writing_generation(getattr(self, "directory", None), entity, observer=commit):
            deleted = list(self._ws.delete_many([(entity, object_id) for object_id in object_ids]))
        self.invalidate_indexes(entity, _published=True)
        return deleted

    def invalidate_indexes(self, entity: type | str | None = None, *, _published=False) -> None:
        """Invalidate only projections of the written entity; rules never evict schema indexes."""
        name = entity if isinstance(entity, str) else getattr(entity, "__name__", None)
        directory = getattr(self, "directory", None)
        if name is not None and directory is not None and not _published:
            bump_generation(directory, name)
        local = getattr(self, "_local_generations", None)
        if local is not None:
            changed = entity_name(name)
            for key in ([changed] if changed else DEPENDENCIES["values"] + ("rules", "examples", "database")):
                local[key] = local.get(key, 0) + 1
        with self._index_lock:
            if name is None or name in {"Column", "ColumnEntity"}:
                self._column_index = None
            if (getattr(self, "_metadata_lock", None) is None and
                    (name is None or name in {"Column", "ColumnEntity", "Table", "TableEntity", "Database", "DatabaseEntity"})):
                getattr(self, "_table_catalogs", {}).clear()
            manager = getattr(self, "_value_sidecar_manager", None)
            knowledge_manager = getattr(self, "_knowledge_sidecar_manager", None)
        # A published facade may have retired its managers when reconnecting
        # Chroma. Its persisted generations still exist and must also be
        # invalidated by later writes before the first indexed read.
        if name is not None and directory is not None:
            if (knowledge_manager is None and name in {"Rule", "RuleEntity", "Example", "ExampleEntity"}
                    and (directory / "engine_knowledge_sidecar" / "ready.json").is_file()):
                knowledge_manager = self._knowledge_manager()
            if (manager is None and name in {"EnumValue", "EnumValueEntity", "Column", "ColumnEntity", "Table", "TableEntity"}
                    and (directory / "engine_sidecar" / "ready.json").is_file()):
                manager = self._value_manager()
        # Retire the scalar source before clearing its derived caches. Otherwise
        # a concurrent cache loader can repopulate them from the old generation
        # between the clear and the retirement.
        if knowledge_manager is not None:
            if name is None:
                knowledge_manager.close()
                self._knowledge_sidecar_manager = None
            else:
                knowledge_manager.invalidate(name)
        if manager is not None:
            if name is None:
                manager.close()
                self._value_sidecar_manager = None
            else:
                manager.invalidate(name)
        metadata_lock = getattr(self, "_metadata_lock", None)
        if metadata_lock is not None:
            with metadata_lock:
                groups = ({"names", "descriptions", "rules", "catalog"} if name is None else
                          {"names", "descriptions", "catalog"} if name in {"Table", "TableEntity", "Column", "ColumnEntity"} else
                          {"catalog"} if name in {"Database", "DatabaseEntity"} else
                          {"descriptions", "rules"} if name in {"Rule", "RuleEntity"} else set())
                if "catalog" in groups:
                    self._table_catalogs.clear()
                for key in list(self._metadata_cache):
                    if key[0] in groups:
                        del self._metadata_cache[key]
                        getattr(self, "_metadata_generations", {}).pop(key, None)
        if name is None or name in {"Column", "ColumnEntity", "Table", "TableEntity"}:
            with self._wording_names_lock:
                self._wording_names_epoch += 1
                self._wording_names.clear()
        elif name in {"EnumValue", "EnumValueEntity"}:
            # Upstream wording caches enum codes with schema names. Retire only
            # those codes; an enum write does not change table/column names.
            with self._wording_names_lock:
                for names in self._wording_names.values():
                    names.codes = None

    def cache_generation(self, group):
        """Dependency epochs, observed from disk so other writers cannot stay hidden."""
        dependencies = DEPENDENCIES.get(group, (group,))
        directory = getattr(self, "directory", None)
        persisted = generation_token(directory, dependencies) if directory is not None else (None,) * len(dependencies)
        local = getattr(self, "_local_generations", {})
        return persisted, tuple(local.get(name, 0) for name in dependencies)

    def cached_metadata(self, group, key, load):
        """Retain scalar version metadata independently of the HB context lock."""
        lock = getattr(self, "_metadata_lock", None)
        cache = getattr(self, "_metadata_cache", None)
        if lock is None or cache is None:
            # Legacy scalar adapters may intentionally bypass __init__ and
            # have no resident-cache lifecycle. Keep their original reader.
            return load()
        with lock:
            generations = getattr(self, "_metadata_generations", None)
            if generations is None:
                generations = self._metadata_generations = {}
            cache_key = (group, key)
            generation_key = cache_key
            if group == "catalog":
                # Keep the existing accounting/inspection surface, but only
                # this cache owns catalogs, under the metadata publication lock.
                cache, cache_key = self._table_catalogs, (key,)
            while True:
                generation = self.cache_generation(group)
                if cache_key in cache and generations.get(generation_key) == generation:
                    return cache[cache_key]
                value = load()
                if self.cache_generation(group) != generation:
                    continue
                cache[cache_key] = value
                generations[generation_key] = generation
                return value

    def schema_names(self, source_id):
        from .projected_rows import source_rows
        def load():
            where = {"db_id": {"$eq": source_id}}
            tables = self.read_knowledge_sidecar(lambda index: index.rows(
                self.entities.Table, where=where, fields=["name"], order=["object_id"]))
            columns = self.read_knowledge_sidecar(lambda index: index.rows(
                self.entities.Column, where=where, fields=["table_name", "name"], order=["object_id"]))
            return (tables if tables is not None else source_rows(self, self.entities.Table, source_id, ["name"]),
                    columns if columns is not None else source_rows(self, self.entities.Column, source_id, ["table_name", "name"]))
        return self.cached_metadata("names", source_id, load)

    def rule_metadata(self, source_id):
        from .projected_rows import source_rows
        fields = [name for name in self.entities.Rule.schema().fields
                  if not name.endswith("_vec")]
        def load():
            rows = self.read_knowledge_sidecar(lambda index: index.rows(
                self.entities.Rule, where={"db_id": {"$eq": source_id}}, fields=fields, order=["object_id"]), start=False)
            # An unsupported projection falls back to the native reader, not
            # rows()'s rule cache, which is the value currently being loaded.
            fallback = SimpleNamespace(_ws=self._ws, rows=self._native_rows)
            return rows if rows is not None else source_rows(fallback, self.entities.Rule, source_id, fields)
        return self.cached_metadata("rules", source_id, load)

    def rule_owners(self, source_id):
        """Split scalar rule identities once, retaining each owner's row order."""
        from ..knowledge.user_rules import rule_owner
        def load():
            owners = {}
            for row in self.rule_metadata(source_id):
                owners.setdefault(rule_owner(row.get("tags")), []).append(row)
            return owners
        return self.cached_metadata("rules", (source_id, "owners"), load)

    def read_knowledge_sidecar(self, read, *, start=True):
        """Lease one generation, retrying a concurrent retirement before fallback.

        Scalar rule checks also run while a candidate is still being written.
        They use ready projections or inline scalar rows, without starting a
        vector export against the candidate's mutable Chroma collections.
        """
        if not hasattr(self, "_knowledge_sidecar_manager"):
            # Older adapters and deliberately partial workspace fixtures retain
            # the existing projected read path.
            return None
        from .knowledge_index import SidecarUnavailable
        for _ in range(2):
            sidecar = self.knowledge_sidecar() if start else self._knowledge_manager().get_ready()
            if sidecar is None:
                return None
            try:
                with sidecar.reading():
                    return read(sidecar)
            except SidecarUnavailable:
                continue
        return None

    def _knowledge_manager(self):
        from .knowledge_index import KnowledgeIndexManager
        with self._index_lock:
            if self._knowledge_sidecar_manager is None:
                self._knowledge_sidecar_manager = KnowledgeIndexManager(self)
            return self._knowledge_sidecar_manager

    def knowledge_sidecar(self):
        return self._knowledge_manager().get_or_start()

    def build_knowledge_sidecar(self):
        return self._knowledge_manager().build_now()

    def _value_manager(self):
        from .value_sidecar import ValueSidecarManager
        with self._index_lock:
            if self._value_sidecar_manager is None:
                self._value_sidecar_manager = ValueSidecarManager(self)
            return self._value_sidecar_manager

    def value_sidecar(self):
        """Existing versions use the original path while their one background export runs."""
        return self._value_manager().get_or_start()

    def build_value_sidecar(self):
        """Publication and explicit warmup create the version's immutable sidecar."""
        result = self._value_manager().build_now()
        self.build_knowledge_sidecar()
        return result

    # ---- 常驻索引 ----
    def column_index(self) -> ColumnIndex:
        """全部列向量的常驻索引；第一次调用时建立（预热会提前调用），写入后作废重建。"""
        with self._index_lock:
            while True:
                generation = self.cache_generation("columns")
                if self._column_index is not None and getattr(self, "_column_generation", None) == generation:
                    return self._column_index
                started = time.perf_counter()
                index = ColumnIndex.load(self.vec_backend(), self.entities.Column.schema().entity_id, self.entities.dimension)
                if self.cache_generation("columns") != generation:
                    del index
                    continue
                log.info("列向量索引：%s %d 列 × %d 维，%.0f MB，读取 %.1f 秒", self.id, index.size, self.entities.dimension, index.nbytes / 1e6, time.perf_counter() - started)
                self._column_index = index
                self._column_generation = generation
                return self._column_index

    # ---- 读 ----
    def rows(self, entity: type, where: dict[str, Any] | None = None, select: list[str] | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        # Personal-rule writes perform title checks as well as check_write.
        # Those scalar source reads must not hydrate every rule vector again.
        if (entity is not None and entity is getattr(getattr(self, "entities", None), "Rule", None) and
                select and all(isinstance(field, str) for field in select) and
                len(set(select)) == len(select) and
                getattr(self, "_metadata_cache", None) is not None and
                isinstance(where, dict) and set(where) == {"db_id"} and
                isinstance(where["db_id"], dict) and set(where["db_id"]) == {"$eq"} and
                isinstance(where["db_id"]["$eq"], str) and
                all(field in entity.schema().fields and not field.endswith("_vec") for field in select) and
                (limit is None or (type(limit) is int and limit > 0))):
            fields = list(dict.fromkeys(["object_id", *select]))
            rows = self.rule_metadata(where["db_id"]["$eq"])
            return [{field: deepcopy(row.get(field)) for field in fields} for row in rows[:limit]]
        return self._native_rows(entity, where, select, limit)

    def _native_rows(self, entity, where=None, select=None, limit=None):
        query = self._ws.query(entity)
        if where:
            query = query.where(where)
        if select:
            query = query.select(*select)
        if limit is not None:
            query = query.limit(limit)
        return list(query.execute().rows())

    def near(self, entity: type, field: str, vector: list[float], *, top_k: int, where: dict[str, Any] | None = None, select: list[str]) -> list[dict[str, Any]]:
        """HB 穷举检索（exact=True）的声明点；列检索不走这里，走 column_index 的常驻矩阵。"""
        if top_k <= 0:
            return []
        query = self._ws.query(entity)
        if where:
            query = query.where(where)
        return list(query.near(field, vector, top_k=top_k, metric="cosine", exact=True).select(*select, "score").execute().rows())

    def count(self, entity: type, where: dict[str, Any] | None = None) -> int:
        return len(self.rows(entity, where, select=["object_id"]))

    def query_json(self, entity: type, spec: dict[str, Any]) -> dict[str, Any]:
        """执行知识层已校验、已加权限范围的 HB 查询规格，返回普通结果帧。"""
        validate_query_spec(spec)
        frame = self._ws.query_json(entity, spec).execute()
        return {"columns": list(frame.to_dict()["columns"]), "rows": list(frame.rows())}

    # ---- 后端 ----
    def vec_backend(self) -> Any:
        return self._ws.backends.get("vec")

    def assert_capabilities(self) -> None:
        main = self._ws.backends.get("main").tag("storage-roles").value
        vec = self._ws.backends.get("vec").tag("storage-roles").value
        if "row" not in main or "vector" not in vec:
            raise RuntimeError(f"知识库后端能力不符：main={main} vec={vec}")

    def release(self) -> None:
        with _lifecycle_lock:
            if self._released:
                return
            self._released = True
        self.invalidate_indexes()
        with _lifecycle_lock, native_operation(self):
            try:
                self._ws.release()
            except Exception:  # noqa: BLE001
                pass
            unbind_native_freshness(self)
            directory = self._registered_chroma_directory
            if directory is not None:
                live = _live_workspaces.get(directory)
                if live is not None:
                    live.discard(self)
                    if not live:
                        from .chroma_persist import reset_chroma_system

                        _live_workspaces.pop(directory, None)
                        # HB release() unregisters the facade but leaves its
                        # SQLAlchemy pool alive. Close the directory-specific
                        # pool once the final facade has left, before rmtree.
                        database = getattr(self._ws.backends.get("main"), "db", None)
                        if database is not None:
                            database.engine.dispose()
                        reset_chroma_system(directory)
                self._registered_chroma_directory = None

    def reconnect_after_publish(self) -> None:
        """Retain this exclusive writer's HB facade, replacing its Chroma connection.

        The candidate has not entered the shared cache yet. Chroma 1.5.9 must
        discard its System after the final persistence configuration change;
        keeping the facade preserves SQLite, entity registration and routing.
        HB currently has no public reconnect hook. Its Chroma adapter's narrow
        reconnect hook preserves schemas and reopens the same database; no
        vector is read through the retired client.
        """
        backend = self.vec_backend()
        if getattr(backend, "identifier", "") != "chroma":
            return
        reconnect = getattr(backend, "_refresh_workspace", None)
        if not callable(reconnect):
            raise RuntimeError("Chroma adapter cannot reconnect a completed workspace")
        self.invalidate_indexes()
        reconnect_native_freshness(self)
        if getattr(backend, "client", None) is None:
            raise RuntimeError("Chroma reconnect failed after knowledge persistence")


#: 版本目录下 Chroma 数据所在的子目录名；构建器释放工作区后按它重置 chromadb 的进程内连接缓存
CHROMA_DIR = "chroma_db"


def backends_for(directory: Path, ws_id: str) -> dict[str, Any]:
    return {
        "main": {"type": "sqlite", "database": (directory / f"{ws_id}.db").resolve().as_uri()},
        "vec": {"type": "chroma", "path": (directory / CHROMA_DIR).resolve().as_uri()},
    }


def open_workspace(directory: Path, ws_id: str, entities: EntitySet) -> KnowledgeWorkspace:
    """用空 manifest 打开 detached 工作区并注册这一维度的实体类。"""
    # Hold through registration: an incoming client already shares the native
    # System before its engine facade exists, so final release must not race it.
    with workspace_open_lock(directory):
        prepare_workspace(directory, ws_id)
        with _lifecycle_lock:
            ensure_context()
            import heavenbase as hb
            with native_path(directory, hb.DEFAULT_CONTEXT):
                return _open_workspace(directory, ws_id, entities)


def _open_workspace(directory: Path, ws_id: str, entities: EntitySet) -> KnowledgeWorkspace:
    ensure_context()
    directory.mkdir(parents=True, exist_ok=True)
    target = (directory / CHROMA_DIR).resolve()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import heavenbase as hb
        from heavenbase.workspace.manifest import WorkspaceManifest

        ws = hb.HeavenBase.from_manifest(WorkspaceManifest(id=ws_id), backends=backends_for(directory, ws_id), detached=True)
        try:
            for entity in entities.all:
                ws.register(entity)
            wrapped = KnowledgeWorkspace(ws, ws_id, directory, entities)
            wrapped.assert_capabilities()
            if getattr(wrapped.vec_backend(), "identifier", "") == "chroma":
                _live_workspaces.setdefault(target, weakref.WeakSet()).add(wrapped)
                wrapped._registered_chroma_directory = target
            return wrapped
        except Exception:
            ws.release()
            raise
