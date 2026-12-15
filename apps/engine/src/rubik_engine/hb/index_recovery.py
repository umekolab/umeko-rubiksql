"""Recover a stopped version's HNSW files using existing local vectors or WAL.

Chroma's documented recovery is to retire the binary segment and replay its
WAL. Its default automatic pruning can remove vectors, so replay is permitted
only when the retained operations prove the complete current vector content.
No source connection, text embedding, or model is used here.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import closing
import json
import logging
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from uuid import UUID, uuid4
from types import SimpleNamespace

from ..errors import Unavailable
from .chroma_persist import reset_chroma_system
from .chroma_retry import retry_chroma_busy

log = logging.getLogger(__name__)
STATE_FILE = "index-recovery.json"


class KnowledgeIndexUnavailable(Unavailable):
    code = "knowledge_index_damaged"


class _ContentMismatch(ValueError):
    pass


_LOCAL_ONLY = "自动本地恢复不会读取源数据库或调用模型；管理员重建会照常读取源数据库，并按构建设置使用模型。"


def is_hnsw_failure(error: BaseException) -> bool:
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        text = str(error).lower()
        if "error loading hnsw index" in text or "hnsw segment reader" in text:
            return True
        error = error.__cause__ or error.__context__
    return False


def _identity(directory: Path) -> tuple[str, str | int]:
    path = directory / "meta.json"
    if path.is_file():
        meta = json.loads(path.read_text(encoding="utf-8"))
        return meta["source_id"], meta["version"]
    return directory.parent.name, directory.name.removeprefix("v")


def _save(directory: Path, state: dict) -> None:
    temporary = directory / f".index-recovery-{uuid4()}.tmp"
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(directory / STATE_FILE)


def state_error(directory: Path, state: dict) -> KnowledgeIndexUnavailable:
    source, version = _identity(directory)
    advice = state["message"]
    if not state.get("disk_failure_confirmed") or (state["status"] != "needs_rebuild" and "请管理员重建" in advice):
        advice = "可能是临时读取失败，请稍后重试；仍失败时请重启引擎后重试。"
    advice = advice.replace("系统不会重新调用模型或读取源数据库。", _LOCAL_ONLY)
    message = f"数据源 {source} 的知识库 v{version} 检索索引无法读取。{advice}"
    return KnowledgeIndexUnavailable(message, detail={"source_id": source, "version": version,
                                                      "index_status": state["status"],
                                                      "disk_failure_confirmed": bool(state.get("disk_failure_confirmed"))})


def record_failure(directory: Path, collections: list[dict], error: BaseException) -> KnowledgeIndexUnavailable:
    state = {"status": "pending", "collections": collections,
             "message": "可能是临时读取失败，系统将在下次打开时重新检查。请稍后重试；仍失败时请重启引擎后重试。"}
    path = directory / STATE_FILE
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["status"] == "needs_rebuild":
            state = previous
    _save(directory, state)
    source, version = _identity(directory)
    log.error("知识库 HNSW 索引读取失败 source=%s version=%s collections=%s: %s",
              source, version, [item["name"] for item in collections], str(error))
    return state_error(directory, state)


class _GuardedCollection:
    def __init__(self, collection, directory: Path, database: str):
        self._collection, self._directory, self._database = collection, directory, database

    def __getattr__(self, name):
        value = getattr(self._collection, name)
        if name not in {"get", "query", "upsert", "add", "update", "delete", "modify", "count"}:
            return value

        def call(*args, **kwargs):
            try:
                return retry_chroma_busy(lambda: value(*args, **kwargs))
            except Exception as error:
                if not is_hnsw_failure(error):
                    raise
                raise record_failure(self._directory, [{"database": self._database,
                                      "name": self._collection.name}], error) from error
        return call


def guard_backend(backend, directory: Path) -> None:
    """Observe actual index operations, preserving lazy loading and read routes."""
    if getattr(backend, "identifier", None) != "chroma" or getattr(backend, "_rubik_recovery_guard", False):
        return
    original = backend._collection

    def collection(entity_id):
        return _GuardedCollection(retry_chroma_busy(lambda: original(entity_id)), directory, backend.client.database)

    backend._collection = collection
    backend._rubik_recovery_guard = True


@dataclass
class _Plan:
    database: str
    name: str
    segment: str
    ids: set[str]
    dimension: int
    stored: dict | None = None


def _stored_vectors(directory: Path, ws_id: str, name: str, live: set[str], dimension: int) -> dict | None:
    # These primary vector fields have an authoritative scalar-side copy in
    # the current entity schema. Never substitute a different embedding field.
    field = None
    if name in {"rule_entity", "synonym_entity"}:
        from heavenbase.backends.vector.chroma import ChromaBackend
        from .entities import entity_set

        entities = entity_set(dimension)
        entity = entities.Rule if name == "rule_entity" else entities.Synonym
        schema = entity.schema()
        primary = ChromaBackend._vector_field(SimpleNamespace(_schemas={schema.entity_id: schema}), schema.entity_id)
        field = primary.name if primary is not None else None
    local_db = directory / f"{ws_id}.db"
    if field is not None and local_db.is_file():
        try:
            with closing(sqlite3.connect(local_db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                rows = db.execute(f'SELECT object_id,json_array_length("{field}") FROM "{name}" WHERE "{field}" IS NOT NULL').fetchall()
            if {row[0] for row in rows} == live and all(row[1] == dimension for row in rows):
                return {"kind": "main", "path": str(local_db.resolve()), "table": name, "field": field}
        except sqlite3.Error:
            pass
    if name != "enum_value_entity":
        return None
    # Reuse the existing version/identity checks and ready-only loader. This
    # never starts a sidecar build or reads the source database.
    from .value_sidecar import ValueSidecarManager, _identity as sidecar_identity
    import numpy as np

    workspace = SimpleNamespace(directory=directory, id=ws_id)
    manager = ValueSidecarManager(workspace)
    try:
        sidecar = manager._load_ready(sidecar_identity(workspace))
        if sidecar is None:
            return None
        rows = list(sidecar._enums.execute("SELECT object_id,vector_row FROM enums ORDER BY vector_row"))
        path = sidecar.enum_directory / "enum_vectors.npy"
        matrix = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            if (matrix.dtype == np.float32 and matrix.shape == (len(live), dimension)
                    and {row["object_id"] for row in rows} == live
                    and [row["vector_row"] for row in rows] == list(range(len(live)))):
                return {"kind": "enum_sidecar", "path": str((sidecar.enum_directory / "enums.sqlite").resolve()),
                        "vectors": str(path.resolve())}
        finally:
            matrix._mmap.close()
    except (OSError, ValueError, KeyError, sqlite3.Error):
        return None
    finally:
        manager.close()
    return None


def _wal_complete(db, collection_id, dimension, live, full_history):
    present, proven = set(), set()
    for operation, object_id, size, encoding in db.execute(
        "SELECT operation,id,length(vector),encoding FROM embeddings_queue WHERE topic LIKE ? ORDER BY seq_id",
        ("%/" + collection_id,)):
        valid = dimension is not None and size == dimension * {"FLOAT32": 4, "FLOAT64": 8}.get(encoding, 0)
        if operation == 3:
            present.discard(object_id)
            proven.discard(object_id)
        elif operation in (0, 2):
            if operation == 2 or object_id not in present:
                if not valid:
                    return False
                present.add(object_id)
                if operation == 2 or full_history:
                    proven.add(object_id)
        elif operation == 1:
            if object_id in present and size is not None and not valid:
                return False
        else:
            return False
    return present == live and live.issubset(proven)


def _plans(db: sqlite3.Connection, collections: list[dict], directory: Path, ws_id: str) -> list[_Plan]:
    first, last, count = db.execute("SELECT min(seq_id),max(seq_id),count(*) FROM embeddings_queue").fetchone()
    full_history = first == 1 and count == last
    plans = []
    for item in collections:
        row = db.execute("SELECT c.id,c.dimension,s.id FROM collections c JOIN databases d ON c.database_id=d.id "
                         "JOIN segments s ON s.collection=c.id WHERE d.name=? AND c.name=? AND s.scope='VECTOR'",
                         (item["database"], item["name"])).fetchone()
        if row is None:
            raise ValueError("该版本缺少索引的本地记录")
        collection_id, dimension, segment = row
        if str(UUID(segment)) != segment:
            raise ValueError("索引目录标识无效")
        live = {row[0] for row in db.execute(
            "SELECT e.embedding_id FROM embeddings e JOIN segments s ON e.segment_id=s.id WHERE s.collection=?",
            (collection_id,))}
        stored = None
        if not _wal_complete(db, collection_id, dimension, live, full_history):
            stored = _stored_vectors(directory, ws_id, item["name"], live, dimension)
            if stored is None:
                raise ValueError(f"本地日志已清理，且没有完整的原向量副本（需 {len(live)} 条）")
        plans.append(_Plan(item["database"], item["name"], segment, live, dimension or 0, stored))
    return plans


def _remove_owned(path: Path, root: Path) -> None:
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or path.resolve() == root.resolve():
        raise ValueError("恢复目录超出此知识库版本")
    if path.exists():
        shutil.rmtree(path)


def _read_in_fresh_process(directory: Path, collections: list[dict], restores: list[dict] | None = None,
                           expected: Path | None = None) -> tuple[int, dict]:
    """Native readers run separately so Windows file handles die before rename."""
    request = directory / f".index-reader-{uuid4()}.json"
    request.write_text(json.dumps({"directory": str(directory.resolve()), "collections": collections,
                                   "restores": restores or [], "expected": str(expected) if expected else None,
                                   "parent_pid": os.getpid()}), encoding="utf-8")
    env = {**os.environ, "PYTHON_DOTENV_DISABLED": "1", "ANONYMIZED_TELEMETRY": "False",
           "RUBIK_LLM_GATEWAY": "mock", "PYTHONPATH": os.pathsep.join(sys.path)}
    try:
        # 用 -c 导入后调用入口，不用 -m：发布版把本模块编译成扩展，runpy 拿不到代码对象（No code object available）
        result = subprocess.run([sys.executable, "-c", _READER_LAUNCH, str(request)],
                                env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                timeout=300, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            detail = json.loads(result.stdout)
        except ValueError:
            detail = {"message": "本地索引读取进程未能完成"}
        if not isinstance(detail, dict) or (result.returncode == 0 and detail.get("readable") is not True):
            return 3, {"message": "本地索引读取进程未返回完成结果"}
        return result.returncode, detail
    finally:
        request.unlink(missing_ok=True)


def _vector_rows(source: dict):
    """Stream authoritative saved vectors, without opening the source database."""
    with closing(sqlite3.connect(Path(source["path"]).as_uri() + "?mode=ro", uri=True)) as db:
        matrix = None
        if source["kind"] == "main":
            cursor = db.execute(f'SELECT object_id,"{source["field"]}" FROM "{source["table"]}" WHERE "{source["field"]}" IS NOT NULL ORDER BY object_id')
        else:
            import numpy as np
            matrix = np.load(source["vectors"], mmap_mode="r", allow_pickle=False)
            cursor = db.execute("SELECT object_id,vector_row FROM enums ORDER BY vector_row")
        try:
            for object_id, value in cursor:
                yield object_id, json.loads(value) if matrix is None else matrix[value].tolist()
        finally:
            if matrix is not None:
                matrix._mmap.close()


def _snapshot(db, plans, destination: Path):
    """Copy expected ids/vectors/metadata/documents BEFORE altering any files."""
    import numpy as np

    with closing(sqlite3.connect(destination)) as saved:
        saved.execute("CREATE TABLE expected (database_name TEXT, collection_name TEXT, id TEXT, vector BLOB, metadata TEXT, document TEXT, PRIMARY KEY(database_name,collection_name,id))")
        for plan in plans:
            collection_id = db.execute("SELECT c.id FROM collections c JOIN databases d ON c.database_id=d.id WHERE d.name=? AND c.name=?", (plan.database, plan.name)).fetchone()[0]
            prefix = (plan.database, plan.name)
            if plan.stored:
                for object_id, vector in _vector_rows(plan.stored):
                    saved.execute("INSERT INTO expected VALUES (?,?,?,?,NULL,NULL)", (*prefix, object_id, np.asarray(vector, dtype=np.float32).tobytes()))
            else:
                for operation, object_id, vector, encoding in db.execute("SELECT operation,id,vector,encoding FROM embeddings_queue WHERE topic LIKE ? ORDER BY seq_id", ("%/"+collection_id,)):
                    if operation == 3:
                        saved.execute("DELETE FROM expected WHERE database_name=? AND collection_name=? AND id=?", (*prefix, object_id))
                    elif vector is not None:
                        blob = np.frombuffer(vector, dtype={"FLOAT32": "<f4", "FLOAT64": "<f8"}[encoding]).astype(np.float32).tobytes()
                        if operation == 0:
                            saved.execute("INSERT OR IGNORE INTO expected VALUES (?,?,?,?,NULL,NULL)", (*prefix, object_id, blob))
                        elif operation == 1:
                            saved.execute("UPDATE expected SET vector=? WHERE database_name=? AND collection_name=? AND id=?", (blob, *prefix, object_id))
                        else:
                            saved.execute("INSERT INTO expected VALUES (?,?,?,?,NULL,NULL) ON CONFLICT(database_name,collection_name,id) DO UPDATE SET vector=excluded.vector", (*prefix, object_id, blob))
            ids = {row[0] for row in saved.execute("SELECT id FROM expected WHERE database_name=? AND collection_name=?", prefix)}
            if ids != plan.ids:
                raise ValueError("没有完整的原向量副本")
            rows = db.execute("SELECT e.embedding_id,m.key,m.string_value,m.int_value,m.float_value,m.bool_value FROM embeddings e JOIN segments s ON s.id=e.segment_id LEFT JOIN embedding_metadata m ON m.id=e.id WHERE s.collection=? ORDER BY e.id,m.key", (collection_id,))
            current, metadata, document = None, {}, None

            def store():
                saved.execute("UPDATE expected SET metadata=?,document=? WHERE database_name=? AND collection_name=? AND id=?", (json.dumps(metadata or None, ensure_ascii=False), document, *prefix, current))

            for object_id, key, string, integer, floating, boolean in rows:
                if object_id != current:
                    if current is not None:
                        store()
                    current, metadata, document = object_id, {}, None
                if key == "chroma:document":
                    document = string
                elif key is not None and not key.startswith("chroma:"):
                    metadata[key] = string if string is not None else integer if integer is not None else floating if floating is not None else bool(boolean)
            if current is not None:
                store()
            if saved.execute("SELECT count(*) FROM expected WHERE database_name=? AND collection_name=? AND metadata IS NULL", prefix).fetchone()[0]:
                raise ValueError("原索引的记录内容不完整")
        saved.commit()


def _rollback(directory: Path, state: dict):
    """Idempotent even when a previous process died during this rollback."""
    chroma = directory / "chroma_db"
    backup = directory / state["backup"]
    if backup.parent.resolve() != directory.resolve() or not backup.name.startswith(".index-recovery-"):
        raise ValueError("恢复备份目录无效")
    reset_chroma_system(chroma)
    with closing(sqlite3.connect((backup / "chroma.sqlite3").resolve().as_uri()+"?mode=ro", uri=True)) as saved:
        with closing(sqlite3.connect(chroma / "chroma.sqlite3")) as db:
            saved.backup(db)
    for item in state["segments"]:
        segment = str(UUID(item["id"]))
        original, target = backup / segment, chroma / segment
        if original.exists():
            _remove_owned(target, chroma)
            # Keep the backup intact until the complete rollback is committed.
            shutil.copytree(original, target)
        elif not item["existed"]:
            _remove_owned(target, chroma)
    state.update(status="pending", message="上次本地恢复未完成，原数据已还原。请重试。")
    state.pop("backup", None)
    state.pop("segments", None)
    _save(directory, state)
    _remove_owned(backup, directory)


def recover_pending(directory: Path, ws_id: str) -> bool:
    """Called with no live facade/System for this directory, before opening HB.

    Preserve the SQLite WAL and the old binary files until replay is verified.
    A Windows reader that has not released its handles leaves the version
    pending for a restart; it never causes deletion of the retained originals.
    """
    path = directory / STATE_FILE
    if not path.is_file():
        return False
    state = json.loads(path.read_text(encoding="utf-8"))
    if state["status"] == "recovering":
        try:
            _rollback(directory, state)
        except Exception as error:
            log.exception("未完成的本地索引恢复保留于 %s", state.get("backup"))
            raise state_error(directory, {**state, "message": "上次本地恢复尚未完成，原备份已保留。请检查磁盘空间和权限后重试。"}) from error
    if state["status"] == "recovered":
        return False
    if state["status"] == "needs_rebuild":
        return False  # Scalar rows remain available to the existing rebuild/carry path.
    chroma = directory / "chroma_db"
    database = chroma / "chroma.sqlite3"
    if not state.get("disk_failure_confirmed"):
        try:
            code, detail = _read_in_fresh_process(directory, state["collections"])
        except (subprocess.TimeoutExpired, OSError) as error:
            raise state_error(directory, state) from error
        if code == 0:
            state.update(status="recovered", message="已重新打开索引，磁盘数据无需修复。")
            _save(directory, state)
            return True
        if code != 2:
            raise state_error(directory, state)
        state["disk_failure_confirmed"] = True
        _save(directory, state)
    try:
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            plans = _plans(db, state["collections"], directory, ws_id)
    except (ValueError, sqlite3.Error) as error:
        reason = str(error) if isinstance(error, ValueError) else "本版本保存的数据不完整"
        state.update(status="needs_rebuild", message=f"{reason}，无法完成自动本地恢复。请管理员重建此数据源。{_LOCAL_ONLY}")
        _save(directory, state)
        log.error("%s", state_error(directory, state))
        return False

    backup = directory / f".index-recovery-{uuid4()}"
    try:
        backup.mkdir()
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            with closing(sqlite3.connect(backup / "chroma.sqlite3")) as saved:
                db.backup(saved)
            _snapshot(db, plans, backup / "expected.sqlite")
    except (OSError, sqlite3.Error, ValueError) as error:
        state["message"] = "无法为本地恢复保存原数据，索引尚未改动。请检查磁盘空间和权限后重试。"
        _save(directory, state)
        raise state_error(directory, state) from error
    state.update(status="recovering", backup=backup.name,
                 segments=[{"id": plan.segment, "existed": (chroma/plan.segment).exists()} for plan in plans])
    _save(directory, state)  # Durable journal precedes the first destructive move.
    try:
        for plan in plans:
            old = chroma / plan.segment
            if old.exists():
                old.rename(backup / plan.segment)
        restores = [{"database": plan.database, "name": plan.name, **plan.stored} for plan in plans if plan.stored]
        code, detail = _read_in_fresh_process(directory, state["collections"], restores, expected=backup / "expected.sqlite")
        if code == 4:
            raise _ContentMismatch("恢复后的索引内容与原数据不一致")
        if code:
            raise ValueError(detail.get("message", "本地索引回放未完成"))
    except Exception as error:
        try:
            _rollback(directory, state)
        except Exception:
            log.exception("索引恢复回滚未完成，原文件保留于 %s", backup)
            # Keep the recovering journal: a later open must retry rollback.
            raise state_error(directory, {**state, "message": "本地恢复未完成，原备份已保留。请检查磁盘空间和权限后重试。"}) from error
        if isinstance(error, _ContentMismatch):
            state.update(status="needs_rebuild", message=f"恢复后的索引内容与原数据不一致，原数据已还原。请管理员重建此数据源。{_LOCAL_ONLY}")
        else:
            state.update(status="pending", message="本地索引恢复未完成，原数据已还原。请稍后重试；仍失败时请重启引擎后重试。")
        _save(directory, state)
        raise state_error(directory, state) from error
    state.update(status="recovered", sources=[plan.stored["kind"] if plan.stored else "wal" for plan in plans],
                 message="已使用该版本保存的原向量或向量日志恢复索引，未读取源库或调用模型。")
    state.pop("backup", None)
    state.pop("segments", None)
    _save(directory, state)
    source, version = _identity(directory)
    log.info("知识库索引已恢复 source=%s version=%s：%s", source, version, state["message"])
    try:
        _remove_owned(backup, directory)
    except OSError:
        log.warning("已恢复的索引备份暂时无法清理：%s", backup)
    return True


def _watch_parent(parent_pid: int) -> None:
    """A killed Windows engine must not leave a native writer holding files."""
    if os.name != "nt":
        return
    import ctypes
    import threading

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    handle = kernel.OpenProcess(0x00100000, False, parent_pid)  # SYNCHRONIZE
    if not handle:
        raise SystemExit(5)

    def exit_with_parent():
        outcome = kernel.WaitForSingleObject(handle, 0xFFFFFFFF)
        kernel.CloseHandle(handle)
        if outcome == 0:
            os._exit(5)

    threading.Thread(target=exit_with_parent, daemon=True).start()


def _reader_main(request: Path) -> int:
    """Internal storage helper. Only local Chroma data is opened, never a model."""
    data = json.loads(request.read_text(encoding="utf-8"))
    if data.get("parent_pid"):
        _watch_parent(data["parent_pid"])
    import chromadb
    chroma = Path(data["directory"]) / "chroma_db"
    try:
        for item in data["collections"]:
            with closing(sqlite3.connect((chroma / "chroma.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
                collection_id, dimension = db.execute(
                    "SELECT c.id,c.dimension FROM collections c JOIN databases d ON c.database_id=d.id WHERE c.name=? AND d.name=?",
                    (item["name"], item["database"])).fetchone()
                expected = {row[0] for row in db.execute(
                    "SELECT e.embedding_id FROM embeddings e JOIN segments s ON e.segment_id=s.id WHERE s.collection=?", (collection_id,))}
            client = chromadb.PersistentClient(path=str(chroma), database=item["database"])
            collection = client.get_collection(item["name"], embedding_function=None)
            restore = next((source for source in data.get("restores", [])
                            if source["database"] == item["database"] and source["name"] == item["name"]), None)
            if restore:
                _restore_vectors(collection, restore, len(expected))
            if data.get("expected"):
                _verify_copy(collection, item, Path(data["expected"]), dimension)
                continue
            seen = set()
            for offset in range(0, max(1, len(expected)), 512):
                got = retry_chroma_busy(lambda: collection.get(limit=512, offset=offset, include=["embeddings"]))
                vectors = got.get("embeddings")
                if (vectors is None and got["ids"]) or (vectors is not None and (
                    len(vectors) != len(got["ids"]) or any(len(vector) != dimension for vector in vectors))):
                    raise ValueError("本地索引的向量记录不完整")
                seen.update(got["ids"])
            if seen != expected:
                raise ValueError("本地索引的记录不完整")
        print(json.dumps({"readable": True}))
        return 0
    except Exception as error:
        print(json.dumps({"readable": False, "message": str(error)[:1000]}))
        return 4 if isinstance(error, _ContentMismatch) else 2 if is_hnsw_failure(error) else 3


def _verify_copy(collection, item: dict, expected: Path, dimension: int):
    import numpy as np

    prefix = (item["database"], item["name"])
    with closing(sqlite3.connect(expected.resolve().as_uri()+"?mode=ro", uri=True)) as saved:
        count = saved.execute("SELECT count(*) FROM expected WHERE database_name=? AND collection_name=?", prefix).fetchone()[0]
        if retry_chroma_busy(collection.count) != count:
            raise _ContentMismatch("恢复后的记录数量与原数据不一致")
        seen = set()
        for offset in range(0, max(1, count), 512):
            got = retry_chroma_busy(lambda: collection.get(limit=512, offset=offset, include=["embeddings", "metadatas", "documents"]))
            if got["ids"] and any(got.get(key) is None or len(got[key]) != len(got["ids"]) for key in ("embeddings", "metadatas", "documents")):
                raise _ContentMismatch("恢复后的记录内容不完整")
            for position, object_id in enumerate(got["ids"]):
                row = saved.execute("SELECT vector,metadata,document FROM expected WHERE database_name=? AND collection_name=? AND id=?", (*prefix, object_id)).fetchone()
                if row is None or object_id in seen:
                    raise _ContentMismatch("恢复后的记录标识与原数据不一致")
                seen.add(object_id)
                if (json.dumps(got["metadatas"][position], sort_keys=True) != json.dumps(json.loads(row[1]), sort_keys=True)
                        or got["documents"][position] != row[2]):
                    raise _ContentMismatch("恢复后的记录内容与原数据不一致")
                original = np.frombuffer(row[0], dtype=np.float32)
                actual = np.asarray(got["embeddings"][position], dtype=np.float32)
                if (original.shape != (dimension,) or actual.shape != original.shape
                        or not np.isfinite(actual).all()
                        or not ((actual >= np.nextafter(original, np.float32(-np.inf))) &
                                (actual <= np.nextafter(original, np.float32(np.inf)))).all()):
                    raise _ContentMismatch("恢复后的向量与原数据不一致")
        if len(seen) != count:
            raise _ContentMismatch("恢复后的记录不完整")


def _restore_vectors(collection, source: dict, count: int) -> None:
    """Replay stored vectors through Chroma's API; metadata/documents stay put."""
    threshold = max(2, min(count, 1000))  # Same persistence policy as normal builds.
    retry_chroma_busy(lambda: collection.modify(configuration={"hnsw": {
        "sync_threshold": threshold, "batch_size": max(2, min(count, 100, threshold))}}))
    with closing(sqlite3.connect(Path(source["path"]).as_uri() + "?mode=ro", uri=True)) as db:
        if source["kind"] == "main":
            # Table/field names are fixed by _stored_vectors, never user SQL.
            table, field = source["table"], source["field"]
            cursor = db.execute(f'SELECT object_id,"{field}" FROM "{table}" WHERE "{field}" IS NOT NULL ORDER BY object_id')
            matrix = None
        else:
            import numpy as np
            matrix = np.load(source["vectors"], mmap_mode="r", allow_pickle=False)
            cursor = db.execute("SELECT object_id,vector_row FROM enums ORDER BY vector_row")
        try:
            while rows := cursor.fetchmany(512):
                vectors = [json.loads(row[1]) for row in rows] if matrix is None else matrix[[row[1] for row in rows]].tolist()
                payload = {"ids": [row[0] for row in rows], "embeddings": vectors}
                retry_chroma_busy(lambda: collection.upsert(**payload))
                if count == 1:
                    retry_chroma_busy(lambda: collection.upsert(**payload))  # Chroma's minimum is two WAL operations.
        finally:
            if matrix is not None:
                matrix._mmap.close()


_READER_LAUNCH = ("import sys; from pathlib import Path; from rubik_engine.hb.index_recovery import _reader_main; "
                  "raise SystemExit(_reader_main(Path(sys.argv[1])))")

if __name__ == "__main__":
    raise SystemExit(_reader_main(Path(sys.argv[1])))
