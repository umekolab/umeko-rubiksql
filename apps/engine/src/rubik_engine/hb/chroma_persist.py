"""Chroma 小集合落盘，以及构建完成后重置 chromadb 的进程内连接缓存。

Chroma 默认 sync_threshold=1000：集合行数小于它时，首次回读可能只有 HNSW 文件而没有完整 index_metadata.pickle。
列与枚举集合在首次写入前按实际批次行数设置阈值，使正常 verify 的首次 WAL 回放生成完整索引元数据；
已有的构建末尾持久化仍保留，用于其他集合和发布后的再次打开。
Chroma 1.5.9 的当前 writer 仍可能沿用旧阈值；构建释放并重置该目录 System 后，
下次打开的 WAL 回放使用新阈值，才会生成完整 index_metadata.pickle。
只通过 HB vec 后端公开暴露的 `client`（原生 chromadb client）操作。
验证方法：重新打开工作区后做一次 near，耗时应 < 50 ms。

已知问题（chromadb 1.5.9 实测）：``collection.modify(configuration={"hnsw": ...})`` 之后，同一进程里再读该集合
（get/query）会间歇报 "Error creating hnsw segment reader: Nothing found on disk"——16 个集合里通常坏 2–4 个，
自然落盘或只回放 upsert 都不会触发；而对同一目录新建一个 chromadb System 之后读一切正常。
所以：①落盘只在构建的最后一步做一次，之后构建不再读向量；②用 :func:`reset_chroma_system`
把该目录的 System 从 chromadb 的进程缓存里摘掉。产品构建保留独占的 HB 工作区，重新连接其 Chroma 后端，
再交给问答缓存；其他调用仍释放工作区后重新打开。两条路径都必须使用新的 System。
HeavenBase 释放工作区时不调用 ``client.close()``，不摘的话旧 System 会一直被复用。
"""

from __future__ import annotations

import logging
from contextlib import closing, suppress
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

from rubiksql_hb.chroma_batch import BoundedCollection, _combine
from .chroma_retry import is_chroma_busy, retry_chroma_busy

log = logging.getLogger(__name__)

#: chromadb 在这种状态下抛出的 InternalError 文案；只按它识别，其他错误照常抛出
_READER_MISSING = "Nothing found on disk"

# Sleep(0) leaves the publishing thread runnable on Windows. A positive
# wait also leaves the runtime's thread-switch interval available
# to HTTP's event loop and synchronous dependency workers between native
# calls. This is scheduling cooperation, not a limit on concurrent requests.
_PERSISTENCE_YIELD_S = max(0.001, sys.getswitchinterval())

# Transport replay is independent of Chroma's HNSW batch_size. Keeping native
# calls smaller does not change when the HNSW writer batches or persists rows.
_PERSISTENCE_REPLAY_ROWS = 8


def prepare_first_rule_write(workspace: Any, entity: type, row_count: int, collection: Any) -> bool:
    """An empty collection may still own a writer after all rules were deleted."""
    directory = workspace.directory / "chroma_db"
    with closing(sqlite3.connect((directory / "chroma.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        segment = db.execute("SELECT id FROM segments WHERE collection=? AND scope='VECTOR'",
                             (str(collection.id),)).fetchone()
    if segment is None or _has_persisted_hnsw_index(workspace, workspace.vec_backend().client, collection):
        return False
    return prepare_collection_for_write(workspace, entity, row_count)


def prepare_collection_for_write(workspace: Any, entity: type, row_count: int) -> bool:
    """Set the existing small-batch persistence thresholds before its first write.

    A newly created writer captures sync_threshold. Changing it at publish is
    too late for pre-publish verification of fewer than 1000 vectors: a cache
    miss can find HNSW files without index_metadata.pickle. No vectors are read,
    retried or reopened here; configuration errors propagate unchanged. Return
    True for one prepared record: replay it once to reach the official minimum
    sync_threshold=2 without adding a logical record or generating an embedding.
    """
    if row_count <= 0:
        return False
    backend = workspace.vec_backend()
    if getattr(backend, "identifier", "") != "chroma":
        return False
    # Reuse HB's physical naming and metric configuration, as ColumnIndex does.
    # Obtaining the collection does not create an HNSW writer or backfill WAL.
    collection = backend._collection(entity.schema().entity_id)
    sync_threshold = max(2, min(row_count, 1000))
    collection.modify(configuration={"hnsw": {
        "sync_threshold": sync_threshold,
        "batch_size": max(2, min(row_count, 100, sync_threshold)),
    }})
    return row_count == 1


def _has_persisted_hnsw_index(workspace: Any, client: Any, collection: Any) -> bool:
    """Return True only when the vector segment's required index files are nonempty."""
    base = getattr(workspace, "directory", None)
    chroma_dir = (Path(base) / "chroma_db") if base is not None else None
    if chroma_dir is None:
        raw_dir = getattr(getattr(getattr(client, "_system", None), "settings", None), "persist_directory", None)
        if raw_dir:
            chroma_dir = Path(raw_dir)
    if chroma_dir is None or not (chroma_dir / "chroma.sqlite3").is_file():
        return False
    try:
        with closing(sqlite3.connect((chroma_dir / "chroma.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute(
                "SELECT id FROM segments WHERE collection=? AND scope='VECTOR'",
                (str(collection.id),),
            ).fetchone()
    except Exception:  # noqa: BLE001
        return False
    if row is None:
        return False
    seg_dir = chroma_dir / str(row[0])
    try:
        return all(
            path.is_file() and path.stat().st_size > 0
            for path in (seg_dir / name for name in (
                "header.bin", "index_metadata.pickle", "data_level0.bin", "length.bin", "link_lists.bin",
            ))
        )
    except OSError:
        return False


def persist_small_collections(workspace: Any) -> int:
    backend = workspace.vec_backend()
    if getattr(backend, "identifier", "") != "chroma":
        return 0
    client = getattr(backend, "client", None)
    if client is None:
        return 0
    touched = 0
    for info in client.list_collections():
        name = info.name if hasattr(info, "name") else str(info)
        collection = BoundedCollection(client.get_collection(name), lambda: client)
        if getattr(workspace, "directory", None) is not None:
            from .index_recovery import _GuardedCollection

            collection = _GuardedCollection(collection, workspace.directory, client.database)
        total = retry_chroma_busy(collection.count)
        if total <= 0:
            continue
        # Collections with >= 1000 vectors already cross Chroma's default sync_threshold=1000
        # during write. When all required nonempty index files are already on disk,
        # replaying thousands of rows 8 at a time only forces repeated multi-second HNSW
        # syncs that hold the GIL and stall concurrent HTTP reads.
        if total >= 1000 and _has_persisted_hnsw_index(workspace, client, collection):
            touched += 1
            continue
        sync_threshold = max(2, min(total, 1000))
        size = max(2, min(total, 100, sync_threshold))
        try:
            # BoundedCollection's SQL-variable limit can still admit thousands
            # of vectors per native read. Reuse the existing HNSW batch size
            # for smaller offset pages without truncating/reordering records.
            pages = []
            offset = 0
            while True:
                page = retry_chroma_busy(lambda: collection.get(
                    limit=size, offset=offset, include=["embeddings", "metadatas", "documents"]))
                pages.append(page)
                count = len(page.get("ids") or [])
                time.sleep(_PERSISTENCE_YIELD_S)
                if count < size:
                    break
                offset += count
            got = _combine(pages)
        except Exception as exc:  # noqa: BLE001
            if _READER_MISSING not in str(exc) and _READER_MISSING not in str(exc.__cause__):
                raise
            # 集合已经处在上面说的状态：这一次不再落盘，下次打开从 WAL 重建即可，不能让构建因此失败
            log.warning("集合 %s 读不到 HNSW 索引，跳过落盘（下次打开时从 WAL 重建）：%s", name, exc)
            continue
        try:
            # Chroma's update API rejects creation-only fields such as space
            # and ef_construction from configuration_json. Pass only the two
            # mutable settings needed to persist this small collection.
            hnsw = {
                "sync_threshold": sync_threshold,
                "batch_size": size,
            }
            retry_chroma_busy(lambda: collection.modify(configuration={"hnsw": hnsw}))
        except Exception as error:
            if is_chroma_busy(error):
                raise
            # 旧版 chromadb 不支持 modify(configuration=)；退回到回放 upsert
            pass
        ids = got.get("ids") or []
        if not ids:
            continue
        # The provider's SQL-variable cap is not a responsiveness bound:
        # replaying thousands of vectors in one native call can retain the GIL
        # for over a second, even on a build worker. Use a smaller transport
        # batch for replay; retain every record and its order.
        # Keep the complete read before modify, since this Chroma version may
        # not read through the writer after changing its persistence settings.
        replay_size = min(size, _PERSISTENCE_REPLAY_ROWS)
        for start in range(0, len(ids), replay_size):
            stop = start + replay_size
            embeddings = got.get("embeddings")
            kwargs: dict[str, Any] = {"ids": ids[start:stop],
                "embeddings": embeddings[start:stop] if embeddings is not None else None}
            if got.get("metadatas") is not None:
                kwargs["metadatas"] = got["metadatas"][start:stop]
            if got.get("documents") is not None:
                kwargs["documents"] = got["documents"][start:stop]
            retry_chroma_busy(lambda: collection.upsert(**kwargs))
            time.sleep(_PERSISTENCE_YIELD_S)
        touched += 1
    return touched


def reset_chroma_system(chroma_dir: Path) -> bool:
    """把 chromadb 为 ``chroma_dir`` 缓存的 System 摘掉并停止；返回是否真的摘掉了一个。

    只能在该目录没有任何在用的工作区时调用（构建器释放自己的工作区之后）：
    还拿着旧 System 的 client 之后再用会直接 KeyError。
    """
    try:
        from chromadb.api.shared_system_client import SharedSystemClient
    except Exception:  # noqa: BLE001 —— chromadb 不在或版本结构不同，就不做这件事
        return False
    target = Path(chroma_dir).resolve()
    removed = False
    for identifier, system in list(SharedSystemClient._identifier_to_system.items()):
        directory = getattr(getattr(system, "settings", None), "persist_directory", None)
        if not directory:
            continue
        with suppress(OSError, RuntimeError):
            if Path(directory).resolve() != target:
                continue
            SharedSystemClient._identifier_to_system.pop(identifier, None)
            SharedSystemClient._identifier_to_refcount.pop(identifier, None)
            with suppress(Exception):
                system.stop()
            removed = True
    return removed
