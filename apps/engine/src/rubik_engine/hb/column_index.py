"""列向量常驻索引：把一个知识库版本的全部列向量读进内存（float32 矩阵），search_columns 用 numpy 做穷举余弦排名。

HB 自带的精确检索每次调用都从 Chroma 按 256 条一页把全部列向量读出来再打分，本机实测每一万列 2.4 秒，
调用几次付几次；它的候选缓存要调用方给版本号，而且按 Python 对象大小计费，几千列就超出 64 MB 的预算。
版本目录发布之后列向量不再变化，所以引擎自己保存一份矩阵：每列 4 字节 × 维度（1024 维时 4 KB），
五万列约 200 MB，一次检索约 10 毫秒。索引在引擎启动预热、发布新版本时预先建好；没预热到的在第一次检索时建。
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
from rubiksql_hb.embedding import embed
from rubiksql_hb.schema import ColumnEntity

log = logging.getLogger(__name__)

PAGE = 8192
MAX_TOP_K = 1000  # 与 HB 的 heavenbase.query.near.max_top_k 默认值一致
#: 与 main 的 fuzzy_enum(include_profile=True) 返回的字段完全相同、顺序相同
COLUMN_FIELDS = ("object_id", "table_name", "name", "datatype_orig", "datatype_anno", "desc", "profile_desc")


class ColumnIndex:
    """某个工作区全部列的 object_id、db_id、table_name 与按行归一化的向量矩阵。零向量保持为零：余弦得分 0，与 HB 一致。"""

    def __init__(self, object_ids: list[str], db_ids: list[str], tables: list[str], matrix: np.ndarray) -> None:
        self.object_ids = object_ids
        self.db_ids = np.asarray(db_ids, dtype=str)
        self.matrix = matrix
        # 每张表的行号，按表过滤时直接置位；对三万列的字符串数组做 isin 要 0.1 秒，这样只要几毫秒
        names, inverse = np.unique(np.asarray(tables, dtype=str), return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        splits = np.split(order, np.cumsum(np.bincount(inverse, minlength=len(names)))[:-1]) if len(names) else []
        self.rows_by_table: dict[str, np.ndarray] = dict(zip(names.tolist(), splits, strict=True))

    def _rows_in(self, tables: set[str]) -> np.ndarray:
        mask = np.zeros(self.size, dtype=bool)
        for table in tables:
            rows = self.rows_by_table.get(table)
            if rows is not None:
                mask[rows] = True
        return mask

    @property
    def size(self) -> int:
        return len(self.object_ids)

    @property
    def nbytes(self) -> int:
        return int(self.matrix.nbytes)

    @classmethod
    def load(cls, vec_backend: Any, entity_id: str, dimension: int) -> ColumnIndex:
        """从 Chroma 分页读出该实体的全部向量与内联字段。

        HB 的 Chroma 后端只有 scan()：整表一次读出并把每个向量转成 Python 列表，五万列要 1 GB 以上临时内存，
        所以这里直接用它的 collection 分页读，向量一直保持 numpy 数组。
        """
        collection = vec_backend._collection(entity_id)
        object_ids: list[str] = []
        db_ids: list[str] = []
        tables: list[str] = []
        chunks: list[np.ndarray] = []
        offset = 0
        while True:
            got = collection.get(limit=PAGE, offset=offset, include=["metadatas", "embeddings"])
            page_ids = list(got.get("ids") or [])
            if not page_ids:
                break
            metadatas = list(got.get("metadatas") or [])
            metadatas += [{}] * (len(page_ids) - len(metadatas))
            object_ids.extend(str(object_id) for object_id in page_ids)
            db_ids.extend(str((meta or {}).get("db_id") or "") for meta in metadatas)
            tables.extend(str((meta or {}).get("table_name") or "") for meta in metadatas)
            chunks.append(np.asarray(got["embeddings"], dtype=np.float32).reshape(len(page_ids), -1))
            offset += len(page_ids)
            if len(page_ids) < PAGE:
                break
        matrix = np.concatenate(chunks) if chunks else np.zeros((0, dimension), dtype=np.float32)
        if matrix.shape[1] != dimension:
            raise ValueError(f"列向量是 {matrix.shape[1]} 维，与知识库的 {dimension} 维不一致")
        norms = np.linalg.norm(matrix, axis=1)
        nonzero = norms > 0
        matrix[nonzero] /= norms[nonzero, None]
        return cls(object_ids, db_ids, tables, matrix)

    def search(self, vector: list[float], top_k: int, *, db_id: str, tables: set[str] | None = None, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        """穷举余弦排名，返回 (object_id, score) 按得分降序；``allowed`` 是权限范围，``tables`` 是调用方要求的表。"""
        top_k = min(int(top_k), MAX_TOP_K, self.size)
        if top_k <= 0:
            return []
        mask = self.db_ids == db_id
        if allowed is not None:
            mask &= self._rows_in(allowed)
        if tables is not None:
            mask &= self._rows_in(tables)
        candidates = int(mask.sum())
        if candidates == 0:
            return []
        query = np.asarray(vector, dtype=np.float32)
        if query.shape != (self.matrix.shape[1],):
            raise ValueError(f"查询向量是 {query.shape} 维，与索引的 {self.matrix.shape[1]} 维不一致")
        norm = float(np.linalg.norm(query))
        scores = self.matrix @ (query / norm) if norm > 0 else np.zeros(self.size, dtype=np.float32)
        scores = np.where(mask, scores, -np.inf)
        top_k = min(top_k, candidates)
        chosen = np.argpartition(-scores, top_k - 1)[:top_k]
        chosen = chosen[np.argsort(-scores[chosen], kind="stable")]
        return [(self.object_ids[i], float(scores[i])) for i in chosen]


def search_columns_exact(main_ws: Any, db_id: str, keyword: str, *, table_names: list[str] | None, top_k: int) -> list[dict[str, Any]]:
    """与 main 的 fuzzy_enum(include_profile=True) 相同的输入输出，排名改用常驻索引；分段耗时写日志。

    ``main_ws`` 是带权限范围的 MainWorkspace：排名前先按它的 allowed 表集合过滤，取回字段时再走它的
    query，所以表权限与被隐藏的说明字段和原路径一样生效。
    """
    started = time.perf_counter()
    vector = embed(keyword)
    embedded = time.perf_counter()
    index = main_ws.workspace.column_index()
    hits = index.search(vector, top_k, db_id=db_id, tables=set(table_names) if table_names else None, allowed=main_ws.allowed)
    ranked = time.perf_counter()
    rows: list[dict[str, Any]] = []
    if hits:
        ids = [object_id for object_id, _ in hits]
        found = {row["object_id"]: row for row in main_ws.query(ColumnEntity).where({"object_id": {"$in": ids}}).select(*COLUMN_FIELDS).execute().rows()}
        rows = [{field: found[object_id].get(field) for field in COLUMN_FIELDS} for object_id in ids if object_id in found]
    fetched = time.perf_counter()
    log.info(
        "search_columns：%s 向量化 %d 毫秒，索引 %d 列排名 %d 毫秒，取回 %d 条 %d 毫秒",
        db_id, (embedded - started) * 1000, index.size, (ranked - embedded) * 1000, len(rows), (fetched - ranked) * 1000,
    )
    return rows
