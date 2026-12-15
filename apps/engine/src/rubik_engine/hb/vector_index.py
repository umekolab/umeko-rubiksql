"""Immutable exact cosine index over a raw float32 array or read-only .npy mmap.

Metadata and matrix rows have identical order. Searches own their small working
buffers and need no workspace lock. The version cache owns retention; this index
does not copy, normalize, close, or evict its backing matrix.
"""

from __future__ import annotations

import ctypes
import heapq
import os
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

MEMORY_ENV = "RUBIKSQL_VALUE_INDEX_MEMORY_BYTES"
MAX_TOP_K = 1000  # HB's default heavenbase.query.near.max_top_k.
SCORE_ROWS = 8192  # Reuse the product ColumnIndex's bounded page granularity.


def available_memory_bytes() -> int:
    """Return currently available physical memory, also bounded by Windows commit."""
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in (
                    "total_phys", "avail_phys", "total_page", "avail_page",
                    "total_virtual", "avail_virtual", "avail_extended",
                )
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed")
        return min(int(status.avail_phys), int(status.avail_page))
    # Linux exposes reclaimable memory explicitly; available pages are the
    # portable fallback for platforms without /proc.
    try:
        with open("/proc/meminfo", encoding="ascii") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except FileNotFoundError:
        pass
    return int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))


def index_memory_budget_bytes() -> int:
    """Machine-derived cache/work-buffer budget, or the explicit deployment override.

The version cache may use this same value to bound retained matrix bytes.
Searches use it to bound transient scoring buffers; mmap residency remains under
the operating system's page cache rather than an eager float64 materialization.
"""
    configured = os.environ.get(MEMORY_ENV)
    budget = int(configured) if configured is not None else available_memory_bytes()
    if budget <= 0:
        raise ValueError(f"{MEMORY_ENV} must be positive")
    return budget


def _groups(values: Sequence[str]) -> dict[str, np.ndarray]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for position, value in enumerate(values):
        grouped[str(value)].append(position)
    return {name: np.asarray(rows, dtype=np.intp) for name, rows in grouped.items()}


class ExactVectorIndex:
    """Exact cosine scores and HB's descending-score/lexical-object-id ordering."""

    def __init__(self, object_ids: Sequence[str], db_ids: Sequence[str], tables: Sequence[str],
                 matrix: np.ndarray, columns: Sequence[str] | None = None) -> None:
        if not isinstance(matrix, np.ndarray) or matrix.ndim != 2 or matrix.dtype != np.float32:
            raise ValueError("ExactVectorIndex requires a two-dimensional raw float32 matrix")
        size = matrix.shape[0]
        if len(object_ids) != size or len(db_ids) != size or len(tables) != size or (
            columns is not None and len(columns) != size
        ):
            raise ValueError("Vector metadata and matrix row counts differ")
        self.object_ids = tuple(str(value) for value in object_ids)
        if len(set(self.object_ids)) != size:
            raise ValueError("Vector object_ids must be unique")
        # A view makes this handle read-only without mutating the caller's flags.
        self.matrix = matrix.view()
        self.matrix.flags.writeable = False
        self.rows_by_db = _groups(db_ids)
        self.rows_by_table = _groups(tables)
        self.rows_by_column = _groups(columns) if columns is not None else None
        self._lexical_rank = np.empty(size, dtype=np.intp)
        self._lexical_rank[sorted(range(size), key=self.object_ids.__getitem__)] = np.arange(size)

    @property
    def size(self) -> int:
        return len(self.object_ids)

    @property
    def nbytes(self) -> int:
        return int(self.matrix.nbytes)

    def _mask(self, groups: dict[str, np.ndarray], names: set[str]) -> np.ndarray:
        mask = np.zeros(self.size, dtype=bool)
        for name in names:
            rows = groups.get(name)
            if rows is not None:
                mask[rows] = True
        return mask

    def search(self, vector: Sequence[float], top_k: int, *, db_id: str,
               tables: set[str] | None = None, columns: set[str] | None = None,
               allowed: set[str] | None = None) -> list[tuple[str, float]]:
        """Filter database/table/column/permissions before exhaustive cosine Top-K.

The binary64 sum/magnitude formula follows vendored HB 0.1.2.3's
``execution.handlers.near._batch_scores``. Coordinates remain raw float32
between searches; only bounded selected chunks are promoted to binary64.
"""
        top_k = min(int(top_k), MAX_TOP_K, self.size)
        if top_k <= 0:
            return []
        query = np.asarray(vector, dtype=np.float64)
        if query.shape != (self.matrix.shape[1],) or not np.isfinite(query).all():
            raise ValueError("Exact near requires finite, matching query coordinates")
        budget = index_memory_budget_bytes()
        # Full-size boolean filters plus the query are the fixed per-call arrays.
        fixed_bytes = 3 * self.size + 2 * query.nbytes
        # Selected float32 gather + binary64 values/product + finite mask and
        # per-row score/norm/order buffers. No full float64 matrix is retained.
        bytes_per_row = self.matrix.shape[1] * 21 + 64
        chunk_rows = min(SCORE_ROWS, (budget - fixed_bytes) // bytes_per_row)
        if chunk_rows < 1:
            raise MemoryError("Value-index memory budget cannot fit one scoring row")
        mask = self._mask(self.rows_by_db, {db_id})
        for names in (tables, allowed):
            if names is not None:
                mask &= self._mask(self.rows_by_table, names)
        if columns is not None:
            if self.rows_by_column is None:
                raise ValueError("Column filtering requires column metadata")
            mask &= self._mask(self.rows_by_column, columns)
        if not mask.any():
            return []
        with np.errstate(over="ignore", invalid="ignore"):
            query_norm = np.sqrt(np.sum(query * query))
        if not np.isfinite(query_norm):
            raise ValueError("Exact near produced a non-finite magnitude")

        def candidates():
            for start in range(0, self.size, chunk_rows):
                positions = np.flatnonzero(mask[start:start + chunk_rows]) + start
                if not len(positions):
                    continue
                values = np.asarray(self.matrix[positions], dtype=np.float64)
                if not np.isfinite(values).all():
                    raise ValueError("Exact near requires finite stored coordinates")
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    dot = np.sum(values * query, axis=1)
                    norms = np.sqrt(np.sum(values * values, axis=1)) * query_norm
                    scores = np.divide(dot, norms, out=np.zeros(len(positions)), where=norms != 0)
                if not np.isfinite(norms).all() or not np.isfinite(scores).all():
                    raise ValueError("Exact near produced a non-finite score or magnitude")
                order = np.lexsort((self._lexical_rank[positions], -scores))[:top_k]
                for local in order:
                    yield self.object_ids[positions[local]], float(scores[local])

        return heapq.nsmallest(top_k, candidates(), key=lambda hit: (-hit[1], hit[0]))
