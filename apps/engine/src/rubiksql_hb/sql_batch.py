"""Bound HB SQLite mutation batches inside the backend's original transaction."""

from __future__ import annotations

import sqlite3
from typing import Any


def batch_sql_backend(backend: Any) -> None:
    """Adapt this workspace's SQLite batching without changing installed HB.

    HB calls the ordered-batch iterator after entering its single write
    transaction. Each delete has one bound parameter per object; inserts use
    executemany. Read the active connection's runtime limit, rather than a
    compile-time default or another pooled connection's limit. Keeping HB's
    upsert method intact also keeps later side-table/strategy failures inside
    the same transaction and retains duplicate-key operation order.
    """
    if getattr(backend, "identifier", None) != "sqlite" or getattr(backend, "_rubik_sql_batched", False):
        return
    original = backend.ordered_row_op_batches

    def bounded_batches(rows: Any):
        connection = backend.db._conn
        if connection is None:
            raise RuntimeError("SQLite mutation batching requires the active HB transaction")
        driver = connection.connection.driver_connection
        budget = driver.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER)
        if budget <= 0:
            raise RuntimeError("SQLite connection has no SQL variable budget")
        for entity_id, is_delete, batch in original(rows):
            for start in range(0, len(batch), budget):
                yield entity_id, is_delete, batch[start:start + budget]

    backend.ordered_row_op_batches = bounded_batches
    backend._rubik_sql_batched = True
