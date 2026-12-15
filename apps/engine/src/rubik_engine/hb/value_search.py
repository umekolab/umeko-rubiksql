"""Request-scoped value retrieval over an immutable engine sidecar.

Only search_values uses this adapter. Other knowledge tools retain their HB
queries and search_columns retains its existing matrix/ranking implementation.
"""
from __future__ import annotations

import numpy as np


class IndexedValues:
    def __init__(self, sidecar, main_workspace):
        self.sidecar = sidecar
        self.workspace = main_workspace
        self.allowed = main_workspace.allowed

    def search(self, db_id, vector, top_k, tables, cols):
        index = self.sidecar.enum_index()
        hits = index.search(vector, top_k, db_id=db_id, tables=tables or None,
                            columns=cols or None, allowed=self.allowed)
        rows = self.sidecar.enum_rows((object_id for object_id, _ in hits))
        return [{**row, "score": score} for row, (_, score) in zip(rows, hits, strict=True)]

    def _metadata(self):
        # This lock belongs to the immutable sidecar, never the HB context. The
        # scalar column/enum records are decoded once per sidecar generation.
        with self.sidecar._lock:
            cached = getattr(self.sidecar, "_search_metadata", None)
            if cached is None:
                columns = self.sidecar.columns()
                enums = self.sidecar.enum_metadata()
                identities = {}
                for row in enums:
                    identities.setdefault(row["db_id"], set()).add((row["table_name"], row["col_name"]))
                cached = (columns, identities)
                self.sidecar._search_metadata = cached
            return cached

    def columns(self, db_id):
        rows, _ = self._metadata()
        allowed = self.allowed
        return [row for row in rows if row["db_id"] == db_id
                and (allowed is None or row["table_name"] in allowed)]

    def identities(self, db_id):
        _, identities = self._metadata()
        allowed = self.allowed
        return [{"table_name": table, "col_name": column} for table, column in identities.get(db_id, ())
                if allowed is None or table in allowed]

    def literal(self, db_id, keyword, tables, cols, top_k):
        return self.sidecar.literal(keyword, db_id, tables=tables or None, cols=cols or None,
                                    allowed=self.allowed, limit=top_k * 10)


def rank_probe_columns(main_workspace, rows, vector, table_names=None, col_names=None):
    """Named scope first, otherwise exact relevance from the existing column matrix."""
    if len(rows) < 2:
        return rows
    named_tables = {name: position for position, name in enumerate(table_names or ())}
    named_columns = {name: position for position, name in enumerate(col_names or ())}
    if named_tables or named_columns:
        return sorted(rows, key=lambda row: (named_tables.get(row["table_name"], len(named_tables)),
                                             named_columns.get(row["name"], len(named_columns)),
                                             row["table_name"], row["name"]))
    index = main_workspace.workspace.column_index()
    wanted = {str(row["object_id"]): row for row in rows if row.get("object_id") is not None}
    positions = [position for position, object_id in enumerate(index.object_ids) if object_id in wanted]
    query = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(query))
    scores = index.matrix[positions] @ (query / norm) if norm > 0 else np.zeros(len(positions))
    ranked = [(float(score), wanted[index.object_ids[position]]) for position, score in zip(positions, scores, strict=True)]
    found = {str(row["object_id"]) for _, row in ranked}
    ranked.sort(key=lambda hit: (-hit[0], hit[1]["table_name"], hit[1]["name"]))
    return [row for _, row in ranked] + [row for row in rows if str(row.get("object_id")) not in found]
