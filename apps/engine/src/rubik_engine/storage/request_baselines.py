"""Indexed request observations, preserving the event-history merge semantics."""
from __future__ import annotations

import json
from datetime import datetime


class _Merge:
    def __init__(self):
        self.record = {}

    def step(self, payload, kind):
        self.record.update(json.loads(payload))
        if kind is not None:
            self.record["kind"] = kind

    def finalize(self):
        return json.dumps(self.record, ensure_ascii=False, separators=(",", ":"))


class _Last(_Merge):
    def step(self, payload, kind):
        self.record = json.loads(payload)


def _epoch(value):
    try:
        return datetime.fromisoformat(value).timestamp()
    except (TypeError, ValueError):
        return None


def _kind(payload):
    item = json.loads(payload)
    return item.get("kind") or item.get("request_kind") or "chat"


def register_baseline_functions(connection):
    # The migration and insert/update/delete triggers use the same shallow
    # merge as dict.update: explicit JSON null must overwrite a prior value.
    connection.create_aggregate("baseline_merge", 2, _Merge)
    connection.create_aggregate("baseline_last", 2, _Last)
    connection.create_function("baseline_epoch", 1, _epoch, deterministic=True)
    connection.create_function("baseline_kind", 1, _kind, deterministic=True)
    connection.create_function("baseline_sources", 1, source_key, deterministic=True)


def source_key(scope):
    """Canonical source set for the indexed answer windows (no content digest)."""
    value = json.loads(scope) if isinstance(scope, str) else scope
    # 先取出列表再排序：Cython 3.3 编译 sorted(a or b) 会崩溃（EarlyReplaceBuiltinCalls）
    source_ids = (value or {}).get("source_ids") or []
    return json.dumps(sorted(source_ids), separators=(",", ":"))


def run_request_history(db, request, before):
    """Original answer-diagnosis window: run observations, including v1 TTFT."""
    return [json.loads(row["payload_json"]) for row in db.query(
        "SELECT payload_json FROM request_baseline_history INDEXED BY request_baseline_run_diagnosis "
        "WHERE sink=0 AND successful=1 AND model IS ? AND endpoint IS ? AND ended_epoch<? "
        "ORDER BY ended_epoch DESC,request_id DESC,owner ASC LIMIT 30",
        (request.get("model"), request.get("endpoint"), before))]


def request_history(db, request, kind, before, *, decode=None):
    """Return at most 30 matching, distinct observations using indexed SQL.

    A caller may supply its own decoder for read-only, call-local reuse. The
    default creates independent records with json.loads, as before.
    """
    fields = ["model", "endpoint", "timing_version"]
    if kind == "embedding":
        fields += ["batch_size", "expected_dimension", "actual_dimension", "wire"]
    matches = " AND ".join(f"{{alias}}.{field} IS :{field}" for field in fields)
    predicate = "{alias}.successful=1 AND {alias}.kind=:kind AND {alias}.ended_epoch < :before AND " + matches
    current = predicate.format(alias="h")
    duplicate = predicate.format(alias="d")
    # Legacy precedence is runs, jobs, then administrator tests. Within each
    # sink it follows owner iteration order; duplicate copies count only once.
    sql = f"""SELECT h.payload_json FROM request_baseline_history h
        WHERE {current} AND NOT EXISTS (
            SELECT 1 FROM request_baseline_history d INDEXED BY request_baseline_duplicates
            WHERE d.request_id=h.request_id AND {duplicate}
              AND (d.sink,d.owner_order,d.position) > (h.sink,h.owner_order,h.position))
        ORDER BY h.ended_epoch DESC,h.request_id DESC LIMIT 30"""
    # SQLite's json_extract returns structured values as compact JSON text.
    # Embedding wire is a dict, while scalar selectors keep their native types.
    params = {field: json.dumps(value, ensure_ascii=False, separators=(",", ":"))
              if isinstance(value := request.get(field), (dict, list)) else value for field in fields}
    params.update(kind=kind, before=before)
    decoder = json.loads if decode is None else decode
    return [decoder(row["payload_json"]) for row in db.query(sql, params)]
