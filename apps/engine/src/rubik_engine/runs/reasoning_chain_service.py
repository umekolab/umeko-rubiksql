"""Persist the first recorded-fact chain independently of seven-day run detail.

Snapshot building and SQLite reads use a pool separate from knowledge rebuilds. Concurrent requests
share one task; canceling one HTTP request does not cancel its snapshot. B keeps
business prose separate from technical evidence and performs bounded on-demand
alternative measurements through the normal permission-checked SQL callback.
Those measurements describe data read now and never replace the original run.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from ..concurrency.pools import run_in_pool
from ..errors import Conflict, NotFound
from ..storage.db import dumps, loads, now_iso


SAMPLE_ROWS = 5


def _retained_cursor_page(data_dir, native, namespace, result_id, offset, limit):
    """Read a recorded frame's saved cursor, using the existing snapshot format."""
    import re
    import sqlite3
    from .number_provenance import _safe_snapshot
    directory = Path(data_dir) / "tool-results"
    snapshot = _safe_snapshot(directory, result_id)
    allowed_namespaces = {native} | ({namespace} if namespace else set())
    if not snapshot or snapshot.get("scope", {}).get("run_id") not in allowed_namespaces:
        return None
    store = snapshot.get("row_store") or {}
    filename = store.get("file", "")
    if not re.fullmatch(r"[0-9a-f]{32}\.rows\.sqlite", filename):
        return None
    path = directory / filename
    if not path.is_file():
        return {"ok": False, "error": "retained_cursor_unavailable"}
    try:
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
            records = connection.execute("SELECT id,body FROM result_rows WHERE id>=? ORDER BY id LIMIT ?", (offset, limit)).fetchall()
        rows = [loads(record[1]) for record in records]
        return {"ok": True, "rows": rows}
    except (sqlite3.Error, ValueError, OSError):
        return {"ok": False, "error": "retained_cursor_temporarily_unavailable"}


def retained_result_context(db, chain: dict, model_rows: int) -> dict:
    """Read saved small frames, never execute a query against the data source.

    The ordinary snapshot keeps five sample rows. B may inspect a complete
    small result while it still exists under run retention; larger or expired
    results remain explicitly bounded. These extra records are compacted by B
    before caching, with matched numeric receipts retained separately.
    """
    from copy import deepcopy

    records = []
    for node in chain.get("nodes", []):
        if node.get("kind") != "result":
            continue
        data = node.get("data", {})
        if not data.get("preview_only"):
            continue
        native, frame_id = data.get("run_id") or chain.get("run_id"), data.get("frame_id")
        if not native or not frame_id:
            continue
        frame = db.one("SELECT columns_json,row_count,truncated,CASE WHEN row_count<=? THEN rows_json END AS rows_json "
                       "FROM frames WHERE run_id=? AND frame_id=?", (max(0, int(model_rows)), native, frame_id))
        if frame is None or frame["rows_json"] is None:
            continue
        rows = loads(frame["rows_json"])
        if not isinstance(rows, list):
            continue
        complete = not frame["truncated"] and frame["row_count"] == len(rows)
        records.append({"id": node["id"] + ":retained-frame", "kind": "result", "seq": node.get("seq"),
                        "data": {"run_id": native, "frame_id": frame_id, "source_node_id": node["id"],
                                 "columns": loads(frame["columns_json"]), "rows": rows,
                                 "row_count": frame["row_count"], "preview_row_count": len(rows),
                                 "preview_only": not complete, "truncated": bool(frame["truncated"]),
                                 "scope": "retained_full_small_frame" if complete else "retained_bounded_frame"}})
    if not records:
        return chain
    result = deepcopy(chain)
    previous = result.get("model_led_context", [])
    if isinstance(previous, dict):
        previous = [record for group in previous.values() if isinstance(group, list) for record in group]
    by_id = {record["id"]: record for record in previous if isinstance(record, dict) and isinstance(record.get("id"), str)}
    by_id.update({record["id"]: record for record in records})
    result["model_led_context"] = list(by_id.values())
    return result


def _compact(value):
    """Keep definitions and referenced cells, never duplicate complete rows.

    Numeric provenance may carry full row_values/row_context from its matcher.
    Its cell_value, column, row_index and result identity remain sufficient to
    locate a reference; only the builder's bounded SQL sample rows are retained.
    """
    if isinstance(value, dict):
        return {key: _compact(item[:SAMPLE_ROWS] if key in {"rows", "sample_rows", "row_samples"}
                              and isinstance(item, list) else item)
                for key, item in value.items() if key not in {"row_values", "row_context"}
                and not (key == "rendered_text" and value.get("content"))}
    if isinstance(value, list):
        return [_compact(item) for item in value]
    return value


# Program-composed presentation saved by older versions. The recorded facts
# (nodes' data, edges, provenance) stay; only sentences and orderings the
# program wrote are dropped before the model writes the explanation again.
_COMPOSED_KEYS = ("assumption_presentation", "assumption_candidates", "summary_options", "first_layer_order",
                  "readability_version", "number_label_receipts", "explanation", "wording_attempts",
                  "conflict_presentation", "business_explanation", "technical_details", "query_labels")
_COMPOSED_NODE_KEYS = ("facts", "template", "text")


def without_composed_text(chain: dict) -> dict:
    for key in _COMPOSED_KEYS:
        chain.pop(key, None)
    chain["assumptions"] = [item for item in chain.get("assumptions", []) if item.get("kind") == "model_led"]
    for node in chain.get("nodes", []):
        for key in _COMPOSED_NODE_KEYS:
            node.pop(key, None)
    return chain


class ReasoningChainService:
    def __init__(self, db, data_dir: Path, models, provenance, *, variant: str | None = None,
                 impact_executor=None, permission_scope_resolver=None) -> None:
        self.db, self.data_dir, self.models, self.provenance = db, Path(data_dir), models, provenance
        self.documents_enabled = getattr(getattr(models, "settings", None), "feature_documents", True)
        self.variant = variant if variant is not None else getattr(
            getattr(models, "settings", None), "reasoning_chain_variant", "model_led")
        if self.variant != "model_led":
            raise ValueError("unknown reasoning chain variant")
        self._tasks: dict[str, asyncio.Task] = {}
        self._pool_tasks: set[asyncio.Task] = set()
        self._closing = False
        self.impact_executor = impact_executor
        self.permission_scope_resolver = permission_scope_resolver

    def _permission_scope(self, run_id: str, table_policy) -> tuple[str, dict | None]:
        """Bind B's bounded cache slot to this request's effective table grant.

        Production supplies RunService's metadata-based intersection resolver.
        Standalone callers without one retain the exact original/current policy
        intersection as their identity; an unscoped legacy B is never trusted.
        No viewer identity or unbounded per-viewer cache is persisted.
        """
        import hashlib
        import json
        from copy import deepcopy

        policy = deepcopy(table_policy)
        if self.permission_scope_resolver is not None:
            policy = self.permission_scope_resolver(run_id, policy)
            scope = {"version": 1, "effective_table_policy": policy}
        else:
            row = self.db.one("SELECT scope_json FROM runs WHERE id=?", (run_id,))
            original = loads(row["scope_json"], {}) if row else {}
            scope = {"version": 1, "original_source_ids": sorted(original.get("source_ids", [])),
                     "original_table_policy": original.get("table_policy"), "viewer_table_policy": policy}

        def canonical(value):
            if isinstance(value, dict):
                return {key: canonical(value[key]) for key in sorted(value)}
            if isinstance(value, list):
                return sorted((canonical(item) for item in value), key=lambda item: json.dumps(item, sort_keys=True))
            return value
        # This is a product cache identity, not a verification check. Keep the
        # stored/returned marker bounded and do not expose denied relation names.
        encoded = json.dumps(canonical(scope), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest(), policy

    def _scoped_cached(self, run_id: str, permission_scope) -> dict | None:
        cached = self._cached(run_id)
        if cached is None or cached.get("permission_scope") == permission_scope:
            return cached
        # A fact-only snapshot contains no separately executed alternatives.
        # Never refresh, adopt, or return another scope's generated B JSON.
        row = self.db.one("SELECT snapshot_json FROM reasoning_chains WHERE run_id=?", (run_id,))
        return loads(row["snapshot_json"]) if row else None

    def _without_disabled_documents(self, value):
        if not self.documents_enabled and isinstance(value, dict) and "document_steps" in value:
            return {key: item for key, item in value.items() if key != "document_steps"}
        return value

    async def _in_pool(self, function, *args, **kwargs):
        # Canceling the awaiting chain must not detach a thread still using
        # the database. Shutdown drains only this bounded CPU/DB work.
        task = asyncio.create_task(run_in_pool("reasoning", function, *args, **kwargs))
        self._pool_tasks.add(task)
        task.add_done_callback(self._pool_tasks.discard)
        result = await asyncio.shield(task)
        return self._without_disabled_documents(result)

    def _cached(self, run_id: str) -> dict | None:
        row = self.db.one("SELECT snapshot_json,model_led_json FROM reasoning_chains WHERE run_id=?", (run_id,))
        return loads(row["model_led_json"] or row["snapshot_json"]) if row else None

    def _save_first(self, run_id: str, chain: dict) -> bool:
        now = now_iso()
        return bool(self.db.execute(
            "INSERT OR IGNORE INTO reasoning_chains(run_id,version,created_at,updated_at,snapshot_json) VALUES(?,?,?,?,?)",
            (run_id, 1, now, now, dumps(chain))))

    def _save_wording(self, run_id: str, chain: dict) -> None:
        if chain.get("wording", {}).get("retryable") or chain.get("wording", {}).get("status") != "complete":
            return
        if not chain.get("permission_scope"):
            raise ValueError("model-led cache requires its effective permission scope")
        self.db.execute("UPDATE reasoning_chains SET model_led_json=?,updated_at=? WHERE run_id=?",
                        (dumps(chain), now_iso(), run_id))

    def _replace_failed_provenance(self, run_id: str, chain: dict) -> bool:
        """Replace only a legacy snapshot explicitly marked as worker failure."""
        return bool(self.db.execute(
            "UPDATE reasoning_chains SET snapshot_json=?,model_led_json=NULL,updated_at=? WHERE run_id=? "
            "AND json_extract(snapshot_json,'$.provenance_error') IS NOT NULL",
            (dumps(chain), now_iso(), run_id)))

    def _model_led_source(self, run_id: str, chain: dict) -> dict:
        """Regenerate only B's presentation from the first saved facts."""
        from copy import deepcopy
        row = self.db.one("SELECT snapshot_json FROM reasoning_chains WHERE run_id=?", (run_id,))
        source = loads(row["snapshot_json"]) if row else deepcopy(chain)
        source["wording"] = {"status": "pending", "model_id": chain.get("wording", {}).get("model_id")}
        return without_composed_text(source)

    def _with_answer(self, run_id: str, chain: dict) -> dict:
        """The delivered answer is comparison input, never a numeric fact."""
        from copy import deepcopy
        result = deepcopy(chain)
        row = self.db.one("SELECT payload_json FROM run_events WHERE run_id=? AND type='done' ORDER BY seq DESC LIMIT 1", (run_id,))
        answer = loads(row["payload_json"], {}).get("answer_markdown") if row else None
        if isinstance(answer, str):
            result["actual_answer_text"] = answer
        result["actual_answer_available"] = isinstance(result.get("actual_answer_text"), str)
        result.pop("semantic", None)
        from .reasoning_chain_presentation import attach_recorded_label_receipts
        return attach_recorded_label_receipts(result)

    async def _measure_impacts(self, run_id, chain, table_policy):
        from .reasoning_chain_impacts import evaluate_chain_impacts
        queries = {node["id"]: node for node in chain.get("nodes", []) if node.get("kind") == "sql"}

        async def execute(sql, *, source_query_id):
            if self.impact_executor is None or source_query_id not in queries:
                return {"ok": False, "error": "measurement_unavailable"}
            return await self.impact_executor(run_id, sql, source_query=queries[source_query_id], table_policy=table_policy)

        async def repair(sql, *, source_query_id, error, alternative):
            from .reasoning_chain_model_led import repair_impact_sql
            return await repair_impact_sql(self.models, chain.get("wording", {}).get("model_id"),
                sql=sql, source_query=queries.get(source_query_id), error=error, alternative=alternative)

        limit = getattr(getattr(self.models, "settings", None), "reasoning_chain_max_impact_items", None)
        return await evaluate_chain_impacts(chain, execute, max_items=limit, repair=repair)

    async def get(self, run_id: str, *, table_policy=None) -> dict:
        if self._closing:
            raise Conflict("查询服务正在关闭", code="engine_stopping")
        permission_scope, table_policy = await self._in_pool(self._permission_scope, run_id, table_policy)
        if self._closing:
            raise Conflict("查询服务正在关闭", code="engine_stopping")
        task_key = run_id + ":" + dumps(permission_scope)
        task = self._tasks.get(task_key)
        if task is None:
            task = asyncio.create_task(self._compute(run_id, table_policy, permission_scope), name="reasoning-chain:" + run_id)
            self._tasks[task_key] = task
            task.add_done_callback(lambda finished: self._finished(task_key, finished))
        return await asyncio.shield(task)

    def _finished(self, run_id: str, task: asyncio.Task) -> None:
        if self._tasks.get(run_id) is task:
            self._tasks.pop(run_id, None)
        # Retrieve exceptions if the originating request was canceled. Do not
        # log model request/response text or change the original run's answer.
        if not task.cancelled():
            task.exception()

    async def _compute(self, run_id: str, table_policy=None, permission_scope=None) -> dict:
        if permission_scope is None:
            permission_scope, table_policy = await self._in_pool(self._permission_scope, run_id, table_policy)
        cached = await self._in_pool(self._scoped_cached, run_id, permission_scope)
        failed_provenance = bool(cached and cached.get("provenance_error"))
        if failed_provenance:
            cached = None
        from .reasoning_chain_model_led import GENERATION_VERSION
        if self.documents_enabled and isinstance(cached, dict) and "document_steps" not in cached:
            from .reasoning_chain_documents import read_document_steps
            documents = await self._in_pool(read_document_steps, self.db, run_id)
            if documents:
                source = await self._in_pool(self._model_led_source, run_id, cached)
                source["document_steps"] = documents
                return await self._word_snapshot(run_id, source, table_policy=table_policy, permission_scope=permission_scope)
        wording = (cached or {}).get("wording", {})
        if cached is not None and wording.get("status") == "complete" and not wording.get("retryable"):
            if cached.get("model_led", {}).get("generation_version") == GENERATION_VERSION:
                return self._without_disabled_documents(cached)
            # An older B presentation is regenerated from the first saved facts.
            source = await self._in_pool(self._model_led_source, run_id, cached)
            return await self._word_snapshot(run_id, source, table_policy=table_policy, permission_scope=permission_scope)
        if cached is not None:
            return await self._word_snapshot(run_id, cached, table_policy=table_policy, permission_scope=permission_scope)
        row = await self._in_pool(self.db.one, "SELECT id,status,chat_model_id FROM runs WHERE id=?", (run_id,))
        if row is None:
            raise NotFound("run 不存在")
        if row["status"] != "done":
            raise Conflict("回答完成后可查询事实链", code="run_not_finished")
        done = await self._in_pool(self.db.one, "SELECT seq FROM run_events WHERE run_id=? AND type='done' LIMIT 1", (run_id,))
        provenance = {"run_id": run_id, "text": "", "numbers": [], "counts": {},
                      "limitations": ["原始数字来源未保留或不可用"]}
        provenance_error = None
        if done is not None:
            for _ in range(2):
                try:
                    provenance = await self.provenance.get(run_id)
                    provenance_error = None
                    break
                except Exception as exc:
                    provenance_error = type(exc).__name__
        from .reasoning_chain import build_chain
        import inspect
        build_kwargs: dict[str, Any] = {"provenance": provenance}
        if "documents_enabled" in inspect.signature(build_chain).parameters:
            build_kwargs["documents_enabled"] = self.documents_enabled
        chain = await self._in_pool(build_chain, self.db, self.data_dir, run_id, **build_kwargs)
        chain = _compact(chain)
        if provenance_error:
            chain["provenance_error"] = provenance_error
            # Worker failure says nothing about retention of the original
            # facts. Do not freeze this temporary absence into either cache.
            chain["limitations"] = ["数字来源暂时未能读取，系统会自动重试。"]
            chain["wording"] = {"status": "unavailable", "error": "provenance_temporarily_unavailable",
                                "retryable": True, "retry_reason": "provenance_unavailable",
                                "fallback_node_ids": [], "summary_fallback": True}
            return self._without_disabled_documents(chain)
        chain["wording"] = {"status": "pending", "model_id": row["chat_model_id"],
                            "fallback_node_ids": [], "summary_fallback": True}
        saved = (await self._in_pool(self._replace_failed_provenance, run_id, chain) if failed_provenance else
                 await self._in_pool(self._save_first, run_id, chain))
        if not saved:
            # Another service instance won the first snapshot. Never rebuild or
            # overwrite its recorded facts, including on a wording retry.
            return await self._compute(run_id, table_policy, permission_scope)
        return await self._word_snapshot(run_id, chain, table_policy=table_policy, permission_scope=permission_scope)

    async def _word_snapshot(self, run_id: str, chain: dict, *, table_policy=None, permission_scope=None) -> dict:
        if chain.get("status") == "unavailable":
            chain["wording"] = {"status": "unavailable", "error": "facts_unavailable",
                                "fallback_node_ids": [], "summary_fallback": True}
        else:
            model_id = chain.get("wording", {}).get("model_id")
            if not model_id:  # Compatibility with existing pending snapshots.
                row = await self._in_pool(self.db.one, "SELECT chat_model_id FROM runs WHERE id=?", (run_id,))
                model_id = row["chat_model_id"] if row else None
            if not model_id and hasattr(self.models, "default_chat"):
                current = await self._in_pool(self.models.default_chat)
                model_id = current.id if current else None
            from .reasoning_chain_model_led import word_chain_model_led
            model_rows = getattr(getattr(self.models, "settings", None), "model_rows", 64)
            # A pending snapshot saved by an older version still carries the
            # program-composed sentences; the model rewrites from facts only.
            chain = without_composed_text(chain)
            chain = await self._in_pool(retained_result_context, self.db, chain, model_rows)
            chain = await self._in_pool(self._with_answer, run_id, chain)
            async def read_result_page(args):
                return await self._read_result_page(run_id, chain, args)
            chain["_result_reader"] = read_result_page
            try:
                chain = await word_chain_model_led(chain, self.models, model_id)
            finally:
                chain.pop("_result_reader", None)
            chain = await self._measure_impacts(run_id, chain, table_policy)
            chain = _compact(chain)
        if chain.get("wording", {}).get("status") == "complete" and not chain.get("wording", {}).get("retryable"):
            chain["permission_scope"] = permission_scope
            await self._in_pool(self._save_wording, run_id, chain)
        return self._without_disabled_documents(chain)

    async def _read_result_page(self, run_id: str, chain: dict, args: dict) -> dict:
        """Read only a result already in this authorized recorded chain.

        SQLite pages the stored frame JSON without querying the data source.
        No arbitrary run or frame identifier is accepted from the model.
        """
        result_id, offset, limit = args.get("result_id"), args.get("offset", 0), args.get("limit", 64)
        if (isinstance(offset, bool) or not isinstance(offset, int) or offset < 0 or
                isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 256):
            return {"ok": False, "error": "invalid_result_page", "message": "offset须为非负整数，limit须为1至256。"}
        node = next((node for node in chain.get("nodes", []) if node.get("id") == result_id and node.get("kind") == "result"), None)
        if node is None or not node.get("data", {}).get("frame_id"):
            return {"ok": False, "error": "result_not_in_recorded_chain"}
        data = node["data"]
        native = data.get("run_id") or run_id
        frame = await self._in_pool(self.db.one, "SELECT columns_json,row_count,truncated,result_meta_json FROM frames WHERE run_id=? AND frame_id=?", (native, data["frame_id"]))
        if frame is None:
            return {"ok": False, "error": "retained_result_unavailable", "result_id": result_id}
        metadata = loads(frame["result_meta_json"], {})
        saved_result = metadata.get("result_id") or data.get("result_id")
        native_run = await self._in_pool(self.db.one, "SELECT scope_json FROM runs WHERE id=?", (native,))
        namespace = loads(native_run["scope_json"], {}).get("tool_result_run_id") if native_run else None
        cursor = await self._in_pool(_retained_cursor_page, self.data_dir, native, namespace, saved_result, offset, limit)
        if cursor is not None:
            if not cursor.get("ok"):
                return {**cursor, "result_id": result_id}
            rows = cursor["rows"]
        else:
            records = await self._in_pool(self.db.query,
                "SELECT value FROM frames,json_each(frames.rows_json) WHERE run_id=? AND frame_id=? AND CAST(json_each.key AS INTEGER)>=? ORDER BY CAST(json_each.key AS INTEGER) LIMIT ?",
                (native, data["frame_id"], offset, limit))
            rows = [loads(record["value"]) for record in records]
        return {"ok": True, "result_id": result_id, "columns": loads(frame["columns_json"]), "rows": rows,
                "row_offset": offset, "row_count": frame["row_count"], "truncated": bool(frame["truncated"]),
                "has_more": bool(rows) and offset + len(rows) < frame["row_count"],
                "limited_to_saved_preview": cursor is None and offset + len(rows) < frame["row_count"],
                "next_args": {"result_id": result_id, "offset": offset + len(rows), "limit": limit} if rows and offset + len(rows) < frame["row_count"] else None}

    async def stop(self) -> None:
        self._closing = True
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # Model streams are canceled above; only already-admitted CPU/DB work
        # must finish before the owner can close its database safely.
        await asyncio.gather(*self._pool_tasks, return_exceptions=True)
