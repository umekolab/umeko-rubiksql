"""RunService：执行槽、生命周期、事件、结果帧、中断与续跑。"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
import time
from copy import deepcopy
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from typing import Any

from rubiksql_hb.tools import sql as main_sql

from ..catalog import CatalogService
from ..concurrency.pools import run_in_pool
from ..errors import CapacityExceeded, Conflict, Gone, NotFound, Unprocessable, ValidationError
from ..hb.query_embedding import question_embedding
from ..ids import new_id
from ..knowledge.user_rules import owner_key
from ..knowledge.versions import WorkspaceCache
from ..llm.models import ModelService
from ..settings import Settings
from ..sources.redact import public_error
from ..storage import Database
from ..storage.db import dumps, loads, now_iso
from ..storage.events import RUN_EVENTS, EventLog
from ..utils.timing import Stopwatch
from .loop import PROMPT_VERSION, Cancelled, LoopInput, run_loop
from .exports import ExportService
from .policy import TablePolicy, parse_policies
from .scope import Scope, ScopedSource
from .tools import Frame
from .input_access import InputAccessPythonWorkspace, InputAccessToolRunner as ToolRunner
from .wording import asked_choice

ENGINE_RESTARTED = {"code": "engine_restarted", "message": "查询服务重启，本次查询中断"}
log = logging.getLogger(__name__)
FRAME_METADATA_COLUMNS = (
    "run_id,frame_id,source_id,sql,columns_json,row_count,truncated,elapsed_ms,result_meta_json,"
    "CASE WHEN json_extract(result_meta_json, '$.preview_row_count') IS NULL "
    "THEN json_array_length(rows_json) END AS legacy_preview_row_count"
)


def _coerce_flag(value: Any) -> bool:
    """`scope_json` 与请求体里的 followups / chart 开关共用一条归一规则：缺省（None）视为开启，其余按真值。"""
    return True if value is None else bool(value)


class RunService:
    def __init__(self, db: Database, settings: Settings, models: ModelService, workspaces: WorkspaceCache, catalog: CatalogService) -> None:
        self.db = db
        self.settings = settings
        self.models = models
        self.workspaces = workspaces
        self.catalog = catalog
        self.events = EventLog(db, RUN_EVENTS)
        self._tasks: dict[str, Any] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._cancel: set[str] = set()
        self._active_scopes: dict[str, Scope] = {}
        self._lock = threading.Lock()
        self._creation_lock = threading.Lock()
        self._starting_runs = 0
        self.exports = ExportService(db, settings.data_dir / "result-exports")
        from .number_provenance_worker import NumberProvenanceWorkers
        self._number_provenance = NumberProvenanceWorkers(db, settings.data_dir, settings)
        from .reasoning_chain_service import ReasoningChainService
        self._reasoning_chain = ReasoningChainService(db, settings.data_dir, models, self._number_provenance,
                                                    impact_executor=self._execute_chain_alternative,
                                                    permission_scope_resolver=self._reasoning_chain_permission_scope)
        # Suspended clarification keeps its SQLite/temp/virtual-ID session alive until
        # resume, cancellation or engine shutdown. Permission changes use a fresh session.
        self._suspended: dict[str, tuple[ToolRunner, Scope, dict[str, TablePolicy] | None]] = {}
        self._suspended_since: dict[str, float] = {}
        self._suspended_timers: dict[str, asyncio.TimerHandle] = {}
        self._suspended_cleanup: set[asyncio.Task] = set()
        # A delivered answer no longer owns the lifetime of unrelated cursor
        # saves. Keep their scopes/sessions alive until the original IO drains.
        self._result_saves: dict[str, tuple[ToolRunner, Scope, asyncio.Task]] = {}
        # Delivered answers release run capacity while their optional wording
        # keeps the original client, result pager and scope alive.
        self._auxiliary: dict[str, tuple[ToolRunner, Scope, asyncio.Task]] = {}
        # main 的 SQLite 执行器给每条查询 20 分钟 CPU（评测的量级）；产品里一条跑飞的探查 SQL 按
        # sqlite_probe_timeout_s 中止（不超过 sql_timeout_s）。最终 SQL 另有 main 的 30 秒上限
        main_sql._SQL_TIMEOUT_SEC = min(float(settings.sql_timeout_s), float(settings.sqlite_probe_timeout_s))

    # ---------- 查询 ----------
    @staticmethod
    def _canonical_bindings(bindings: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        """Normalize host document grants before persisting a run snapshot."""
        normalized = []
        for raw in bindings or []:
            if not isinstance(raw, dict) or not raw.get("container_id"):
                continue
            item = {str(k): v for k, v in raw.items() if k in {"container_id", "collection_ids", "revision", "generation", "collection_revisions"}}
            item["container_id"] = str(item["container_id"])
            ids = item.get("collection_ids", [])
            item["collection_ids"] = sorted({str(value) for value in ids}) if isinstance(ids, list) else []
            revisions = item.get("collection_revisions", {})
            item["collection_revisions"] = {str(k): int(v) for k, v in revisions.items() if isinstance(v, (int, float, str)) and str(v).isdigit()} if isinstance(revisions, dict) else {}
            if item.get("revision") is not None:
                try:
                    item["revision"] = int(item["revision"])
                except (TypeError, ValueError):
                    item.pop("revision", None)
            if item.get("generation") is not None:
                try:
                    item["generation"] = int(item["generation"])
                except (TypeError, ValueError):
                    item.pop("generation", None)
            normalized.append(item)
        return sorted(normalized, key=lambda value: (value["container_id"], tuple(value["collection_ids"])))

    @staticmethod
    def _bounded_rules(rules: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        """Keep host-resolved rules deterministic and within prompt budget."""
        output = []
        for raw in rules or []:
            if not isinstance(raw, dict) or raw.get("id") is None:
                continue
            item = dict(raw)
            item["id"] = str(item["id"])
            for key, limit in (("title", 240), ("content", 4000)):
                if key in item and item[key] is not None:
                    item[key] = str(item[key])[:limit]
            output.append(item)
            if len(output) >= 100:
                break
        return output

    @staticmethod
    def _bounded_descriptions(descriptions: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        """Normalize host-resolved descriptions while retaining explicit clears."""
        output = []
        for raw in descriptions or []:
            if not isinstance(raw, dict):
                continue
            table = raw.get("table_name", raw.get("table"))
            if not isinstance(table, str) or not table.strip():
                continue
            item = {str(k): v for k, v in raw.items() if k in {
                "logical_source_id", "source_id", "table_name", "table", "column_name", "column",
                "content", "desc", "origin", "enabled", "revision"}}
            item["table_name"] = table.strip()
            column = item.get("column_name", item.get("column"))
            item["column_name"] = column.strip() if isinstance(column, str) else ""
            item["content"] = str(item.get("content", item.get("desc", "")) or "")[:4000]
            if item.get("logical_source_id") is not None:
                item["logical_source_id"] = str(item["logical_source_id"])
            output.append(item)
            if len(output) >= 200:
                break
        return output

    @staticmethod
    def _bounded_synonyms(synonyms: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        """Normalize host-provided terminology without allowing prompt-sized records."""
        output = []
        for raw in synonyms or []:
            if not isinstance(raw, dict) or raw.get("id") is None:
                continue
            table = raw.get("table_name", raw.get("table"))
            synonym = str(raw.get("synonym") or "").strip()
            canonical = str(raw.get("canonical") or "").strip()
            if not isinstance(table, str) or not table.strip() or not synonym or not canonical:
                continue
            item = {str(k): v for k, v in raw.items() if k in {
                "id", "revision", "scope", "scope_id", "logical_source_id", "source_id",
                "table_name", "table", "column_name", "column", "synonym", "canonical",
                "enabled", "updated_at"}}
            item["id"] = str(item["id"])
            item["table_name"] = table.strip()[:512]
            item["column_name"] = str(item.get("column_name", item.get("column", "")) or "").strip()[:512]
            item["synonym"] = synonym[:400]
            item["canonical"] = canonical[:400]
            item["enabled"] = bool(item.get("enabled", True))
            if item["enabled"]:
                output.append(item)
            if len(output) >= 200:
                break
        return output

    @staticmethod
    def _bounded_examples(examples: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        """Normalize verified Q->SQL overlays and their table references."""
        import json
        output = []
        for raw in examples or []:
            if not isinstance(raw, dict) or raw.get("id") is None:
                continue
            question = str(raw.get("question") or "").strip()
            sql = str(raw.get("sql") or "").strip()
            if not question or not sql or not bool(raw.get("verified_by_user", True)) or not bool(raw.get("enabled", True)):
                continue
            refs = raw.get("referenced_tables")
            if refs is None:
                refs = raw.get("referenced_tables_json", [])
            if isinstance(refs, str):
                try:
                    refs = json.loads(refs)
                except (TypeError, ValueError):
                    refs = []
            if not isinstance(refs, list) or any(not isinstance(ref, str) or not ref.strip() for ref in refs):
                continue
            item = {str(k): v for k, v in raw.items() if k in {
                "id", "revision", "scope", "scope_id", "logical_source_id", "source_id",
                "question", "sql", "referenced_tables", "referenced_tables_json", "notes",
                "origin_run_id", "origin_frame_id", "verified_by_user", "enabled", "updated_at"}}
            item["id"] = str(item["id"])
            item["question"] = question[:4000]
            item["sql"] = sql[:12000]
            item["referenced_tables"] = list(dict.fromkeys(str(ref).strip()[:512] for ref in refs))
            item["notes"] = str(item.get("notes") or "")[:2000]
            item["verified_by_user"] = True
            item["enabled"] = True
            output.append(item)
            if len(output) >= 100:
                break
        return output

    @staticmethod
    def _filter_run_knowledge(scope: Scope, synonyms: list[dict[str, Any]] | None,
                              examples: list[dict[str, Any]] | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Keep only overlays whose source and every referenced table are visible."""
        from ..hb.main_runtime import relation_id

        sources = {str(source.id): source for source in scope.sources}
        visible: dict[str, dict[str, Any]] = {}
        for source in scope.sources:
            for table in source.visible_tables:
                names = {str(table.name), str(source.relation_name(table)), str(relation_id(table))}
                for name in names:
                    visible.setdefault(name.casefold(), {})[str(source.id)] = table

        def matches(source_id: str | None, ref: str) -> list[tuple[str, Any]]:
            if not isinstance(ref, str) or not ref.strip():
                return []
            folded = ref.strip().casefold()
            if source_id:
                source = sources.get(str(source_id))
                if source is None:
                    return []
                return [(str(source.id), table) for table in source.match_visible(ref)]
            return [(sid, table) for sid, table in visible.get(folded, {}).items()]

        accepted_synonyms = []
        for raw in synonyms or []:
            sid = raw.get("source_id", raw.get("logical_source_id"))
            hits = matches(str(sid) if sid is not None else None, str(raw.get("table_name", raw.get("table", ""))))
            if len(hits) != 1:
                continue
            item = dict(raw)
            item["source_id"] = hits[0][0]
            accepted_synonyms.append(item)

        accepted_examples = []
        for raw in examples or []:
            sid = raw.get("source_id", raw.get("logical_source_id"))
            refs = raw.get("referenced_tables") or []
            # A verified example without an explicit table boundary cannot be
            # proven safe under a restricted run scope.
            if not refs:
                continue
            # Include table references parsed from SQL, even if the host's
            # metadata list was incomplete. This keeps a denied relation from
            # hiding behind an under-specified referenced_tables field.
            candidate_sources = [sources.get(str(sid))] if sid is not None else list(scope.sources)
            candidate_sources = [source for source in candidate_sources if source is not None]
            parsed_by_source: dict[str, list[str]] = {}
            for candidate in candidate_sources:
                try:
                    import sqlglot
                    from sqlglot import exp
                    from ..sources.kinds import get as get_kind
                    from ..sources.kinds.engine import resolve
                    dialect = resolve(get_kind(candidate.kind).sql.sqlglot_dialect, candidate.spec.connection)
                    tree = sqlglot.parse_one(str(raw.get("sql") or ""), read=dialect)
                    ctes = {cte.alias_or_name.casefold() for cte in tree.find_all(exp.CTE)}
                    parsed = []
                    for table in tree.find_all(exp.Table):
                        ref = f"{table.db}.{table.name}" if table.db else table.name
                        if ref.casefold() not in ctes:
                            parsed.append(ref)
                    parsed_by_source[str(candidate.id)] = list(dict.fromkeys(parsed))
                except Exception:
                    parsed_by_source[str(candidate.id)] = []
            if sid is None:
                candidate_ids = {source_id for ref in refs for source_id, _ in matches(None, ref)}
                candidate_ids = {source_id for source_id, parsed in parsed_by_source.items()
                                 if any(matches(source_id, ref) for ref in parsed)} if not candidate_ids else candidate_ids
                if len(candidate_ids) != 1:
                    continue
                sid = next(iter(candidate_ids))
            source = sources.get(str(sid))
            if source is None:
                continue
            refs = list(dict.fromkeys([*refs, *parsed_by_source.get(str(source.id), [])]))
            resolved = []
            for ref in refs:
                hits = matches(str(sid) if sid is not None else None, ref)
                if len(hits) != 1:
                    resolved = []
                    break
                resolved.append(hits[0])
            if not resolved:
                continue
            item = dict(raw)
            if resolved:
                item["source_id"] = resolved[0][0]
            accepted_examples.append(item)
        return accepted_synonyms, accepted_examples

    def _admit_document_bindings(self, bindings: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        """Resolve live container and collection revisions at run admission."""
        normalized = self._canonical_bindings(bindings)
        service = getattr(self, "document_service", None)
        if not normalized:
            return []
        if service is None:
            raise Unprocessable("文档服务不可用", code="snapshot_changed")
        resolved = []
        for binding in normalized:
            cid = binding["container_id"]
            try:
                state = service.container_state(cid)
            except Exception as exc:
                raise Unprocessable("文档容器不可用", code="snapshot_changed") from exc
            if state.get("state") != "active":
                raise Unprocessable("文档容器正在删除", code="snapshot_changed")
            item = dict(binding)
            live_generation = int(state.get("generation", 1))
            if item.get("generation") is not None and int(item["generation"]) != live_generation:
                raise Unprocessable("文档容器版本已变化", code="snapshot_changed")
            item["generation"] = live_generation
            revisions = {}
            for collection_id in item.get("collection_ids", []):
                try:
                    with service.lock:
                        collection = service.store.get_collection(cid, collection_id)
                except Exception as exc:
                    raise Unprocessable("文档集合不可用", code="snapshot_changed") from exc
                revision = int(collection.get("revision", 1))
                revisions[collection_id] = revision
            requested_revisions = item.get("collection_revisions", {})
            if requested_revisions and any(str(requested_revisions.get(cid)) != str(revision)
                                           for cid, revision in revisions.items()
                                           if cid in requested_revisions):
                raise Unprocessable("文档集合版本已变化", code="snapshot_changed")
            if not revisions:
                raise Unprocessable("文档容器版本已变化", code="snapshot_changed")
            item["collection_revisions"] = revisions
            item["revision"] = state["revision"]
            resolved.append(item)
        return self._canonical_bindings(resolved)

    def _run_snapshot(self, *, mode: str, scope: list[str], pinned: dict[str, int] | None,
                      bindings: list[dict[str, Any]] | None, rules: list[dict[str, Any]] | None,
                      session_key: str | None, descriptions: list[dict[str, Any]] | None = None,
                      description_revisions: dict[str, Any] | None = None,
                      synonyms: list[dict[str, Any]] | None = None,
                      examples: list[dict[str, Any]] | None = None,
                      synonym_revisions: dict[str, Any] | None = None,
                      example_revisions: dict[str, Any] | None = None) -> dict[str, Any]:
        source_versions = {str(key): value for key, value in (pinned or {}).items()}
        for source_id in scope:
            if source_id in source_versions:
                continue
            row = self.db.one("SELECT active_version FROM sources WHERE id=?", (source_id,))
            if row is not None:
                source_versions[source_id] = row["active_version"]
        rule_revisions = {}
        for row in rules or []:
            if isinstance(row, dict) and row.get("id") is not None:
                rule_revisions[str(row["id"])] = row.get("revision")
        synonym_revisions = dict(synonym_revisions or {})
        example_revisions = dict(example_revisions or {})
        for row in synonyms or []:
            if isinstance(row, dict) and row.get("id") is not None and row.get("revision") is not None:
                synonym_revisions[str(row["id"])] = row["revision"]
        for row in examples or []:
            if isinstance(row, dict) and row.get("id") is not None and row.get("revision") is not None:
                example_revisions[str(row["id"])] = row["revision"]
        return {"mode": mode, "session_key": session_key, "source_versions": source_versions,
                "document_bindings": self._canonical_bindings(bindings), "rule_revisions": rule_revisions,
                "run_descriptions": self._bounded_descriptions(descriptions),
                "description_revisions": dict(description_revisions or {}),
                "synonym_revisions": synonym_revisions, "example_revisions": example_revisions}

    def _live_snapshot_matches(self, snapshot: dict[str, Any], *, mode: str, scope: list[str],
                               bindings: list[dict[str, Any]], rules: list[dict[str, Any]],
                               session_key: str | None, descriptions: list[dict[str, Any]] | None = None,
                               description_revisions: dict[str, Any] | None = None,
                               synonyms: list[dict[str, Any]] | None = None,
                               examples: list[dict[str, Any]] | None = None,
                               synonym_revisions: dict[str, Any] | None = None,
                               example_revisions: dict[str, Any] | None = None) -> bool:
        if not isinstance(snapshot, dict):
            return False
        if snapshot.get("mode", mode) != mode or snapshot.get("session_key") != session_key:
            return False
        expected_bindings = self._canonical_bindings(bindings)
        try:
            live_bindings = self._admit_document_bindings(expected_bindings)
        except Unprocessable:
            return False
        if live_bindings != expected_bindings:
            return False
        expected = self._run_snapshot(mode=mode, scope=scope, pinned=snapshot.get("source_versions"),
                                      bindings=live_bindings, rules=rules, session_key=session_key,
                                      descriptions=descriptions, description_revisions=description_revisions,
                                      synonyms=synonyms, examples=examples,
                                      synonym_revisions=synonym_revisions, example_revisions=example_revisions)
        saved_sources = snapshot.get("source_versions", {})
        if saved_sources:
            for source_id, version in saved_sources.items():
                row = self.db.one("SELECT active_version FROM sources WHERE id=?", (source_id,))
                if row is None or row["active_version"] != version:
                    return False
        return (self._canonical_bindings(snapshot.get("document_bindings")) == expected["document_bindings"]
                and snapshot.get("rule_revisions", {}) == expected["rule_revisions"]
                and self._bounded_descriptions(snapshot.get("run_descriptions")) == expected["run_descriptions"]
                and snapshot.get("description_revisions", {}) == expected["description_revisions"]
                and snapshot.get("synonym_revisions", {}) == expected["synonym_revisions"]
                and snapshot.get("example_revisions", {}) == expected["example_revisions"])

    def diagnosis_summary(self, run_id: str) -> dict[str, Any]:
        from .diagnosis import diagnosis_summary
        task = self._tasks.get(run_id)
        return diagnosis_summary(self.db, run_id, allow_capture=task is None or task.done())

    async def number_provenance(self, run_id: str) -> dict[str, Any]:
        """Compute only on explicit request, or read its result-retained cache."""
        await self._await_auxiliary(run_id)
        return await self._number_provenance.get(run_id)

    async def reasoning_chain(self, run_id: str, table_policy: dict | None = None) -> dict[str, Any]:
        """Build B on demand; additional SQL uses the caller's current scope."""
        await self._await_auxiliary(run_id)
        return await self._reasoning_chain.get(run_id, table_policy=table_policy)

    async def _await_auxiliary(self, run_id: str) -> None:
        pending = getattr(self, "_auxiliary", {}).get(run_id)
        if pending is not None:
            # Canceling this HTTP reader must not interrupt the billed stream.
            await asyncio.shield(pending[2])

    def _reasoning_chain_permission_scope(self, run_id: str, table_policy: dict | None) -> dict:
        """Resolve current and original grants before every B cache lookup.

        Opening this scope leases saved metadata, not a SQL connection. Passing
        the resolved listed policy to measurement also prevents newly appearing
        relations from widening the request while its wording is generated.
        """
        row = self.db.one("SELECT scope_json,knowledge_json FROM runs WHERE id=?", (run_id,))
        if row is None:
            raise NotFound("run 不存在")
        stored = loads(row["scope_json"], {})
        ids = stored.get("source_ids", [])
        scope = self._open_scope(ids, None, parse_policies(stored.get("table_policy")), loads(row["knowledge_json"], {}))
        try:
            current = parse_policies(table_policy)
            resolved = {sid: {"mode": "listed", "allow": [], "deny": []} for sid in ids}
            for source in scope.sources:
                permitted, denied = set(source.allowed_tables), set(source.effective_denied)
                if current is not None:
                    viewer, excluded = current.get(source.id, TablePolicy("listed")).resolve(source.meta)
                    permitted.intersection_update(viewer)
                    denied.update(excluded)
                resolved[source.id] = {"mode": "listed", "allow": sorted(permitted), "deny": sorted(denied)}
            return resolved
        finally:
            scope.dispose()

    async def _execute_chain_alternative(self, run_id: str, sql: str, *, source_query: dict,
                                         table_policy: dict | None = None) -> dict:
        """Use the ordinary guarded read-only tool without changing run records.

        This is a separate measurement made now, not part of the old answer.
        The source is anchored to a recorded SQL and both original and current
        table grants apply. No embeddings or answer-generation tools are used.
        """
        row = self.db.one("SELECT scope_json,knowledge_json FROM runs WHERE id=?", (run_id,))
        if row is None:
            raise NotFound("run 不存在")
        stored = loads(row["scope_json"], {})
        source_id = source_query.get("data", {}).get("source_id")
        if source_id not in stored.get("source_ids", []):
            raise Unprocessable("替代计算的数据源不在原查询范围内", code="source_out_of_scope")
        scope = await run_in_pool("tools", self._open_scope, [source_id], None,
                                  parse_policies(stored.get("table_policy")), loads(row["knowledge_json"], {}))
        runner = None
        try:
            source = scope.resolve(source_id)
            current = parse_policies(table_policy)
            if current is not None:
                permitted, denied = current.get(source_id, TablePolicy("listed")).resolve(source.meta)
                source.permitted = set(source.permitted or ()).intersection(permitted)
                source.denied.update(denied)
            runner = ToolRunner(scope, lambda _text: [], model_rows=self.settings.model_rows,
                                frame_max_rows=self.settings.frame_max_rows, frame_max_bytes=self.settings.frame_max_bytes,
                                owner=stored.get("owner", ""), proposals=False)
            outcome = await runner.call("run_sql", {"sql": sql, "db_id": source_id})
            if outcome.frame_id:
                await runner.complete_sql_results(frame_ids=[outcome.frame_id])
            frame = runner.frames.get(outcome.frame_id)
            result = dict(outcome.result) if isinstance(outcome.result, dict) else outcome.result
            if frame is not None and isinstance(result, dict):
                from rubiksql_hb.json_values import exact_json_values
                result.update(columns=frame.columns, rows=exact_json_values(frame.rows), row_count=frame.row_count,
                              row_count_exact=frame.row_count_exact, truncated=frame.truncated, elapsed_ms=frame.elapsed_ms,
                              possibly_truncated=frame.possibly_truncated)
            return {"ok": outcome.ok, "result": result, "error": outcome.error, "frame_id": outcome.frame_id}
        finally:
            if runner is not None:
                # A derived query may have an already-started cursor; drain it
                # before disposing its private scope, including on shutdown.
                await runner.complete_sql_results()
                await run_in_pool("tools", runner.close)
            await run_in_pool("tools", scope.dispose)

    def diagnosis(self, run_id: str) -> dict[str, Any]:
        from .diagnosis import diagnosis
        from .diagnosis_context import source_context
        result = diagnosis(self.db, run_id)
        result["source_context"] = source_context(self.db, run_id)
        if result["source_context"] is None:
            result["not_recorded"] = [*result.get("not_recorded", []), "source_context"]
        return result

    def get(self, run_id: str) -> dict[str, Any]:
        row = self.db.one("SELECT * FROM runs WHERE id = ?", (run_id,))
        if row is None:
            raise NotFound("run 不存在")
        result = None
        if row["status"] == "done":
            done = self.db.one("SELECT payload_json FROM run_events WHERE run_id = ? AND type = 'done' ORDER BY seq DESC LIMIT 1", (run_id,))
            result = loads(done["payload_json"]) if done else None
            if result:
                for frame in result.get("frames", []):
                    saved = self.db.one(f"SELECT {FRAME_METADATA_COLUMNS} FROM frames WHERE run_id=? AND frame_id=?", (run_id, frame["frame_id"]))
                    if saved is not None:
                        frame.update(self._saved_frame(saved, include_rows=False))
        return {
            "id": row["id"], "status": row["status"], "parent_run_id": row["parent_run_id"], "question": row["question"],
            "pasted_blocks": loads(row["scope_json"], {}).get("pasted_blocks", []),
            "served_model": row["served_model"], "elapsed_ms": row["elapsed_ms"], "error": loads(row["error"]) if row["error"] else None,
            "clarification": loads(row["clarification_json"]) if row["clarification_json"] else None, "last_seq": self.events.last_seq(run_id),
            "client_ref": row["client_ref"], "created_at": row["created_at"], "finished_at": row["finished_at"], "result": result,
            "knowledge": loads(row["knowledge_json"], None),
            "resumable": row["status"] == "suspended" and bool(row["transcript_json"]),
            "frames": self.frames(run_id),
        }

    def frames(self, run_id: str) -> list[dict[str, Any]]:
        if self.db.one("SELECT id FROM runs WHERE id=?", (run_id,)) is None:
            raise NotFound("run 不存在")
        return [self._saved_frame(row, include_rows=False) for row in self.db.query(
            f"SELECT {FRAME_METADATA_COLUMNS} FROM frames WHERE run_id=? ORDER BY created_at,rowid", (run_id,))]

    def frame(self, run_id: str, frame_id: str) -> dict[str, Any]:
        row = self.db.one("SELECT * FROM frames WHERE run_id=? AND frame_id=?", (run_id, frame_id))
        if row is None:
            raise NotFound("结果帧不存在或已过期", code="frame_not_found")
        return self._saved_frame(row, include_rows=True)

    def _saved_frame(self, row, *, include_rows: bool) -> dict[str, Any]:
        result = {
            "frame_id": row["frame_id"], "source_id": row["source_id"], "sql": row["sql"], "columns": loads(row["columns_json"], []),
            "row_count": row["row_count"], "truncated": bool(row["truncated"]), "elapsed_ms": row["elapsed_ms"],
        }
        result.update(loads(row["result_meta_json"], {}))
        if result.get("preview_row_count") is None:
            result["preview_row_count"] = (len(loads(row["rows_json"], [])) if include_rows
                                           else row["legacy_preview_row_count"])
        if result.get("observed_row_count") is None:
            result["observed_row_count"] = result["preview_row_count"]
        for flag in ("row_limit_reached", "payload_limit_reached", "frame_payload_limit_reached"):
            if result.get(flag) is None:
                result[flag] = False
        if result.get("session_snapshot_required") is None:
            result["session_snapshot_required"] = False
        if include_rows:
            from rubiksql_hb.json_values import exact_json_values
            result["rows"] = exact_json_values(loads(row["rows_json"], []))
        job = self.exports.for_frame(row["run_id"], row["frame_id"])
        if job:
            result.update(export_id=job["export_id"], export=job)
        return result

    def export_frame(self, run_id: str, frame_id: str, table_policy: dict[str, Any] | None = None,
                     *, _recover_export_id: str | None = None) -> dict:
        """Explicitly export a saved SQL step; listing or reading never executes SQL."""
        row = self.db.one("SELECT * FROM runs WHERE id=?", (run_id,))
        if row is None:
            raise NotFound("run 不存在")
        frame = self.frame(run_id, frame_id)
        if frame.get("kind") == "python":
            stored = loads(row["scope_json"], {})
            original = (frame.get("python_scope") or {}).get("sources")
            if not isinstance(original, list) or any(
                not isinstance(item, dict) or item.get("id") not in stored.get("source_ids", [])
                for item in original
            ):
                raise Unprocessable("结果帧的数据源不在原查询范围内", code="frame_source_out_of_scope")
            scope = self._open_scope([item["id"] for item in original], None,
                                     parse_policies(stored.get("table_policy")), loads(row["knowledge_json"], {}))
            try:
                current = parse_policies(table_policy)
                for item in original:
                    source = scope.resolve(item["id"])
                    permitted = source.allowed_tables
                    if current is not None:
                        permitted, _ = current.get(source.id, TablePolicy("listed")).resolve(source.meta)
                        permitted = permitted.intersection(source.allowed_tables)
                    if not set(item.get("tables", [])).issubset(permitted):
                        raise Unprocessable("当前表权限已收窄，不能导出先前的分析结果", code="permission_denied")
            finally:
                scope.dispose()
            # The complete output was exported during the Python call. Never
            # open a database connection or execute SQL for this derived table.
            exported = self.exports.for_frame(run_id, frame_id)
            if not exported:
                raise Gone("Python 完整结果不可用，请重新运行分析", code="python_export_unavailable")
            return exported
        export_sql = frame.get("export_sql") or frame["sql"]
        snapshot_path = frame.get("session_snapshot_path")
        if frame.get("session_snapshot_required") and not snapshot_path:
            raise Gone("这条查询的临时结果输入保存失败，不能完整导出，请重新提问", code="frame_session_expired")
        temporary_tables: set[str] = set()
        if snapshot_path:
            from contextlib import closing
            from pathlib import Path
            import sqlite3
            path = Path(snapshot_path)
            if not path.is_file():
                raise Gone("这条查询的临时结果输入已过期，请重新提问", code="frame_session_expired")
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
                temporary_tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        stored = loads(row["scope_json"], {})
        if frame["source_id"] not in stored.get("source_ids", []):
            raise Unprocessable("结果帧的数据源不在原查询范围内", code="frame_source_out_of_scope")
        scope = self._open_scope([frame["source_id"]], None, parse_policies(stored.get("table_policy")),
                                 loads(row["knowledge_json"], {}))
        try:
            source = scope.resolve(frame["source_id"])
            current = parse_policies(table_policy)
            if current is not None:
                # Missing a source in an explicitly supplied policy is no access.
                permitted, denied = current.get(source.id, TablePolicy("listed")).resolve(source.meta)
                if snapshot_path and not source.allowed_tables.issubset(permitted):
                    raise Unprocessable("当前表权限已收窄，不能导出先前的临时结果", code="permission_denied")
                source.permitted.intersection_update(permitted)
                source.denied.update(denied)
            from .es_date_recovery import ES_DATE_COUNT
            if frame.get("kind") == ES_DATE_COUNT:
                original = (frame.get("completeness") or {}).get("permission_scope")
                if source.kind != "elasticsearch" or not original or not set(original).issubset(source.allowed_tables):
                    raise Unprocessable("当前表权限已收窄，不能导出先前的日期计数", code="permission_denied")
                owner = owner_key(stored.get("owner"))
                if _recover_export_id is not None:
                    return self.exports.resume(run_id, _recover_export_id, frame_id, source, "", owner=owner)
                return self.exports.request(run_id, frame_id, source, "", owner=owner)
            from ..sources.guard import check_sql
            from ..sources.kinds import get as get_kind
            kd = get_kind(source.kind)
            guard_sql = export_sql
            if temporary_tables:
                import sqlglot
                from sqlglot import exp
                statement = sqlglot.parse_one(export_sql, read="sqlite")
                for table in statement.find_all(exp.Table):
                    if table.db == "sess" and table.name in temporary_tables:
                        table.set("db", None)
                guard_sql = statement.sql(dialect="sqlite")
            guard = check_sql(guard_sql, traits=kd.sql, connection=source.spec.connection, label=kd.label,
                              allowed_tables=source.allowed_tables | temporary_tables,
                              denied_tables=source.effective_denied, max_rows=self.settings.frame_max_rows)
            if not guard.ok:
                raise Unprocessable(guard.error or "当前权限不能导出这条查询", code=guard.code or "export_query_rejected")
            if _recover_export_id is not None:
                return self.exports.resume(run_id, _recover_export_id, frame_id, source, export_sql,
                                           sqlite_session_path=snapshot_path, owner=owner_key(stored.get("owner")))
            return self.exports.request(run_id, frame_id, source, export_sql, sqlite_session_path=snapshot_path,
                                        owner=owner_key(stored.get("owner")))
        finally:
            scope.dispose()

    def _running_ids(self) -> list[str]:
        with self._lock:
            return [rid for rid, t in self._tasks.items() if not t.done()]

    def metrics(self) -> dict[str, Any]:
        """按状态统计的 run 数与平均耗时；给 /v1/metrics。"""
        rows = self.db.query("SELECT status, count(*) AS n, AVG(elapsed_ms) AS avg_ms FROM runs GROUP BY status")
        return {"runs": {r["status"]: {"count": r["n"], "avg_elapsed_ms": r["avg_ms"]} for r in rows}}

    def model_diagnostics(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.db.query("SELECT r.id, r.created_at, r.chat_model_id, r.served_model, r.status FROM runs r WHERE EXISTS (SELECT 1 FROM model_diagnostics d WHERE d.run_id=r.id) ORDER BY r.created_at DESC, r.rowid DESC LIMIT ?", (max(1, min(100, limit)),))
        return [{"run_id": r["id"], "created_at": r["created_at"], "chat_model_id": r["chat_model_id"],
                 "served_model": r["served_model"], "status": r["status"],
                 "steps": [loads(d["record_json"]) for d in self.db.query("SELECT record_json FROM model_diagnostics WHERE run_id=? ORDER BY step,retry", (r["id"],))]} for r in rows]

    def _save_diagnostic(self, record: dict[str, Any]) -> None:
        encoded = dumps(record)
        with self.db.tx() as cur:
            cur.execute("INSERT OR REPLACE INTO model_diagnostics(run_id,step,retry,created_at,record_json) VALUES (?,?,?,?,?)", (record["run_id"], record["step"], record["retry"], record["created_at"], encoded))
            cur.execute("DELETE FROM model_diagnostics WHERE run_id NOT IN (SELECT r.id FROM runs r WHERE EXISTS (SELECT 1 FROM model_diagnostics d WHERE d.run_id=r.id) ORDER BY r.created_at DESC,r.rowid DESC LIMIT 200)")
        log.info("model_diagnostics %s", encoded)

    def _save_raw_diagnostic(self, record: dict[str, Any]) -> None:
        values = {key: value for key, value in record.items() if key not in ("request_headers", "response_headers")}
        values["request_headers_json"] = dumps(record["request_headers"])
        values["response_headers_json"] = dumps(record["response_headers"])
        with self.db.tx() as cur:
            cur.execute("INSERT OR REPLACE INTO model_raw(run_id,step,retry,created_at,method,url,request_headers_json,request_body,response_status,response_headers_json,response_text) VALUES (:run_id,:step,:retry,:created_at,:method,:url,:request_headers_json,:request_body,:response_status,:response_headers_json,:response_text)", values)
            cur.execute("""DELETE FROM model_raw WHERE run_id NOT IN (
                SELECT r.id FROM runs r WHERE coalesce(r.client_ref,r.id) IN (
                    SELECT coalesce(r2.client_ref,r2.id) FROM runs r2
                    JOIN model_raw d ON d.run_id=r2.id
                    GROUP BY coalesce(r2.client_ref,r2.id)
                    ORDER BY max(r2.created_at) DESC, max(r2.rowid) DESC LIMIT 100
                ))""")

    def raw_diagnostics(self, client_refs: list[str]) -> list[dict[str, Any]]:
        if not client_refs:
            return []
        marks = ",".join("?" for _ in client_refs)
        runs = self.db.query(f"SELECT r.id,r.client_ref FROM runs r WHERE coalesce(r.client_ref,r.id) IN ({marks}) AND EXISTS (SELECT 1 FROM model_raw d WHERE d.run_id=r.id) ORDER BY r.created_at,r.rowid", tuple(client_refs))
        return [{"client_ref": r["client_ref"] or r["id"], "run_id": r["id"], "steps": [
            {"step": d["step"], "retry": d["retry"], "created_at": d["created_at"],
             "response_status": d["response_status"], "request_bytes": len(d["request_body"]),
             "response_chars": len(d["response_text"])}
            for d in self.db.query("SELECT * FROM model_raw WHERE run_id=? ORDER BY step,retry", (r["id"],))
        ]} for r in runs]

    def raw_diagnostic(self, run_id: str, step: int, retry: int) -> dict[str, Any]:
        row = self.db.one("SELECT * FROM model_raw WHERE run_id=? AND step=? AND retry=?", (run_id, step, retry))
        if row is None:
            raise NotFound("原始模型记录不存在或已过期")
        return dict(row)

    def delete_raw_diagnostics(self, client_refs: list[str]) -> dict[str, int]:
        if not client_refs:
            return {"deleted": 0}
        marks = ",".join("?" for _ in client_refs)
        deleted = self.db.execute(f"DELETE FROM model_raw WHERE run_id IN (SELECT id FROM runs WHERE coalesce(client_ref,id) IN ({marks}))", tuple(client_refs))
        return {"deleted": deleted}

    def capacity(self) -> dict[str, Any]:
        items = []
        for rid in self._running_ids():
            row = self.db.one("SELECT client_ref, started_at FROM runs WHERE id = ?", (rid,))
            if row:
                items.append({"run_id": rid, "client_ref": row["client_ref"], "started_at": row["started_at"]})
        return {"limit": self.settings.max_concurrent_runs, "running": len(items), "items": items}

    def active_source_ids(self) -> set[str]:
        """执行中的 run 引用的数据源（删除数据源前的检查）。"""
        out: set[str] = self.exports.active_source_ids()
        for runner, scope, _ in getattr(self, "_result_saves", {}).values():
            out.update(source.id for source in scope.sources)
        for runner, scope, _ in getattr(self, "_auxiliary", {}).values():
            out.update(source.id for source in scope.sources)
        for rid in self._running_ids():
            row = self.db.one("SELECT scope_json FROM runs WHERE id = ?", (rid,))
            if row:
                out.update(loads(row["scope_json"], {}).get("source_ids", []))
        return out

    async def cancel_source(self, source_id: str, *, force: bool = False, timeout: float = 15.0) -> dict[str, Any]:
        """Drain work belonging to a single physical version."""
        deadline = asyncio.get_running_loop().time() + timeout
        with self._lock:
            active = list(self._tasks)
            auxiliary = [rid for rid, (_, scope, _) in self._auxiliary.items()
                         if any(src.id == source_id for src in scope.sources)]
            saves = [rid for rid, (_, scope, _) in self._result_saves.items()
                     if any(src.id == source_id for src in scope.sources)]
        foreground = []
        for rid in active:
            row = self.db.one("SELECT scope_json FROM runs WHERE id=?", (rid,))
            if row and source_id in loads(row["scope_json"], {}).get("source_ids", []):
                foreground.append(rid)
        export_active = source_id in self.exports.active_source_ids()
        if not force and (foreground or export_active):
            raise Conflict("数据源正在使用中", code="source_in_use",
                           detail={"active_asks": len(foreground) + int(export_active)})

        # The normal cancellation path releases suspended scopes or transfers
        # their outstanding cursor work to _result_saves before returning.
        for rid, (_, scope, _) in list(self._suspended.items()):
            if any(src.id == source_id for src in scope.sources):
                self.cancel(rid)
                if rid in self._result_saves and rid not in saves:
                    saves.append(rid)
        with self._lock:
            for registry, ids in ((self._auxiliary, auxiliary), (self._result_saves, saves)):
                for rid in ids:
                    item = registry.get(rid)
                    if item:
                        self._cancel.add(rid)
                        for src in item[1].sources:
                            if src.id == source_id:
                                src.cancel_sql()
                        item[2].cancel()

        # Force is intentionally scoped to foreground runs which reference
        # this source.  ExportService owns its own worker cancellation.
        with self._lock:
            executions = {rid: self._tasks.get(rid) for rid in foreground}
        if force:
            for rid in foreground:
                self.cancel(rid)
            try:
                await self.exports.cancel_source(source_id, timeout=max(0.0, deadline - asyncio.get_running_loop().time()))
            except TimeoutError as exc:
                raise Conflict("取消数据源导出超时", code="source_cancel_timeout") from exc

        async def wait_tasks(ids: list[str], *, include_aux: bool = False) -> None:
            pending = []
            with self._lock:
                for rid in ids:
                    item = (getattr(self, "_auxiliary", {}) if include_aux else getattr(self, "_result_saves", {})).get(rid)
                    task = item[2] if item is not None else self._tasks.get(rid)
                    if task is None:
                        continue
                    if isinstance(task, asyncio.Future):
                        pending.append(task)
                    else:
                        pending.append(asyncio.wrap_future(task))
            if not pending:
                return
            remaining = max(0.0, deadline - asyncio.get_running_loop().time())
            if remaining <= 0:
                raise asyncio.TimeoutError
            await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), remaining)

        try:
            await wait_tasks(auxiliary, include_aux=True)
            if force:
                for task in executions.values():
                    if task is not None:
                        future = task if isinstance(task, asyncio.Future) else asyncio.wrap_future(task)
                        remaining = max(0.0, deadline - asyncio.get_running_loop().time())
                        await asyncio.wait_for(asyncio.gather(future, return_exceptions=True), remaining)
            # Both owners may transfer a cursor to a new save task as they exit.
            # Do not cancel an existing save twice while its finally block drains.
            with self._lock:
                handed_off = {rid: self._result_saves[rid] for rid in (*auxiliary, *foreground)
                              if rid in self._result_saves and rid not in saves}
            for rid, (_, scope, task) in handed_off.items():
                for src in scope.sources:
                    if src.id == source_id:
                        src.cancel_sql()
                task.cancel()
                saves.append(rid)
            await wait_tasks(saves)
        except asyncio.TimeoutError as exc:
            raise Conflict("取消数据源任务超时", code="source_cancel_timeout") from exc
        return {"source_id": source_id, "cancelled_runs": len(auxiliary) + len(saves) + (len(foreground) if force else 0)}

    # ---------- 创建 ----------
    def create(self, body: dict[str, Any]) -> dict[str, Any]:
        key = body.get("request_key")
        if not key:
            return self._create(body)
        client_ref = body.get("client_ref")
        if not client_ref:
            raise ValidationError("request_key 需要 client_ref")
        # The web recalculates access before every attempt. Never return the
        # earlier run id to a retry with a different owner or permission scope.
        fields = ("project_id", "source_ids", "allow_cross_project_sources", "owner_key", "conversation_key", "table_policy", "collection_policy",
                  "resume_run_id", "restart_interrupted", "answer", "chat_model_id", "mode", "document_bindings", "run_rules", "run_descriptions", "description_revisions",
                  "run_synonyms", "run_examples", "synonym_revisions", "example_revisions", "session_key")
        identity = {field: body[field] for field in fields if body.get(field) is not None}
        with self._creation_lock:
            existing = self.db.one("SELECT id, scope_json FROM runs WHERE client_ref=? AND json_extract(scope_json,'$.request_key')=?", (client_ref, key))
            if existing:
                if loads(existing["scope_json"], {}).get("request_identity") != identity:
                    raise Conflict("重复提交的查询范围或续跑参数已变化", code="run_request_changed")
                return {"run_id": existing["id"]}
            return self._create(body, identity)

    def _create(self, body: dict[str, Any], request_identity: dict[str, Any] | None = None,
                allow_cross_project_sources: bool = False) -> dict[str, Any]:
        if body.get("resume_run_id"):
            return self._resume(body, request_identity)
        question = str(body.get("question") or "")
        from ..documents.pasted import pasted_blocks, text_characters
        attachments = pasted_blocks(body.get("pasted_blocks"), settings=getattr(self, 'settings', None), owner=owner_key(body.get("owner_key")))
        if not question.strip() and not any(block["text"].strip() or block.get('file_id') for block in attachments):
            raise ValidationError("question 不能为空")
        if text_characters(question) > 4000:
            raise ValidationError("输入文字最多 4000 字，请删减后发送")
        project_id = str(body.get("project_id") or "")
        self.catalog.get_project(project_id)
        mode = body.get("mode")
        if mode not in (None, "tables", "documents", "mixed"):
            raise ValidationError("mode 必须是 tables、documents 或 mixed")
        source_ids = body.get("source_ids", "all")
        allow_cross_project = bool(body.get("allow_cross_project_sources", False)) or allow_cross_project_sources
        source_records = self.catalog.list_sources(project_id)
        queryable = {s["id"] for s in source_records if s["queryable"]}
        if mode == "documents":
            if source_ids != []:
                raise Unprocessable("documents 模式不能请求 SQL 数据源", code="source_not_ready")
            chosen = []
            bindings = body.get("document_bindings") or []
            if not isinstance(bindings, list) or not bindings:
                raise Unprocessable("documents 模式需要至少一个文档绑定", code="no_documents")
        elif source_ids == "all" or source_ids is None:
            chosen = sorted(queryable)
        else:
            if not isinstance(source_ids, list) or not source_ids:
                raise ValidationError("source_ids 必须是非空列表或 \"all\"")
            chosen = list(dict.fromkeys(str(s) for s in source_ids))
            if allow_cross_project:
                resolved = []
                for sid in chosen:
                    try:
                        record = self.catalog.get_source(sid)
                    except NotFound as exc:
                        raise Unprocessable(f"数据源不可用：{sid}", code="source_not_ready") from exc
                    if not record.get("queryable"):
                        raise Unprocessable(f"数据源不可用：{sid}", code="source_not_ready")
                    resolved.append(record)
                source_records = list({row["id"]: row for row in [*source_records, *resolved]}.values())
                queryable.update(row["id"] for row in resolved)
            missing = [s for s in chosen if s not in queryable]
            if missing:
                raise Unprocessable(f"数据源不可用（不存在、不属于该项目或知识库需要重建）：{', '.join(missing)}", code="source_not_ready")
        if not chosen and mode != "documents":
            raise Unprocessable("项目内没有可查询的数据源", code="no_sources")
        model = self.models.get_chat(body["chat_model_id"]) if body.get("chat_model_id") else self.models.default_chat()
        if model is None:
            raise Unprocessable("尚未配置对话模型", code="chat_model_missing")
        # sql：那一轮提交的最终 SQL（web 从回答里取），供追问沿用；不进对话消息，由 context.earlier_queries 列进系统上下文
        history = [{"role": h.get("role"), "content": str(h.get("content") or ""),
                    **({"pasted_blocks": pasted_blocks(h.get("pasted_blocks"), settings=getattr(self, 'settings', None), owner=owner_key(body.get("owner_key")))} if h.get("role") == "user" and h.get("pasted_blocks") else {}),
                    **({"sql": str(h["sql"])} if h.get("sql") else {})}
                   for h in (body.get("history") or []) if h.get("role") in ("user", "assistant")]
        policy = parse_policies(body.get("table_policy"))
        # 追问 / 图表开关由 web 按问答体验配置与用户可见范围解析后传入；缺省开启，旧调用方行为不变
        followups = _coerce_flag(body.get("followups"))
        chart = _coerce_flag(body.get("chart"))
        owner = owner_key(body.get("owner_key"))
        conversation_key = str(body.get("conversation_key") or "").strip()
        previous_run_ids = body.get("previous_run_ids") or []
        if not isinstance(previous_run_ids, list) or any(not isinstance(rid, str) or not rid for rid in previous_run_ids):
            raise ValidationError("previous_run_ids 必须是 run ID 列表")
        if previous_run_ids and (not owner or not conversation_key):
            raise ValidationError("引用历史结果需要用户和会话身份", code="history_result_forbidden")
        run = self._start(project_id=project_id, scope=chosen, chat_model_id=model.id, question=question, history=history, client_ref=body.get("client_ref"), parent=None, resume_answer=None, table_policy=policy, followups=followups, chart=chart, owner=owner,
                          proposals=_coerce_flag(body.get("rule_proposals")), diagnostics=_coerce_flag(body.get("diagnostics", False)),
                          conversation_key=conversation_key, previous_run_ids=previous_run_ids,
                          collection_policy=body.get("collection_policy"), pasted_blocks=attachments,
                          request_key=body.get("request_key"), request_identity=request_identity,
                          mode=mode or ("tables" if not body.get("document_bindings") else "mixed"),
                          document_bindings=body.get("document_bindings") or [], run_rules=body.get("run_rules") or [],
                          run_descriptions=body.get("run_descriptions") or [],
                          description_revisions=body.get("description_revisions") or {},
                          run_synonyms=body.get("run_synonyms") or [], run_examples=body.get("run_examples") or [],
                          synonym_revisions=body.get("synonym_revisions") or {}, example_revisions=body.get("example_revisions") or {},
                          session_key=body.get("session_key"))
        try:
            from .diagnosis_context import record_source_context
            record_source_context(self.db, run["run_id"], [source for source in source_records if source["id"] in chosen], policy)
        except Exception as exc:
            # Observation failure cannot alter/suspend the original answer.
            log.warning("Diagnosis source snapshot missing for %s: %s", run["run_id"], type(exc).__name__)
        return run

    def _resume(self, body: dict[str, Any], request_identity: dict[str, Any] | None = None) -> dict[str, Any]:
        parent_id = str(body["resume_run_id"])
        restarted = body.get("restart_interrupted", False)
        if restarted:
            interrupted = self.db.one("SELECT parent_run_id,client_ref,status,error FROM runs WHERE id=?", (parent_id,))
            if (not interrupted or not body.get("request_key") or not body.get("client_ref") or interrupted["client_ref"] != body["client_ref"]
                    or not interrupted["parent_run_id"] or interrupted["status"] != "failed"
                    or loads(interrupted["error"], {}) != ENGINE_RESTARTED):
                raise Conflict("该查询没有可重跑的中断记录", code="run_not_interrupted")
            parent_id = interrupted["parent_run_id"]
        parent = self.db.one("SELECT * FROM runs WHERE id = ?", (parent_id,))
        if parent is None:
            raise NotFound("要续跑的 run 不存在")
        if parent["status"] != "suspended" and not (restarted and parent["status"] == "resumed"):
            raise Conflict("只有等待用户确认（suspended）的 run 可以续跑", code="not_suspended")
        if not parent["transcript_json"]:
            raise Gone("上下文已过期，请重新提问", code="resume_expired")
        answer = body.get("answer") or {}
        if not (answer.get("choice") or answer.get("text")):
            raise ValidationError("answer 需要 choice 或 text")
        choice = asked_choice(loads(parent["clarification_json"], {}), answer.get("choice"))
        model_id = body.get("chat_model_id") or parent["chat_model_id"]
        self.models.get_chat(model_id)
        parent_scope = loads(parent["scope_json"], {})
        # A suspended run is bound to the opaque host session and document
        # snapshot that created it.  Requiring equality here prevents a run id
        # copied between sessions from exposing a previous transcript.
        stored_session = parent_scope.get("session_key")
        requested_session = body.get("session_key")
        if stored_session != requested_session and (stored_session is not None or requested_session is not None):
            raise Conflict("该 run 不属于当前会话", code="snapshot_changed")
        if body.get("mode") and body["mode"] != parent_scope.get("mode"):
            raise Conflict("运行模式已变化", code="snapshot_changed")
        if "source_ids" in body and body["source_ids"] != parent_scope["source_ids"]:
            raise Conflict("数据源已变化", code="snapshot_changed")
        requested_bindings = body.get("document_bindings")
        if requested_bindings is not None and self._admit_document_bindings(requested_bindings) != parent_scope.get("document_bindings", []):
            raise Conflict("文档范围已变化，不能续跑", code="snapshot_changed")
        requested_rules = body.get("run_rules")
        if requested_rules is not None and self._bounded_rules(requested_rules) != parent_scope.get("run_rules", []):
            raise Conflict("运行规则已变化，不能续跑", code="snapshot_changed")
        requested_descriptions = body.get("run_descriptions")
        if requested_descriptions is not None and self._bounded_descriptions(requested_descriptions) != parent_scope.get("run_descriptions", []):
            raise Conflict("运行描述已变化，不能续跑", code="snapshot_changed")
        requested_desc_rev = body.get("description_revisions")
        if requested_desc_rev is not None and requested_desc_rev != parent_scope.get("description_revisions", {}):
            raise Conflict("描述版本已变化，不能续跑", code="snapshot_changed")
        requested_synonyms = body.get("run_synonyms")
        if requested_synonyms is not None and self._bounded_synonyms(requested_synonyms) != parent_scope.get("run_synonyms", []):
            raise Conflict("同义词范围已变化，不能续跑", code="snapshot_changed")
        requested_examples = body.get("run_examples")
        if requested_examples is not None and self._bounded_examples(requested_examples) != parent_scope.get("run_examples", []):
            raise Conflict("示例范围已变化，不能续跑", code="snapshot_changed")
        requested_syn_rev = body.get("synonym_revisions")
        if requested_syn_rev is not None and requested_syn_rev != parent_scope.get("synonym_revisions", {}):
            raise Conflict("同义词版本已变化，不能续跑", code="snapshot_changed")
        requested_ex_rev = body.get("example_revisions")
        if requested_ex_rev is not None and requested_ex_rev != parent_scope.get("example_revisions", {}):
            raise Conflict("示例版本已变化，不能续跑", code="snapshot_changed")
        snapshot = parent_scope.get("run_snapshot") or self._run_snapshot(
            mode=parent_scope.get("mode", "tables"), scope=parent_scope.get("source_ids", []),
            pinned=loads(parent["knowledge_json"], None),
            bindings=parent_scope.get("document_bindings", []), rules=parent_scope.get("run_rules", []),
            session_key=stored_session, descriptions=parent_scope.get("run_descriptions", []),
            description_revisions=parent_scope.get("description_revisions", {}),
            synonyms=parent_scope.get("run_synonyms", []), examples=parent_scope.get("run_examples", []),
            synonym_revisions=parent_scope.get("synonym_revisions", {}), example_revisions=parent_scope.get("example_revisions", {}))
        if not self._live_snapshot_matches(snapshot, mode=parent_scope.get("mode", "tables"),
                                           scope=parent_scope.get("source_ids", []),
                                           bindings=parent_scope.get("document_bindings", []),
                                           rules=parent_scope.get("run_rules", []),
                                           session_key=stored_session,
                                           descriptions=parent_scope.get("run_descriptions", []),
                                           description_revisions=parent_scope.get("description_revisions", {}),
                                           synonyms=parent_scope.get("run_synonyms", []), examples=parent_scope.get("run_examples", []),
                                           synonym_revisions=parent_scope.get("synonym_revisions", {}), example_revisions=parent_scope.get("example_revisions", {})):
            raise Conflict("文档或规则范围已变化，不能续跑", code="snapshot_changed")
        # 续跑带来的策略覆盖父 run 的（权限可能在等待期间变了）；缺省沿用父 run 的
        policy = parse_policies(body["table_policy"]) if "table_policy" in body and body["table_policy"] is not None else parse_policies(parent_scope.get("table_policy"))
        run = self._start(
            project_id=parent["project_id"], scope=parent_scope["source_ids"], chat_model_id=model_id,
            question=parent["question"], history=loads(parent["history_json"], []), client_ref=body.get("client_ref") or parent["client_ref"],
            parent=parent_id, resume_answer={"choice": choice, "text": answer.get("text")}, table_policy=policy,
            followups=_coerce_flag(parent_scope.get("followups")),
            chart=_coerce_flag(parent_scope.get("chart")),
            # 优先沿用父 run 的知识库；旧版本已回收时由 _open_scope 改用活动版本并通知用户
            pinned=loads(parent["knowledge_json"], None),
            owner=owner_key(parent_scope.get("owner")),
            proposals=_coerce_flag(parent_scope.get("rule_proposals")),
            diagnostics=_coerce_flag(parent_scope.get("diagnostics", False)),
            conversation_key=parent_scope.get("conversation_key", ""),
            previous_run_ids=parent_scope.get("previous_run_ids", []),
            collection_policy=body.get("collection_policy") if body.get("collection_policy") is not None else parent_scope.get("collection_policy"),
            pasted_blocks=parent_scope.get("pasted_blocks", []),
            request_key=body.get("request_key"), request_identity=request_identity,
            mode=parent_scope.get("mode", "tables"), document_bindings=parent_scope.get("document_bindings", []),
            run_rules=parent_scope.get("run_rules", []), session_key=stored_session,
            run_descriptions=parent_scope.get("run_descriptions", []),
            description_revisions=parent_scope.get("description_revisions", {}),
            run_synonyms=parent_scope.get("run_synonyms", []), run_examples=parent_scope.get("run_examples", []),
            synonym_revisions=parent_scope.get("synonym_revisions", {}), example_revisions=parent_scope.get("example_revisions", {}),
        )
        self.db.execute("UPDATE runs SET status = 'resumed', finished_at = COALESCE(finished_at, ?) WHERE id = ?", (now_iso(), parent_id))
        return run

    def _start(self, *, project_id: str, scope: list[str], chat_model_id: str, question: str, history: list, client_ref: str | None, parent: str | None, resume_answer: dict | None, table_policy: dict[str, TablePolicy] | None = None, followups: bool = True, chart: bool = True, pinned: dict[str, int] | None = None, owner: str = "", proposals: bool = True, diagnostics: bool = False, conversation_key: str = "", previous_run_ids: list[str] | None = None, collection_policy: dict[str, Any] | None = None, pasted_blocks: list[dict[str, str]] | None = None, request_key: str | None = None, request_identity: dict[str, Any] | None = None, mode: str = "tables", document_bindings: list[dict[str, Any]] | None = None, run_rules: list[dict[str, Any]] | None = None, run_descriptions: list[dict[str, Any]] | None = None, description_revisions: dict[str, Any] | None = None, run_synonyms: list[dict[str, Any]] | None = None, run_examples: list[dict[str, Any]] | None = None, synonym_revisions: dict[str, Any] | None = None, example_revisions: dict[str, Any] | None = None, session_key: str | None = None) -> dict[str, Any]:
        with self._lock:
            running = sum(1 for t in self._tasks.values() if not t.done()) + self._starting_runs
            if running >= self.settings.max_concurrent_runs:
                raise CapacityExceeded(f"引擎已达到并发上限 {self.settings.max_concurrent_runs}")
            self._starting_runs += 1
        try:
            # A checkpoint may hold Database._lock. Do not retain the run
            # bookkeeping lock while this worker waits for that transaction.
            run_id = new_id()
            now = now_iso()
            mode = mode if mode in ("tables", "documents", "mixed") else "tables"
            document_bindings = self._admit_document_bindings(document_bindings or [])
            if mode == "documents":
                if scope or not document_bindings or not self.document_service.bind(
                        Scope([]), document_bindings=document_bindings, mode=mode).has_documents:
                    raise Unprocessable("没有可访问的文档", code="no_documents")
            run_rules = self._bounded_rules(run_rules)
            run_descriptions = self._bounded_descriptions(run_descriptions)
            run_synonyms = self._bounded_synonyms(run_synonyms)
            run_examples = self._bounded_examples(run_examples)
            run_snapshot = self._run_snapshot(mode=mode, scope=scope, pinned=pinned,
                                              bindings=document_bindings, rules=run_rules,
                                              session_key=session_key, descriptions=run_descriptions,
                                              description_revisions=description_revisions,
                                              synonyms=run_synonyms, examples=run_examples,
                                              synonym_revisions=synonym_revisions, example_revisions=example_revisions)
            scope_json: dict[str, Any] = {"source_ids": scope, "followups": followups, "chart": chart, "diagnostics": diagnostics,
                                         "mode": mode, "document_bindings": document_bindings,
                                         "run_rules": run_rules,
                                         "run_descriptions": run_descriptions,
                                         "description_revisions": dict(description_revisions or {}),
                                         "run_synonyms": run_synonyms,
                                         "run_examples": run_examples,
                                         "synonym_revisions": dict(synonym_revisions or {}),
                                         "example_revisions": dict(example_revisions or {}),
                                         "run_snapshot": run_snapshot,
                                         **({"session_key": session_key} if session_key else {})}
            if request_key:
                scope_json.update(request_key=request_key, request_identity=request_identity)
            if pasted_blocks:
                scope_json["pasted_blocks"] = pasted_blocks
            if conversation_key:
                scope_json["conversation_key"] = conversation_key
            if previous_run_ids:
                scope_json["previous_run_ids"] = list(dict.fromkeys(previous_run_ids))
            # Clarification generations share one result namespace. A new
            # follow-up run gets its own, even for the same owner and sources.
            parent_scope = self.db.one("SELECT scope_json FROM runs WHERE id=?", (parent,)) if parent else None
            prior_scope = loads(parent_scope["scope_json"], {}) if parent_scope else {}
            scope_json["tool_result_run_id"] = prior_scope.get("tool_result_run_id") or parent or run_id
            if parent and collection_policy != prior_scope.get("collection_policy"):
                scope_json["tool_result_run_id"] = run_id
            if owner:
                scope_json["owner"] = owner
            if not proposals:
                scope_json["rule_proposals"] = False
            if table_policy is not None:
                scope_json["table_policy"] = {sid: {"mode": p.mode, "allow": list(p.allow), "deny": list(p.deny)} for sid, p in table_policy.items()}
            if collection_policy is not None:
                scope_json["collection_policy"] = collection_policy
            self.db.execute(
                "INSERT INTO runs(id, project_id, scope_json, chat_model_id, question, history_json, status, created_at, started_at, parent_run_id, client_ref, prompt_version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, project_id, dumps(scope_json), chat_model_id, question, dumps(history), "running", now, now, parent, client_ref, PROMPT_VERSION),
            )
            with self._lock:
                loop = self._loop or asyncio.get_running_loop()
                coro = self._execute(run_id, scope, chat_model_id, question, history, parent, resume_answer, table_policy, followups, pinned, chart, owner, proposals, diagnostics, mode=mode, document_bindings=document_bindings, run_rules=run_rules, run_descriptions=run_descriptions, description_revisions=description_revisions, run_synonyms=run_synonyms, run_examples=run_examples, synonym_revisions=synonym_revisions, example_revisions=example_revisions)
                try:
                    asyncio.get_running_loop()
                    task = loop.create_task(coro)
                except RuntimeError:
                    task = asyncio.run_coroutine_threadsafe(coro, loop)  # type: ignore[assignment]
                self._tasks[run_id] = task
        finally:
            with self._lock:
                self._starting_runs -= 1
        return {"run_id": run_id}

    def _history_runs(self, run_ids: list[str], project_id: str, owner: str, conversation_key: str, *, unavailable: list | None = None) -> list[dict]:
        """Resolve explicit references; client_ref and history prose confer no access."""
        if not isinstance(run_ids, list) or any(not isinstance(rid, str) or not rid for rid in run_ids):
            raise ValidationError("previous_run_ids 必须是 run ID 列表")
        if run_ids and (not owner or not conversation_key):
            raise ValidationError("引用历史结果需要用户和会话身份", code="history_result_forbidden")
        cutoff = (datetime.now(UTC) - timedelta(days=self.settings.run_retention_days)).isoformat()
        rows = []
        for rid in dict.fromkeys(run_ids):
            row = self.db.one("SELECT * FROM runs WHERE id=?", (rid,))
            saved = loads(row["scope_json"], {}) if row else {}
            # Pre-upgrade runs have no trustworthy conversation identity. They
            # never gain access through matching owner/client_ref/history text.
            if row is not None and row["project_id"] == project_id and saved.get("owner") == owner and not saved.get("conversation_key"):
                if unavailable is not None:
                    unavailable.append("Earlier saved results are unavailable; ask for a new query if needed.")
                continue
            if (row is None or row["project_id"] != project_id or saved.get("owner") != owner
                    or saved.get("conversation_key") != conversation_key
                    or row["status"] not in ("done", "failed", "cancelled")):
                raise ValidationError("历史结果不属于当前用户、项目和会话", code="history_result_forbidden")
            if row["created_at"] < cutoff:
                if unavailable is not None:
                    unavailable.append("Earlier saved results are unavailable; ask for a new query if needed.")
                continue
            rows.append(row)
        return rows

    def cancel(self, run_id: str) -> dict[str, Any]:
        row = self.db.one("SELECT status FROM runs WHERE id = ?", (run_id,))
        if row is None:
            raise NotFound("run 不存在")
        self.exports.cancel_run(run_id)
        with self._lock:
            auxiliary = getattr(self, "_auxiliary", {}).get(run_id)
            if auxiliary is not None:
                self._cancel.add(run_id)
            held = self._suspended.get(run_id)
            saving = self._result_saves.get(run_id)
            scope = self._active_scopes.get(run_id) or (held[1] if held else saving[1] if saving else None)
        if scope is not None:
            for source in scope.sources:
                source.cancel_sql()
        if auxiliary is not None:
            # Keep the already-delivered answer. The owner drains active model
            # streams, skips further calls and settles its pending marker.
            return {"status": "done", "auxiliary_pending": True}
        if row["status"] == "running":
            with self._lock:
                self._cancel.add(run_id)
                task = self._tasks.get(run_id)
            # 不等这一步自己走到检查点：模型可能半分钟不出字，一条 SQL 可能跑两分钟
            if isinstance(task, asyncio.Task):
                task.get_loop().call_soon_threadsafe(task.cancel)
            elif task is not None:
                task.cancel()
            return {"status": "cancelling"}
        if row["status"] == "suspended":
            held = self._take_suspended(run_id)
            if held is not None:
                runner, scope, _ = held
                if runner._sql_background or runner.threads.has_pending:
                    loop = self._loop
                    try:
                        current = asyncio.get_running_loop()
                    except RuntimeError:
                        current = None
                    loop = loop or current
                    if current is loop:
                        self._retain_result_saves(run_id, runner, scope)
                    else:
                        loop.call_soon_threadsafe(self._retain_result_saves, run_id, runner, scope)
                else:
                    runner.close()
                    scope.dispose()
            self.db.execute("UPDATE runs SET status = 'cancelled', finished_at = ?, transcript_json = NULL WHERE id = ?", (now_iso(), run_id))
            self.events.append(run_id, "cancelled", {})
            return {"status": "cancelled"}
        return {"status": row["status"]}

    async def cancel_project(self, project_id: str, source_ids: list[str] | None = None,
                             timeout: float = 15.0) -> dict[str, Any]:
        """Cancel every live run owned by a project before durable purge.

        Source-scoped historical runs are included because retired sources may
        no longer be linked to the project row.  Cancellation is cooperative
        for model wording and cursor-save tasks, with a bounded wait so purge
        admission can never hang indefinitely.
        """
        source_set = {str(s) for s in (source_ids or ()) if s}
        rows = self.db.query("SELECT id, project_id, scope_json FROM runs WHERE project_id = ?", (project_id,))
        run_ids = {row["id"] for row in rows}
        if source_set:
            for row in self.db.query("SELECT id, scope_json FROM runs"):
                try:
                    scope = loads(row["scope_json"], {}) or {}
                except (TypeError, ValueError):
                    scope = {}
                if source_set.intersection(str(s) for s in (scope.get("source_ids") or ())):
                    run_ids.add(row["id"])
        for run_id in run_ids:
            try:
                self.cancel(run_id)
            except NotFound:
                pass
        # Optional wording and result-save owners deliberately outlive a
        # foreground answer during normal operation.  A project purge has a
        # stronger ownership boundary, so request cancellation of those
        # private tasks as well. Their ``finally`` blocks still close scopes
        # and settle storage through the existing shielded cleanup path.
        with self._lock:
            owned_tasks = [
                value[2] for rid, value in getattr(self, "_auxiliary", {}).items()
                if rid in run_ids
            ] + [
                value[2] for rid, value in getattr(self, "_result_saves", {}).items()
                if rid in run_ids
            ]
        for task in owned_tasks:
            if isinstance(task, asyncio.Task) and not task.done():
                task.cancel()
        deadline = asyncio.get_running_loop().time() + max(0.0, timeout)
        while True:
            with self._lock:
                active = set(self._tasks) | set(getattr(self, "_auxiliary", {})) | set(getattr(self, "_result_saves", {}))
            active.update(getattr(self, "_suspended", {}))
            pending = active.intersection(run_ids)
            if not pending:
                break
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break
            await asyncio.sleep(min(.05, remaining))
        return {"run_ids": sorted(run_ids), "pending": sorted(pending)}

    # ---------- 执行 ----------
    def _hold_suspended(self, run_id: str, runner: ToolRunner, scope: Scope, policy) -> None:
        self._suspended[run_id] = (runner, scope, policy)
        self._suspended_since[run_id] = time.monotonic()
        self._suspended_timers[run_id] = asyncio.get_running_loop().call_later(
            self.settings.suspended_idle_seconds, self._expire_suspended, run_id)

    def _take_suspended(self, run_id: str):
        held = self._suspended.pop(run_id, None)
        timer = getattr(self, "_suspended_timers", {}).pop(run_id, None)
        if timer is not None:
            timer.cancel()
        getattr(self, "_suspended_since", {}).pop(run_id, None)
        return held

    def _expire_suspended(self, run_id: str) -> None:
        held = self._take_suspended(run_id)
        if held is None:
            return
        runner, scope, _ = held
        async def release():
            # Cancellation may need driver/connection locks too.
            for source in scope.sources:
                await self._storage(source.cancel_sql)
            if runner._sql_background or runner.threads.has_pending:
                self._retain_result_saves(run_id, runner, scope)
                return
            try:
                await self._storage(runner.close)
            finally:
                await self._storage(scope.dispose)

        task = asyncio.create_task(release(), name="clarification-release-" + run_id)
        self._suspended_cleanup.add(task)
        task.add_done_callback(self._suspended_cleanup.discard)

    def _open_scope(self, scope_ids: list[str], expected_dimension: int | None, table_policy: dict[str, TablePolicy] | None = None, pinned: dict[str, int] | None = None, transcript: list[dict[str, Any]] | None = None, allow_empty: bool = False) -> Scope:
        """新提问固定活动版本；续跑优先沿用父版本，已回收时改用仍可查询的活动版本。"""
        from contextlib import ExitStack
        from ..sources.kinds import get as source_kind

        with ExitStack() as leases, ExitStack() as handles:
            sources: list[ScopedSource] = []
            for sid in scope_ids:
                src = self.catalog.get_source(sid)
                if not src["queryable"]:
                    raise Unprocessable(f"数据源「{src['name']}」的知识库需要管理员重建后才能查询", code="source_not_ready")
                version = (pinned or {}).get(sid) or src["active_version"]
                try:
                    ws, meta = self.workspaces.open(sid, version, expected_dimension=expected_dimension, lease=True)
                except NotFound as exc:
                    if not (pinned or {}).get(sid) or version == src["active_version"]:
                        raise Gone(f"数据源「{src['name']}」的知识库不可用，请重新提问", code="resume_expired") from exc
                    ws, meta = self.workspaces.open(sid, src["active_version"], expected_dimension=expected_dimension, lease=True)
                leases.callback(self.workspaces.release, sid, meta.version)
                spec = self.catalog.source_spec(sid)
                source = ScopedSource(id=sid, name=src["name"], kind=src["kind"], spec=spec, ws=ws, meta=meta, sql_timeout_s=self.settings.sql_timeout_s, database_max_connections=int(src.get("options", {}).get("database_max_concurrency") or 4), hive_query_pool=getattr(self.settings, "hive_query_pool", True), hive_query_pool_idle_s=getattr(self.settings, "hive_query_pool_idle_s", 300.0), link=self.catalog.link_observer(sid, "query"))
                handles.callback(source.dispose)
                sources.append(source)
            failed_sources = ToolRunner.connection_failure_sources(Scope(sources), transcript) if transcript else set()
            scoped: list[ScopedSource] = []
            for source in sources:
                sid, spec, meta = source.id, source.spec, source.meta
                mysql = source_kind(source.kind).sql.identifier_case == "mysql-server"
                if mysql and sid in failed_sources:
                    # A clarification belongs to the same failed answer. Keep
                    # its source addressable for the cached failure, with no SQL
                    # scope, before any instance observation. A published flag
                    # does not make retrying that failed connection safe.
                    source.permitted = set()
                    scoped.append(source)
                    continue
                # Preserve the raw grant until the actual instance rule is known.
                # Unknown/connection errors are instance errors, not empty grants.
                if mysql:
                    source.meta = self.catalog.source_instance_meta(sid, spec, meta, source=source)
                policy = (table_policy or {}).get(sid)
                if policy is not None:
                    permitted, denied = policy.resolve(source.meta)
                    source.permitted = permitted
                    source.denied.update(denied)
                    if not permitted:
                        source.dispose()
                        continue
                # MySQL must also intersect the current configured allowlist.
                # Other kinds retain the existing empty-SQL/document scope.
                if not mysql or source.allowed_tables:
                    scoped.append(source)
                else:
                    source.dispose()
            if not scoped and not allow_empty:
                raise Unprocessable("你在所选数据源里没有可查询的表", code="no_permitted_tables")
            handles.pop_all()  # The returned Scope now owns the retained handles.
            return Scope(scoped, workspace_leases=leases.pop_all())

    def _load_parent(self, parent: str) -> tuple[list[dict[str, Any]], dict[str, Frame], list[dict[str, Any]], dict[str, Any] | None]:
        """续跑：父 run 的 transcript、帧（编号延续）、工具台账与用量。"""
        prow = self.db.one("SELECT transcript_json, token_usage_json FROM runs WHERE id = ?", (parent,))
        transcript = loads(prow["transcript_json"]) if prow and prow["transcript_json"] else None
        if transcript is None:
            raise Gone("上下文已过期，请重新提问", code="resume_expired")
        frames = {
            fr["frame_id"]: Frame(fr["frame_id"], fr["source_id"], fr["sql"], loads(fr["columns_json"], []), loads(fr["rows_json"], []), fr["row_count"], bool(fr["truncated"]), fr["elapsed_ms"], **loads(fr["result_meta_json"], {}))
            for fr in self.db.query("SELECT * FROM frames WHERE run_id = ? ORDER BY frame_id", (parent,))
        }
        calls = [loads(ev["payload_json"], {}) for ev in self.db.query("SELECT payload_json FROM run_events WHERE run_id = ? AND type = 'tool.result' ORDER BY seq", (parent,))]
        return transcript, frames, calls, loads(prow["token_usage_json"])

    async def _storage(self, function, *args, **kwargs):
        from .event_delivery import finish_storage
        return await finish_storage(asyncio.create_task(run_in_pool("saves", function, *args, **kwargs)))

    def _question_snapshot(self, scope_ids, chat_model_id, pinned):
        # Keep BEGIN, all model/version reads and COMMIT on the same worker.
        with self.db.tx():
            active, embed_client = self.models.require_active_embedding_client()
            if pinned is None:
                pinned = {sid: row["active_version"] for sid in scope_ids
                          if (row := self.db.one("SELECT active_version FROM sources WHERE id=?", (sid,))) is not None}
        return active, embed_client, pinned, self.models.chat_client(chat_model_id), self.models.get_chat(chat_model_id).model

    async def _execute(self, run_id: str, scope_ids: list[str], chat_model_id: str, question: str, history: list, parent: str | None, resume_answer: dict | None, table_policy: dict[str, TablePolicy] | None = None, followups: bool = True, pinned: dict[str, int] | None = None, chart: bool = True, owner: str = "", proposals: bool = True, diagnostics: bool = False, *, mode: str = "tables", document_bindings: list[dict[str, Any]] | None = None, run_rules: list[dict[str, Any]] | None = None, run_descriptions: list[dict[str, Any]] | None = None, description_revisions: dict[str, Any] | None = None, run_synonyms: list[dict[str, Any]] | None = None, run_examples: list[dict[str, Any]] | None = None, synonym_revisions: dict[str, Any] | None = None, example_revisions: dict[str, Any] | None = None) -> None:
        # The Future returned by run_coroutine_threadsafe becomes cancelled
        # before coroutine cleanup finishes. Retain the actual task so a purge
        # can await SQL cursor and workspace disposal.
        with self._lock:
            if run_id in self._tasks:
                self._tasks[run_id] = asyncio.current_task()
        watch = Stopwatch()
        from .event_delivery import BufferedEventEmitter, PublicKnowledgeProvenance, event_buffer_bytes
        provenance = PublicKnowledgeProvenance(self.db)

        def annotate(event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
            if event_type == "fact.knowledge":
                return provenance.annotate(payload, knowledge)
            return payload

        delivery = BufferedEventEmitter(self.events, run_id, offload=True, annotate=annotate,
                                        buffer_bytes=event_buffer_bytes(getattr(self, "settings", None)))

        def emit(event_type, payload):
            delivery.emit(event_type, payload)

        emit.flush_async = delivery.flush_async
        emit.wait_capacity = delivery.wait_capacity

        scope: Scope | None = None
        runner: ToolRunner | None = None
        retained = False
        auxiliary_gate: asyncio.Event | None = None
        restored = False
        knowledge: dict[str, int] = {}
        emit("fact.recording", {"version": 1, "started": time.time()})
        # 失败、被停止时也要记下已经花掉的用量（循环每次累加都回报到这里）
        spent: dict[str, Any] = {"usage": None}

        def account_usage(usage) -> None:
            spent["usage"] = deepcopy(usage)
            if run_id in getattr(self, "_auxiliary", {}):
                # Optional calls can complete independently. Persist every
                # reported cumulative total before the remaining work finishes.
                delivery.defer(self._save_auxiliary_usage, run_id, deepcopy(usage))

        def spent_json() -> str | None:
            return dumps(spent["usage"]) if spent["usage"] else None

        async def keep_frames() -> None:
            """失败或停止时也把已经查出的结果存下来：过程面板里的查询结果还能打开。"""
            if runner is not None and runner.frames:
                try:
                    await runner.wait_frame_saves()
                except Exception:  # noqa: BLE001 —— 存帧失败不能盖掉真正的终态
                    log.exception("run %s 的结果帧没有存下来", run_id)

        try:
            # 在整体重建发布事务之外取一致的模型与活动版本快照；等待打开工作区时切换也不会混用新旧维度。
            active, embed_client, pinned, client, model_name = await self._storage(self._question_snapshot, scope_ids, chat_model_id, pinned)
            def model_fallback(payload: dict[str, Any]) -> None:
                nonlocal model_name
                previous_model = model_name
                model_name = client.spec.model
                event = {**payload, "from": payload["from_model_id"], "to": payload["to_model_id"], "served_model": model_name,
                         "from_served_model": previous_model, "to_served_model": model_name}
                emit("model.fallback", event)
                delivery.defer(self.db.execute, "UPDATE runs SET served_model=? WHERE id=?", (model_name, run_id))

            if hasattr(client, "set_on_fallback"):
                client.set_on_fallback(model_fallback)
            emit("started", {"served_model": model_name, "parent_run_id": parent, "answer_draft_policy": True})
            transcript: list[dict[str, Any]] | None = None
            existing_frames: dict[str, Frame] = {}
            prior_calls: list[dict[str, Any]] = []
            prior_usage: dict[str, Any] | None = None
            if parent:
                transcript, existing_frames, prior_calls, prior_usage = await self._storage(self._load_parent, parent)
            if parent and time.monotonic() - self._suspended_since.get(parent, time.monotonic()) >= self.settings.suspended_idle_seconds:
                self._expire_suspended(parent)
            held = self._take_suspended(parent) if parent else None
            stored_run = await self._storage(self.db.one, "SELECT scope_json FROM runs WHERE id=?", (run_id,))
            stored_identity = loads(stored_run["scope_json"], {}) if stored_run else {}
            held_snapshot_ok = await self._storage(self._live_snapshot_matches,
                stored_identity.get("run_snapshot", {}), mode=mode, scope=scope_ids,
                bindings=document_bindings or [], rules=run_rules or [],
                session_key=stored_identity.get("session_key"), descriptions=run_descriptions or [],
                description_revisions=description_revisions or {}, synonyms=run_synonyms or [],
                examples=run_examples or [], synonym_revisions=synonym_revisions or {},
                example_revisions=example_revisions or {})
            if not held_snapshot_ok:
                if held is not None:
                    await self._storage(held[0].close)
                    await self._storage(held[1].dispose)
                raise Conflict("数据范围已变化", code="snapshot_changed")
            if (held is not None and held[2] == table_policy and all(s.id in scope_ids for s in held[1].sources)
                    and held_snapshot_ok):
                runner, scope, _ = held
                restored = True
            else:
                if held is not None:
                    await self._storage(held[0].close)
                    await self._storage(held[1].dispose)
                open_args = (scope_ids, active.dimension, table_policy, pinned,
                             transcript if transcript else None, mode == "documents")
                opening = asyncio.create_task(run_in_pool("tools", self._open_scope, *open_args))
                try:
                    scope = await asyncio.shield(opening)
                except asyncio.CancelledError:
                    # 等打开线程交回租约；finally 在工具线程结束后统一释放。
                    from ..concurrency.pools import finish_pool_task
                    with suppress(BaseException):
                        await finish_pool_task(opening)
                    if opening.done() and not opening.cancelled():
                        with suppress(Exception):
                            scope = opening.result()
                    raise
            with self._lock:
                self._active_scopes[run_id] = scope
                cancelled = run_id in self._cancel
            if cancelled:
                for source in scope.sources:
                    await self._storage(source.cancel_sql)
                raise asyncio.CancelledError()
            # Host overlays are defense-in-depth filtered against the actual opened
            # scope. A caller may know an id but can never widen this visible table set.
            run_synonyms, run_examples = self._filter_run_knowledge(scope, run_synonyms, run_examples)
            # 这轮用的知识库版本落库：续跑据此钉版本；done 事件带上它，回答页据此标注
            knowledge = {s.id: s.meta.version for s in scope.sources}
            await self._storage(self.db.execute, "UPDATE runs SET knowledge_json = ? WHERE id = ?", (dumps(knowledge), run_id))
            changed = {sid: version for sid, version in knowledge.items() if sid in (pinned or {}) and pinned[sid] != version}
            if parent and changed:
                emit("knowledge.updated", {"message": "等待期间知识库已更新，已按新版本继续",
                                           "previous": {sid: pinned[sid] for sid in changed}, "current": changed})
            if parent:
                emit("user.answer", {**(resume_answer or {}), "parent_run_id": parent})
                parent_record = await self._storage(self.db.one, "SELECT scope_json FROM runs WHERE id=?", (parent,))
                this_record = await self._storage(self.db.one, "SELECT scope_json FROM runs WHERE id=?", (run_id,))
                previous_policy = loads(parent_record["scope_json"], {}).get("collection_policy")
                current_policy = loads(this_record["scope_json"], {}).get("collection_policy")
                if (current_policy != previous_policy or loads(parent_record["scope_json"], {}).get("run_snapshot")
                        != stored_identity.get("run_snapshot")):
                    # A new collection boundary must not replay old document text,
                    # citations, paged results or prose derived from that text.
                    transcript = [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "ask_user", "type": "function", "function": {"name": "ask_user", "arguments": "{}"}}]},
                    ]
                    history = [message for message in history if message.get("role") == "user"]
                    existing_frames = {}
                    prior_calls = []
                    if runner is not None:
                        await runner.threads.drain()
                        runner.close()
                        runner = None
                    restored = False
            if runner is None:
                run_scope = await self._storage(self.db.one, "SELECT scope_json FROM runs WHERE id=?", (run_id,))
                runner = ToolRunner(scope, question_embedding(embed_client, self.settings.query_embed_timeout_s), model_rows=self.settings.model_rows, frame_max_rows=self.settings.frame_max_rows, frame_max_bytes=self.settings.frame_max_bytes, existing_frames=existing_frames, owner=owner, proposals=proposals,
                                    catalog_column_characters=self.settings.catalog_column_characters,
                                    tool_result_directory=self.settings.data_dir / "tool-results",
                                    tool_result_run_id=loads(run_scope["scope_json"], {}).get("tool_result_run_id", run_id),
                                    python_workspace=InputAccessPythonWorkspace(self.settings.python_workspace_config),
                                    mode=mode, run_rules=run_rules or [], run_descriptions=run_descriptions or [],
                                    run_synonyms=run_synonyms or [], run_examples=run_examples or [])
            else:
                runner._embed = question_embedding(embed_client, self.settings.query_embed_timeout_s)
            # Clarification restoration and freshly opened runners use the
            # same host-selected mode/rule snapshot.
            runner.run_mode = mode
            runner.mode = mode
            runner.run_rules = list(run_rules or [])
            runner.run_descriptions = list(run_descriptions or [])
            runner.run_synonyms = list(run_synonyms or [])
            runner.run_examples = list(run_examples or [])
            runner.result_pages.pasted_file_settings = self.settings
            current_run = await self._storage(self.db.one, "SELECT project_id,scope_json FROM runs WHERE id=?", (run_id,))
            current_identity = loads(current_run["scope_json"], {})
            runner.result_pages.run_snapshot = current_identity.get("run_snapshot", {})
            document_service = getattr(self, "document_service", None)
            if document_service is not None:
                runner.documents = await runner.threads.run(document_service.bind, scope, current_identity.get("collection_policy"), question,
                                                             document_bindings=document_bindings or [], mode=mode)
                if document_bindings:
                    runner.result_pages.check_document_snapshot = runner.documents.check_snapshot
                if runner.documents.has_documents and parent and not restored:
                    visible_results = {message.get("tool_call_id"): message.get("content", "") for message in transcript or [] if message.get("role") == "tool"}
                    for call in prior_calls:
                        frame = existing_frames.get(call.get("frame_id"))
                        rendered = visible_results.get(call.get("call_id"))
                        if call.get("ok") and call.get("name") in {"run_sql", "run_sql_base", "submit_final_sql"} and frame is not None and rendered:
                            source = scope.resolve(frame.source_id)
                            runner.document_entities.remember(source, frame.sql, {"columns": frame.columns, "rows": frame.rows}, runner.model_rows, rendered=rendered)
            runner.historical_results = []
            runner.historical_results_unavailable = []
            for prior in await self._storage(self._history_runs, current_identity.get("previous_run_ids", []), current_run["project_id"], owner, current_identity.get("conversation_key", ""), unavailable=runner.historical_results_unavailable):
                prior_scope = loads(prior["scope_json"], {})
                current_snapshot = current_identity.get("run_snapshot", {})
                prior_snapshot = prior_scope.get("run_snapshot", {})
                snapshots_match = bool(current_snapshot and prior_snapshot and current_snapshot == prior_snapshot)
                if (sorted(prior_scope.get("source_ids", [])) != sorted(scope_ids)
                        or loads(prior["knowledge_json"], {}) != knowledge
                        or not snapshots_match):
                    runner.historical_results_unavailable.append("Earlier saved results are unavailable in the current data scope; query again if needed.")
                    continue
                namespace = prior_scope.get("tool_result_run_id") or prior["id"]
                # A clarification's original namespace must also remain retained.
                origin = await self._storage(self.db.one, "SELECT created_at FROM runs WHERE id=?", (namespace,))
                if origin is None or origin["created_at"] < (datetime.now(UTC) - timedelta(days=self.settings.run_retention_days)).isoformat():
                    runner.historical_results_unavailable.append("Earlier saved results are unavailable; ask for a new query if needed.")
                    continue
                for frame in await self._storage(self.db.query, "SELECT frame_id,sql,result_meta_json FROM frames WHERE run_id=? ORDER BY frame_id", (prior["id"],)):
                    result_id = loads(frame["result_meta_json"], {}).get("result_id")
                    if not result_id:
                        continue
                    try:
                        receipt = runner.result_pages.authorize_history(result_id, namespace)
                    except (PermissionError, LookupError, OSError, ValueError, sqlite3.Error):
                        runner.historical_results_unavailable.append("Earlier saved results are unavailable in the current data scope; query again if needed.")
                        continue
                    if receipt is None:
                        continue
                    runner.historical_results.append({"run_id": prior["id"], "frame_id": frame["frame_id"], "sql": frame["sql"], **receipt})
            async def start_export(source, frame_id, sql):
                # Bind the exact frame/snapshot before the independent export
                # worker selects saved-result reuse or the existing rerun path.
                await self._save_frame_async(run_id, runner.frames[frame_id])
                return await run_in_pool("saves", self.exports.start, run_id, frame_id, source, sql, owner=owner)
            runner.on_export = start_export
            runner.on_python_export = lambda frame_id, output: run_in_pool("saves", self.exports.save_python, run_id, frame_id, output)
            runner.on_frame = lambda frame: self._save_frame_async(run_id, frame)
            if existing_frames:
                await run_in_pool("saves", self._persist_frames, run_id, existing_frames)
            if parent and not restored:
                emit("warning", {"code": "tool_session_reset", "message": "原查询会话已不可用，旧例题/规则编号和临时表已失效；已通知模型重新检索并重建需要的临时表。"})
            runner.restore_connection_failures(transcript or [])
            runner.result_pages.restore(transcript or [])
            await delivery.flush_async()
            result = await run_loop(
                LoopInput(question=question, history=history, scope=scope, client=client, runner=runner, max_steps=self.settings.max_steps, transcript=transcript, resume_answer=resume_answer, prior_tool_calls=prior_calls, prior_usage=prior_usage, followups=followups, chart=chart, wording=self.settings.answer_wording,
                          followup_fill=self.settings.answer_followups,
                          answer_evidence_required=self.settings.answer_evidence_required,
                          number_feedback=self.settings.answer_number_feedback,
                          number_checker=self.settings.answer_number_checker,
                          model_context_window_tokens=self.settings.model_context_window_tokens,
                          model_output_reserve_tokens=self.settings.model_output_reserve_tokens,
                          diagnostics=diagnostics, run_id=run_id, on_diagnostic=(lambda record: delivery.defer(self._save_diagnostic, record)) if diagnostics else None,
                          on_raw_diagnostic=(lambda record: delivery.defer(self._save_raw_diagnostic, record)) if diagnostics else None,
                          session_restored=restored if parent else True,
                          pasted_blocks=current_identity.get("pasted_blocks", []), mode=mode,
                          on_usage=account_usage, defer_auxiliary=True),
                emit, lambda: run_id in self._cancel,
            )
            await delivery.flush_async()
            await runner.wait_frame_saves()
            model_name = getattr(getattr(client, "spec", None), "model", model_name)
            elapsed = watch.ms
            usage_json = dumps(result.usage) if result.usage else None  # 端点没报告用量 → NULL，与「真的是 0」区分
            if result.status == "done" and result.answer is not None:
                frames_meta = [{"frame_id": f.frame_id, "source_id": f.source_id, "sql": f.sql, "columns": f.columns, "row_count": f.row_count, "truncated": f.truncated, "elapsed_ms": f.elapsed_ms} for f in runner.frames.values()]
                for meta, frame in zip(frames_meta, runner.frames.values()):
                    meta.update(self._frame_result_meta(frame))
                    job = await self._storage(self.exports.for_frame, run_id, frame.frame_id)
                    if job:
                        meta["export"] = job
                payload = {**result.answer, "frames": frames_meta, "tool_calls": result.tool_calls, "served_model": model_name, "elapsed_ms": elapsed, "token_usage": result.usage, "reasoning": result.reasoning, "knowledge": knowledge,
                           "mode": mode, "sql": None if mode == "documents" else result.answer.get("sql"),
                           "csv": None if mode == "documents" else result.answer.get("csv"),
                           "used_sources": result.answer.get("used_sources", []),
                           "applied_rules": result.answer.get("applied_rules", []),
                           "citations": result.answer.get("citations", [])}
                await self._storage(self.db.execute, "UPDATE runs SET status='done', finished_at=?, served_model=?, elapsed_ms=?, token_usage_json=?, transcript_json=NULL WHERE id=?", (now_iso(), model_name, elapsed, usage_json, run_id))
                background = getattr(result, "background", None)
                if background is not None:
                    auxiliary_gate = asyncio.Event()
                    self._retain_auxiliary(run_id, runner, scope, background, auxiliary_gate,
                                           payload, client, spent, delivery)
                    retained = True
                    # Keep a stable pre-auxiliary snapshot for progressive
                    # consumers. The subsequent done event remains backward
                    # compatible and auxiliary updates can replace it.
                    emit("answer.ready", payload)
                emit("done", payload)
                if auxiliary_gate is not None:
                    # The checked answer is usable now. Diagnostic saving is
                    # optional background ownership too, not run capacity.
                    with self._lock:
                        self._tasks.pop(run_id, None)
                        self._active_scopes.pop(run_id, None)
            elif result.status == "suspended":
                await self._storage(self.db.execute, "UPDATE runs SET status='suspended', finished_at=?, served_model=?, elapsed_ms=?, token_usage_json=?, clarification_json=?, transcript_json=? WHERE id=?", (now_iso(), model_name, elapsed, usage_json, dumps(result.clarification), dumps(result.transcript), run_id))
                emit("user.question", dict(result.clarification or {}))
                self._hold_suspended(run_id, runner, scope, table_policy)
                retained = True
            else:
                err = result.error or {"code": "failed", "message": "执行失败"}
                await self._storage(self.db.execute, "UPDATE runs SET status='failed', finished_at=?, served_model=?, elapsed_ms=?, token_usage_json=?, error=?, transcript_json=NULL WHERE id=?", (now_iso(), model_name, elapsed, usage_json, dumps(err), run_id))
                emit("failed", err)
        except (Cancelled, asyncio.CancelledError):
            if scope is not None:
                for source in scope.sources:
                    await self._storage(source.cancel_sql)
            if run_id not in self._cancel:
                raise  # 不是用户停止的（引擎在关闭）
            await keep_frames()
            await self._storage(self.db.execute, "UPDATE runs SET status='cancelled', finished_at=?, elapsed_ms=?, token_usage_json=?, transcript_json=NULL WHERE id=?", (now_iso(), watch.ms, spent_json(), run_id))
            emit("cancelled", {})
        except Exception as exc:  # noqa: BLE001
            log.warning("run %s 执行失败：%s", run_id, public_error(exc))
            err = {"code": getattr(exc, "code", "failed"), "message": getattr(exc, "message", None) or "本次回答未能完成，请点「重新提问」；反复出现请联系管理员"}
            await keep_frames()
            await self._storage(self.db.execute, "UPDATE runs SET status='failed', finished_at=?, elapsed_ms=?, token_usage_json=?, error=?, transcript_json=NULL WHERE id=?", (now_iso(), watch.ms, spent_json(), dumps(err), run_id))
            emit("failed", err)
        finally:
            async def finish_execution() -> None:
                try:
                    try:
                        if auxiliary_gate is not None:
                            # The bounded writer belongs to the background too.
                            # Save the initial done before opening its gate.
                            await delivery.flush_async()
                        else:
                            await delivery.drain()
                        from .diagnosis import record_terminal_diagnosis
                        await self._storage(record_terminal_diagnosis, self.db, run_id)
                    except Exception:
                        log.exception("run %s 的诊断摘要没有存下来", run_id)
                finally:
                    # Release foreground capacity, but retain resources until
                    # all owned IO and the background handoff have completed.
                    with self._lock:
                        if run_id not in getattr(self, "_auxiliary", {}):
                            self._cancel.discard(run_id)
                        self._active_scopes.pop(run_id, None)
                        self._tasks.pop(run_id, None)
                        waiter = getattr(self, "_stop_waiter", None)
                        if not self._tasks and waiter is not None and not waiter.done():
                            waiter.set_result(None)
                    try:
                        deferred = bool(runner is not None and not retained and
                                        (runner._sql_background or runner.threads.has_pending))
                        if deferred:
                            self._retain_result_saves(run_id, runner, scope)
                        elif runner is not None:
                            await runner.threads.drain()
                            if not retained:
                                await self._storage(runner.close)
                        if scope is not None and not retained and not deferred:
                            await self._storage(scope.dispose)
                    finally:
                        if auxiliary_gate is not None:
                            auxiliary_gate.set()

            from .event_delivery import finish_storage
            await finish_storage(asyncio.create_task(finish_execution()))

    def _save_auxiliary_usage(self, run_id, usage) -> None:
        with self.db.tx() as cur:
            encoded = dumps(usage) if usage else None
            cur.execute("UPDATE runs SET token_usage_json=? WHERE id=?", (encoded, run_id))
            cur.execute("UPDATE run_events SET payload_json=json_set(payload_json,'$.token_usage',json(?)) "
                        "WHERE run_id=? AND type='done'", (dumps(usage), run_id))

    def _retain_auxiliary(self, run_id, runner, scope, background, gate, original, client, spent, delivery) -> None:
        """Own optional answer work independently of foreground run capacity."""
        async def finish() -> None:
            payload = deepcopy(original)
            try:
                await gate.wait()
                final = await background()
                if final.answer is not None and run_id not in self._cancel:
                    payload.update(final.answer)
                    payload.update(tool_calls=final.tool_calls, reasoning=final.reasoning)
                payload["token_usage"] = final.usage
            except (Cancelled, asyncio.CancelledError):
                # The optional path is cooperative; this branch also preserves
                # the checked answer if a caller explicitly raises Cancelled.
                payload["token_usage"] = spent["usage"]
            except Exception as exc:  # noqa: BLE001
                log.warning("run %s 的后台措辞未完成：%s", run_id, public_error(exc))
                payload["token_usage"] = spent["usage"]
            finally:
                payload["auxiliary_pending"] = False
                payload["auxiliary_updated"] = True
                self._clear_pending_wording(payload)
                payload["served_model"] = getattr(getattr(client, "spec", None), "model", payload.get("served_model"))
                try:
                    await delivery.drain()
                    await self._storage(self._settle_auxiliary, run_id, payload)
                    from .diagnosis import record_terminal_diagnosis
                    await self._storage(record_terminal_diagnosis, self.db, run_id)
                finally:
                    try:
                        if runner._sql_background or runner.threads.has_pending:
                            self._retain_result_saves(run_id, runner, scope)
                        else:
                            try:
                                await runner.wait_frame_saves()
                            finally:
                                try:
                                    await self._storage(runner.close)
                                finally:
                                    await self._storage(scope.dispose)
                    finally:
                        with self._lock:
                            self._auxiliary.pop(run_id, None)
                            self._cancel.discard(run_id)

        async def owned() -> None:
            from .event_delivery import finish_storage
            # Even repeated cancellation of this owner cannot close its scope
            # while a billed stream, worker or ordered save is still running.
            await finish_storage(asyncio.create_task(finish()))

        task = asyncio.create_task(owned(), name="answer-auxiliary-" + run_id)
        task.add_done_callback(lambda done: done.exception() if not done.cancelled() else None)
        self._auxiliary[run_id] = (runner, scope, task)

    @staticmethod
    def _clear_pending_wording(payload: dict) -> None:
        wording = payload.get("wording", {})
        if wording.get("pending") or wording.get("status") == "pending":
            payload["wording"] = {**wording, "pending": False, "applied": False}
            if "status" in wording:
                payload["wording"]["status"] = "fallback"

    def _settle_auxiliary(self, run_id: str, payload: dict) -> None:
        """Replace the saved result and publish its full final presentation."""
        with self.db.tx() as cur:
            row = cur.execute("SELECT status FROM runs WHERE id=?", (run_id,)).fetchone()
            if row is None or row["status"] != "done":
                return
            cur.execute("UPDATE run_events SET payload_json=? WHERE run_id=? AND type='done'",
                        (dumps(payload), run_id))
            cur.execute("UPDATE runs SET token_usage_json=?,served_model=? WHERE id=?",
                        (dumps(payload.get("token_usage")) if payload.get("token_usage") else None,
                         payload.get("served_model"), run_id))
        self.events.append(run_id, "answer.updated", payload)

    def _retain_result_saves(self, run_id: str, runner: ToolRunner, scope: Scope) -> None:
        """Transfer outstanding IO ownership without retaining a run capacity slot."""
        async def drain() -> None:
            try:
                complete = getattr(runner, "complete_sql_results", None)
                if complete is not None:
                    await complete()
                await runner.threads.drain()
                await self._storage(runner.refresh_sql_frames)
                if runner.on_frame is None:
                    # Manual/legacy callers without per-frame callbacks still
                    # need to publish the cursor's actual terminal changes.
                    await self._storage(self._persist_frames, run_id, runner.frames)
                else:
                    await runner.wait_frame_saves()
            finally:
                await self._storage(runner.close)
                await self._storage(scope.dispose)
                self._result_saves.pop(run_id, None)

        if not hasattr(self, "_result_saves"):
            self._result_saves = {}
        task = asyncio.create_task(drain(), name="result-save-" + run_id)
        self._result_saves[run_id] = (runner, scope, task)

    async def stop(self) -> None:
        """关停时取消运行并等待其 finally 排空工具线程，随后才能关闭连接池。"""
        with self._lock:
            getattr(self, "_cancel", set()).update(getattr(self, "_auxiliary", {}))
        if hasattr(self, "_reasoning_chain"):
            await self._reasoning_chain.stop()
        await self._number_provenance.stop()
        await self.exports.stop()
        await asyncio.sleep(0)  # 让已投递到本循环的 run 进入自己的清理作用域。
        for timer in self._suspended_timers.values():
            timer.cancel()
        self._suspended_timers.clear()
        self._suspended_since.clear()
        for runner, scope, _ in self._suspended.values():
            await runner.threads.drain()
            await self._storage(runner.close)
            await self._storage(scope.dispose)
        self._suspended.clear()
        if self._suspended_cleanup:
            await asyncio.gather(*self._suspended_cleanup)
        loop = asyncio.get_running_loop()
        with self._lock:
            tasks = list(self._tasks.values())
            if tasks:
                self._stop_waiter = loop.create_future()
        for task in tasks:
            if task.done():
                continue  # concurrent Future 可已取消，真实 run 仍在 finally 排空线程。
            if isinstance(task, asyncio.Task):
                if not task.cancelling():
                    task.get_loop().call_soon_threadsafe(task.cancel)
            else:
                task.cancel()
        if tasks:
            await self._stop_waiter
        auxiliary = list(getattr(self, "_auxiliary", {}).values())
        if auxiliary:
            await asyncio.gather(*(task for _, _, task in auxiliary), return_exceptions=True)
        # A just-cancelled run can transfer its remaining cursor in finally;
        # collect after run cleanup so shutdown cannot miss that ownership.
        pending_saves = list(getattr(self, "_result_saves", {}).values())
        for _, scope, _ in pending_saves:
            for source in scope.sources:
                await self._storage(source.cancel_sql)
        if pending_saves:
            await asyncio.gather(*(task for _, _, task in pending_saves), return_exceptions=True)

    async def _save_frame_async(self, run_id: str, frame: Frame) -> None:
        await self._storage(self._save_frame, run_id, frame)

    def _save_frame(self, run_id: str, frame: Frame) -> None:
        if getattr(frame, "session_id", None):
            import sqlite3
            frame.session_snapshot_required = True
            try:
                frame.session_snapshot_path = self.exports.session_snapshots.capture(
                    run_id, frame.source_id, frame.session_generation, frame.session_id)
            except (OSError, RuntimeError, ValueError, sqlite3.Error):
                frame.session_snapshot_path = None
                frame.export_error = "临时结果输入保存失败，无法完整导出，请重新提问"
        self._persist_frames(run_id, {frame.frame_id: frame})

    def _persist_frames(self, run_id: str, frames: dict[str, Frame]) -> None:
        records = [
            (run_id, f.frame_id, f.source_id, f.sql, dumps(f.columns), dumps(f.rows), f.row_count,
             1 if f.truncated else 0, f.elapsed_ms, now_iso(), dumps(self._frame_result_meta(f)))
            for f in frames.values()
        ]
        with self.db.tx() as cur:
            cur.executemany(
                "INSERT OR REPLACE INTO frames(run_id, frame_id, source_id, sql, columns_json, rows_json, row_count, truncated, elapsed_ms, created_at,result_meta_json) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                records,
            )

    @staticmethod
    def _frame_result_meta(frame: Frame) -> dict:
        names = ("row_count_exact", "row_count_lower_bound", "rows_truncated", "truncated_cells", "count_status", "count_timeout_seconds", "export_id", "export_error", "preview_row_count", "observed_row_count", "row_limit_reached", "payload_limit_reached", "frame_payload_limit_reached", "session_snapshot_path", "session_snapshot_required", "export_sql", "kind", "result_id", "python_name", "python_run_id", "input_ids", "python_scope", "possibly_truncated", "truncation_kind", "truncation_limit", "completeness")
        result = {name: getattr(frame, name, None) for name in (*names, "python_success", "value_accuracy", "source_result_notice", "column_metadata")}
        if result["preview_row_count"] is None:
            result["preview_row_count"] = len(frame.rows)
        return result

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self.events.bind_loop(loop)

    # ---------- 维护 ----------
    def recover_on_start(self) -> int:
        """上次进程里正在执行的 run 已不可能继续：标失败并补一条终态事件。"""
        self.exports.recover_on_start(lambda row: self.export_frame(row["run_id"], row["frame_id"],
            row["table_policy"], _recover_export_id=row["export_id"]))
        from ..diagnosis_agent import recover_on_start as recover_diagnoses
        recover_diagnoses(self)
        n = 0
        for row in self.db.query("SELECT id FROM runs WHERE status = 'running'"):
            self.db.execute("UPDATE runs SET status='failed', finished_at=?, error=? WHERE id=?", (now_iso(), dumps(ENGINE_RESTARTED), row["id"]))
            self.events.append(row["id"], "failed", ENGINE_RESTARTED)
            n += 1
        # A restart cannot resume an in-memory wording stream. Keep its checked
        # original answer and close replay/live SSE with an explicit update.
        for row in self.db.query("SELECT e.run_id,e.payload_json FROM run_events e JOIN runs r ON r.id=e.run_id "
                                 "WHERE r.status='done' AND e.type='done' AND (json_extract(e.payload_json,'$.auxiliary_pending')=1 "
                                 "OR (json_extract(e.payload_json,'$.auxiliary_updated')=1 AND NOT EXISTS "
                                 "(SELECT 1 FROM run_events final WHERE final.run_id=e.run_id AND final.type='answer.updated')))"):
            payload = loads(row["payload_json"], {})
            payload["auxiliary_pending"] = False
            payload["auxiliary_updated"] = True
            self._clear_pending_wording(payload)
            self._settle_auxiliary(row["run_id"], payload)
        return n

    def cleanup(self) -> int:
        """保留期外的已结束 run 清事件、帧和 transcript；等待答复的 run 完整保留。"""
        self.exports.cleanup()
        cutoff = (datetime.now(UTC) - timedelta(days=self.settings.run_retention_days)).isoformat()
        # Retention must not remove the pager from an active optional stream.
        pending_ids = list(getattr(self, "_auxiliary", {}))
        pending_filter = f" AND id NOT IN ({','.join('?' for _ in pending_ids)})" if pending_ids else ""
        with self.db.tx() as cur:
            expired = [r[0] for r in cur.execute("SELECT id FROM runs WHERE created_at < ? AND status NOT IN ('running', 'suspended')" + pending_filter, (cutoff, *pending_ids)).fetchall()]
            old = [r[0] for r in cur.execute("SELECT id FROM runs WHERE created_at < ? AND status NOT IN ('running', 'suspended') AND EXISTS (SELECT 1 FROM run_events e WHERE e.run_id = runs.id)" + pending_filter, (cutoff, *pending_ids)).fetchall()]
            for rid in old:
                cur.execute("DELETE FROM run_events WHERE run_id = ?", (rid,))
                cur.execute("DELETE FROM run_knowledge_text WHERE run_id = ?", (rid,))
                cur.execute("DELETE FROM frames WHERE run_id = ?", (rid,))
                cur.execute("UPDATE runs SET transcript_json = NULL WHERE id = ?", (rid,))
        from .tool_results import ToolResultPages
        ToolResultPages.cleanup_runs(self.settings.data_dir / "tool-results", expired)
        from .number_provenance_worker import cleanup_cache
        cleanup_cache(self.db, self.settings.data_dir, cutoff, expired)
        return len(old)
