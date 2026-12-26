"""Run main tools through product source/permission bindings and publish UI frames."""
from __future__ import annotations

from functools import wraps
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

import asyncio
import copy
import inspect
import json
import re
import sqlite3
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any
from pathlib import Path
from uuid import uuid4

from rubiksql_hb.model_render import model_tool_content
from ..arithmetic import calculate
from ..concurrency.pools import finish_pool_task, run_in_pool
from ..errors import EngineError
from ..hb import main_tools
from ..hb.knowledge_tools import DEFAULT_CATALOG_COLUMN_CHARACTERS, KNOWLEDGE_TOOLS, read_knowledge
from ..hb.main_runtime import bind_source, relation_id
from ..hb.tool_timing import collect_tool_timing, timing_stage, record_timing
from ..knowledge import user_rules
from ..knowledge.user_rules import rule_draft
from ..llm.validation_feedback import format_issues, format_validation_error
from ..sources.guard import check_sql
from ..sources.kinds import get as get_kind, local_file, names_case_sensitive
from ..utils.timing import Stopwatch
from .es_date_recovery import ES_DATE_COUNT, can_offer_date_count, visible_date_field
from .scope import Scope
from .query_errors import query_error_summary
from .result_totals import total_advice, total_text
from .size_probe import SizeProbe
from .source_query import execute_external_probe, install_preview_timeout
from .sql_connection import connection_failure
from .sql_progress import sql_timeout_s
from .sql_review import (
    TIMEOUT_GUIDANCE,
    looks_like_timeout,
    note_timeout,
    probe_target,
    remember,
    result_summary,
    review_repeats,
    review_hints,
    review_types,
)
from .threads import Threads
from .tool_results import ResultSaveUnavailable, ToolResultPages
from .tool_schemas import DEFAULT_TOOLS, PRODUCT_TOOLS, normalize_chart

_SOURCE_CALL_ID = ContextVar("source_progress_call_id", default=None)


@contextmanager
def source_call_id(call_id):
    token = _SOURCE_CALL_ID.set(call_id)
    try:
        yield
    finally:
        _SOURCE_CALL_ID.reset(token)


@dataclass
class ToolOutcome:
    text: str
    summary: str
    ok: bool = True
    frame_id: str | None = None
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    diagnosis_reused: bool = False
    diagnosis_rejection_stage: str | None = None
    # Diagnostics must neither change business equality nor mutate cached failures.
    tool_timing: dict[str, Any] | None = field(default=None, compare=False)


@dataclass
class Frame:
    frame_id: str
    source_id: str
    sql: str
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool
    elapsed_ms: int
    row_count_exact: bool = True
    row_count_lower_bound: int | None = None
    rows_truncated: bool = False
    truncated_cells: int = 0
    count_status: str = "complete"
    count_timeout_seconds: float | None = None
    export_id: str | None = None
    export_error: str | None = None
    preview_row_count: int | None = None
    observed_row_count: int | None = None
    row_limit_reached: bool = False
    payload_limit_reached: bool = False
    frame_payload_limit_reached: bool = False
    session_snapshot_path: str | None = None
    session_snapshot_required: bool = False
    session_id: str | None = None
    session_generation: int = 0
    export_sql: str | None = None
    kind: str = "sql"
    result_id: str | None = None
    python_name: str | None = None
    python_run_id: str | None = None
    input_ids: list[str] = field(default_factory=list)
    python_scope: dict[str, Any] | None = None
    python_success: bool = False
    possibly_truncated: bool = False
    truncation_kind: str | None = None
    truncation_limit: int | None = None
    completeness: dict[str, Any] | None = None
    value_accuracy: dict[str, str] = field(default_factory=dict)
    column_metadata: dict[str, dict[str, str]] = field(default_factory=dict)
    source_result_notice: str | None = None

    def __post_init__(self):
        from rubiksql_hb.json_values import exact_json_values
        self.rows = exact_json_values(self.rows)


def _dump(value: Any) -> str:
    from rubiksql_hb.json_values import exact_json_values
    return json.dumps(exact_json_values(value), ensure_ascii=False, separators=(",", ":"), default=str)


#: 一轮回答里没证据的提问最多打回几次。再往上就放行：继续打回只会让模型一直问、一直被打回，直到步数用尽，用户什么也看不到。
MAX_ASK_REFUSALS = 2
NO_EVIDENCE_GUIDANCE = (
    "这个问题还不能问用户：先用 run_sql 查出能说明这个分歧的非空真实记录，用户会把它当作证据来看。"
    "例如对有分歧的字段在各个表里 SELECT DISTINCT 或 GROUP BY 查出真实取值，让用户看到各口径分别长什么样；"
    "查过之后如果仍需要用户定夺，再调用 ask_user。"
)

#: 用户在问题里要求先确认再查：「先问我」「先跟我确认」「确认后再查」「ask me first」
_ASK_FIRST = re.compile(
    r"先(?:问问?我|询问我|(?:跟|和|与|找)我确认|让我(?:确认|选|定))|(?:问|确认|问过)我?(?:之后|以后|后|完)再(?:查|跑|执行|算)"
    r"|\b(?:ask|check with|confirm with)\s+me\s+(?:first|before)\b",
    re.I)


def asks_first(question: str) -> bool:
    return bool(_ASK_FIRST.search(question))


#: 由 main_tools 执行的 SQL 工具。原生日期计数共用连接保护，拥有独立的参数和执行入口。
DATA_TOOLS = frozenset({"run_sql", "run_sql_base", "save_sql_as_table", "submit_final_sql"})
_SOURCE_QUERY_TOOLS = DATA_TOOLS | {ES_DATE_COUNT}
ASK_FIRST_GUIDANCE = "用户要求先跟他确认口径再查数据：先用 ask_user 提问（可以先看表和字段说明），用户答复之后再查询。"


#: 模型看到的 SQL 结果超过这么多行时只有首尾节选（rubiksql_hb.model_render 的默认 max_rows）
MODEL_PREVIEW_ROWS = 64


def display_note(frame: Frame, model_rows: int = MODEL_PREVIEW_ROWS) -> str:
    """最终结果较长时告诉模型用户界面上看到的是什么。

    模型只看到首尾各 32 行的节选（head_tail），会把它当成界面的显示方式写进回答（「界面仅展示首尾各 32 行」
    「中间省略 936 行，请下载完整结果」），和回答下方的结果表对不上。
    """
    shown = len(frame.rows)
    if frame.completeness is not None:
        from .completeness import completeness_notice
        notice = completeness_notice(frame.completeness)
    else:
        notice = ""
    if frame.completeness is None and frame.possibly_truncated:
        notice = "The result may be incomplete: the source reported partial data."
    # Value accuracy is independent of whether all returned rows were saved.
    if frame.source_result_notice:
        notice = (notice + " " + frame.source_result_notice).strip()
    elif frame.value_accuracy:
        notice = (notice + " Value accuracy: " + _dump(frame.value_accuracy)).strip()
    if not notice and not frame.truncated and frame.row_count_exact and frame.row_count <= model_rows:
        return ""
    loaded = (notice + " " if notice else "") + total_text(frame) + ". "
    loaded += (f"The query returned {frame.row_count} rows; " if frame.row_count_exact else "The full row count is unknown; ")
    loaded += f"the table loads the first {shown} rows. "
    if frame.truncated_cells:
        loaded += "Some preview cell values were shortened; this does not mean rows are missing. "
    if frame.payload_limit_reached or frame.frame_payload_limit_reached:
        loaded += f"The preview stopped at its byte limit; {frame.observed_row_count or shown} source rows were read and {shown} rows are retained for the table. "
    loaded += "A background CSV export starts automatically for the final result and on request for intermediate SQL steps. It reuses the complete saved result when its identity and permissions match; otherwise it reruns the query. A CSV is complete only when its completeness record says so."
    return ("<result_display>\nThe user sees this saved result as a table in its SQL step or below your answer. " + loaded
            + " Omitted rows and full values can be read with read_tool_result; read or query unseen values instead of"
            " estimating them. In answer_markdown, do not describe interface display details unless the user asks;"
            " state the row count and the findings.\n</result_display>")


class ToolRunner:
    def __init__(self, scope: Scope, embed: Callable[[str], list[float]], *, model_rows: int,
                 frame_max_rows: int, frame_max_bytes: int, existing_frames: dict[str, Frame] | None = None,
                 owner: str = "", proposals: bool = True, on_export: Callable | None = None, on_frame: Callable | None = None,
                 catalog_column_characters: int = DEFAULT_CATALOG_COLUMN_CHARACTERS,
                 tool_result_directory=None, tool_result_run_id: str = "",
                 python_workspace=None, on_python_export: Callable | None = None, documents=None,
                 mode: str | None = None, run_rules: list[dict[str, Any]] | None = None,
                 run_descriptions: list[dict[str, Any]] | None = None,
                 run_synonyms: list[dict[str, Any]] | None = None,
                 run_examples: list[dict[str, Any]] | None = None) -> None:
        self.scope, self._embed = scope, embed
        #: 提问人的规则归属键：检索只看得到这个人保存的规则和数据源本身的规则
        self.owner = owner
        self.on_export = on_export
        self.on_frame = on_frame
        self.python_workspace = python_workspace
        self.on_python_export = on_python_export
        self.documents = documents
        self.mode = mode
        self.run_rules = list(run_rules or [])
        self.run_descriptions = list(run_descriptions or [])
        self.run_synonyms = list(run_synonyms or [])
        self.run_examples = list(run_examples or [])
        from ..documents.tools import DocumentCitationNumbers, SqlEntityEvidence
        self.document_entities = SqlEntityEvidence()
        self.used_documents = {}
        self.document_citation_numbers = DocumentCitationNumbers(scope.sources[0].id if len(scope.sources) == 1 else None)
        self._python_lock = asyncio.Lock()
        #: finish 能否带规则草稿：提问人有账号且不是经分享链接提问的访客
        self.offers_rules = bool(owner) and proposals
        self.model_rows, self.frame_max_rows, self.frame_max_bytes = model_rows, frame_max_rows, frame_max_bytes
        self.frames = dict(existing_frames or {})
        self.historical_results: list[dict[str, Any]] = []
        self.historical_results_unavailable: list[str] = []
        self._sessions: dict[str, str] = {}
        self._temp_generations: dict[str, int] = {}
        self.served_rules: dict[str, set[str]] = {}
        self.catalog_column_characters = catalog_column_characters
        self.retrieved_tables: dict[str, set[str]] = {}
        self.catalog_orders: dict[str, tuple[str, ...]] = {}
        self.catalog_sent: set[str] = set()
        self._retrieval_aliases: dict[str, dict[str, set[str]]] = {}
        self.last_submission: dict[str, Any] | None = None
        self.direct_finish_refused = False
        #: 用户要求先问再查（见 asks_first）：没有查询结果的提问不打回，提问之前查数据的调用打回
        self.ask_first = False
        self.query_refusals = 0
        #: 本轮里没证据的提问被打回了几次（见 tool_ask_user）
        self.ask_refusals = 0
        #: 每个数据源里 run_sql 成功执行过的语句和它们的不相关子查询（规范化文本 → 结果摘要），再遇到原样的就拒绝
        self.executed_sql: dict[str, dict[str, str]] = {}
        #: 每个数据源里超时查询涉及过的对象 → 次数；模型超时只给建议。
        self.timeout_counts: dict[str, dict[str, int]] = {}
        #: run_sql_base / submit_final_sql 成功的结果，按 (数据源, 原样 SQL) 存：两者在核心里是同一个执行函数
        #: （submit 只多一道吞掉错误的 EXPLAIN 和 final 标记），同一条 SQL 再提交直接复用，不再到库里跑第二遍
        self.base_results: dict[tuple[str, str], dict[str, Any]] = {}
        #: 本轮 run_sql 的原始游标引用；只有保存记录明确完整时才可供最终 SQL 工具复用。
        self._run_sql_results: dict[tuple[str, str], dict[str, Any]] = {}
        #: 连接/认证失败后，本次回答对同一源的全部 SQL 工具复用失败；锁也覆盖同轮并发调用。
        self.connection_failures: dict[str, ToolOutcome] = {}
        self._offered_date_recovery: set[str] = set()
        self._sql_locks: dict[str, asyncio.Lock] = {}
        self._first_elapsed: dict[tuple[str, str] | None, int] = {}
        self.threads = Threads()
        from ..settings import get_settings
        settings = get_settings()
        self.size_probe = SizeProbe(threads=self.threads, initial_s=settings.sample_cooldown_initial_s,
                                    max_s=settings.sample_cooldown_max_s)
        self._sql_background: set[asyncio.Task] = set()
        self._sql_source_tasks: dict[str, asyncio.Task] = {}
        self._sql_frame_results: dict[str, dict] = {}
        self._sql_result_tasks: dict[str, asyncio.Task] = {}
        self._frame_save_tasks: set[asyncio.Task] = set()
        self._used_result_ids: set[str] = set()
        self.result_pages = ToolResultPages(scope, owner, tool_result_directory, run_id=tool_result_run_id)
        from ..documents.context import DocumentContext
        self.document_context = DocumentContext(self.result_pages)

    async def wait_frame_saves(self) -> None:
        """Finish already-issued frame writes before reporting a terminal run."""
        while self._frame_save_tasks:
            tasks = tuple(self._frame_save_tasks)
            await asyncio.gather(*tasks)
            self._frame_save_tasks.difference_update(tasks)

    async def complete_sql_results(self, *, frame_ids=None, result_ids=None) -> None:
        """Wait for selected original cursors. No selection explicitly drains all."""
        tasks = set()
        if frame_ids is None and result_ids is None:
            tasks.update(self._sql_background)
        else:
            ids = set(result_ids or ())
            for frame_id in frame_ids or ():
                frame = self.frames.get(frame_id)
                if frame is not None:
                    if frame.result_id:
                        ids.add(frame.result_id)
                    value = self._sql_frame_results.get(frame_id)
                    if value is not None:
                        task = self._sql_result_tasks.get(value.sql_result_id)
                        if task is not None:
                            tasks.add(task)
            for result_id in ids:
                snapshot = self.result_pages._load(result_id)
                store = snapshot.get("row_store") or {}
                key = Path(store.get("file", "")).name.removesuffix(".rows.sqlite")
                task = self._sql_result_tasks.get(key)
                if task is not None:
                    tasks.add(task)
        if tasks:
            await asyncio.gather(*(asyncio.shield(task) for task in tasks), return_exceptions=True)
        self.refresh_sql_frames()

    async def wait_for_answer(self, main_frame_id: str | None = None) -> None:
        """The selected final frame, Python inputs and explicitly paged results.

        Merely publishing a SQL preview does not make its full cursor an answer
        dependency. No final-answer text is inspected to discover dependencies.
        """
        selected = main_frame_id or (self.last_submission or {}).get("main_frame_id")
        ids = set(self._used_result_ids)
        pending = [selected] if selected else []
        seen = set()
        while pending:
            frame_id = pending.pop()
            if frame_id in seen:
                continue
            seen.add(frame_id)
            frame = self.frames.get(frame_id)
            if frame is not None:
                ids.update(frame.input_ids)
                for value in frame.input_ids:
                    pending.extend(f.frame_id for f in self.frames.values() if f.result_id == value)
        await self.complete_sql_results(frame_ids=seen, result_ids=ids)

    def refresh_sql_frames(self) -> None:
        """Refresh cardinality from the original cursor's saved state, without waiting."""
        for frame_id, result in list(self._sql_frame_results.items()):
            self.result_pages.refresh_sql_result(result)
            frame = self.frames.get(frame_id)
            if frame is not None:
                frame.row_count = int(result["row_count"])
                frame.row_count_lower_bound = result["row_count_lower_bound"]
                frame.row_count_exact = result["row_count_exact"]
                frame.count_status = result["count_status"]
                frame.possibly_truncated = bool(result.get("possibly_truncated"))
                frame.truncation_kind = result.get("truncation_kind")
                frame.truncation_limit = result.get("truncation_limit")
                frame.value_accuracy = dict(result.get("value_accuracy") or {})
                frame.source_result_notice = result.get("source_result_notice")
                frame.observed_row_count = frame.row_count
                frame.rows_truncated = frame.rows_truncated or frame.row_count > len(frame.rows)
                frame.truncated = frame.truncated or frame.rows_truncated
                frame.completeness = result.get("completeness")
            if not getattr(result, "sql_result_pending", False):
                self._sql_frame_results.pop(frame_id, None)
                if frame is not None and self.on_frame is not None:
                    recorded = self.on_frame(frame)
                    if inspect.isawaitable(recorded):
                        self._frame_save_tasks.add(asyncio.create_task(recorded))

    def embed(self, text: str) -> list[float]:
        return self._embed(text)

    def _session(self, source_id: str) -> str:
        if source_id not in self._sessions:
            self._sessions[source_id] = uuid4().hex
        return self._sessions[source_id]

    @staticmethod
    def serial(name: str) -> bool:
        return name == "run_python" or bool(getattr(getattr(main_tools, name, None), "__tool_serial__", False))

    def close(self) -> None:
        if self.python_workspace is not None and hasattr(self.python_workspace, "cancel"):
            self.python_workspace.cancel()
        for session in self._sessions.values():
            main_tools.close_session(session)
        self._sessions.clear()

    async def match_rules(self, source, text: str, exclude_ids: list[str]) -> list[dict]:
        from contextlib import nullcontext

        from .facts import CURRENT
        facts = CURRENT.get()
        with bind_source(source, self.embed, self.owner, self.run_descriptions, self.run_synonyms, self.run_examples), facts.span("retrieval", operation="trigger_rules", source_id=source.id) if facts else nullcontext():
            result = await self.threads.run(main_tools.match_rule_triggers, source.id, text, exclude_ids, self._session(source.id))
            self._remember_retrieved_tables(source, result)
            return result

    def _remember_retrieved_tables(self, source, result: Any) -> None:
        """Recognize visible physical identifiers in already-returned retrieval.

        Rules carry prose/SQL, examples carry tables/SQL, and column/value hits
        carry table_name. Exact identifier tokens also cover quoted SQL names;
        an ambiguous bare name never prioritizes an arbitrary schema.
        """
        hits = self.retrieved_tables.setdefault(source.id, set())
        fold = (lambda name: name) if names_case_sensitive(source.kind, getattr(source, "meta", None)) else str.casefold
        if source.id not in self._retrieval_aliases:
            aliases: dict[str, set[str]] = {}
            for table in source.visible_tables:
                identity = relation_id(table)
                for alias in (identity, source.relation_name(table), table.name):
                    aliases.setdefault(fold(alias), set()).add(identity)
            self._retrieval_aliases[source.id] = aliases
        aliases = self._retrieval_aliases[source.id]
        text = _dump(result).replace('\\"', '"')
        text = re.sub(r'(?<=\w)["`]\s*\.\s*["`](?=\w)', '.', text)
        text = text.replace('"', ' ').replace('`', ' ')
        for token in set(re.findall(r"[^\W\d]\w*(?:\.[^\W\d]\w*)*", text)):
            matches = aliases.get(fold(token), set())
            if len(matches) == 1:
                hits.update(matches)

    async def call(self, name: str, args: dict[str, Any]) -> ToolOutcome:
        """Collect diagnostics beside tool data; model-visible content is unchanged."""
        if self.mode == "documents":
            from ..documents.tools import DOCUMENT_TOOL_NAMES
            if name not in DOCUMENT_TOOL_NAMES | {"read_tool_result", "ask_user", "finish"}:
                return ToolOutcome(_dump({"error": "tool unavailable in document-only mode"}), "文档模式不支持该工具", False, error="tool_unavailable")
        from rubiksql_hb.observation import STAGE_OBSERVER
        with collect_tool_timing() as stages:
            token = STAGE_OBSERVER.set(record_timing)
            try:
                from ..dashboard.progress import CURRENT
                try:
                    es_source = self.scope.resolve(args.get("db_id"))
                    es_source = es_source if es_source.kind == "elasticsearch" else None
                except Exception:
                    es_source = None
                if es_source is not None:
                    from ..hb.database.elasticsearch.client import es_progress
                    from ..dashboard.progress import native_source_wait, note
                    loop = asyncio.get_running_loop()
                    call_id = _SOURCE_CALL_ID.get()
                    def progress(payload):
                        if payload.get("event") == "request_failed":
                            return
                        value = {"source_id": es_source.id, "tool": name, "call_id": call_id, **payload}
                        def publish():
                            callback = getattr(self, "on_source_progress", None)
                            if callback is not None:
                                callback(value)
                            note(value.get("message") or "Elasticsearch 正在恢复请求", **value)
                        if not loop.is_closed():
                            loop.call_soon_threadsafe(publish)
                    with native_source_wait(), es_progress(progress, phase="question"):
                        outcome = await self._timed_call(name, args)
                else:
                    outcome = (await self._dashboard_sql_call(name, args)
                               if name in DATA_TOOLS and CURRENT.get() is not None
                               else await self._timed_call(name, args))
            except Exception as exc:
                # Internal exceptions can contain connection strings or source
                # values. Keep the model-facing fallback free of raw exception text.
                detail = f"{name} 执行未完成（{type(exc).__name__}）。请根据已有结果改用其他查询或工具。"
                outcome = ToolOutcome(_dump({"error": detail, "code": "tool_error"}), "工具执行未完成",
                                      False, error="tool_error")
            finally:
                STAGE_OBSERVER.reset(token)
            return replace(outcome, tool_timing={
                "timing_version": 1, "scope": "tool", "duration_semantics": "wall_clock",
                "stages_ms": stages.snapshot(),
            })

    async def _dashboard_sql_call(self, name: str, args: dict[str, Any]) -> ToolOutcome:
        """Turn only the dashboard SQL guard into ordinary same-round feedback.

        The native driver budget is unchanged. Cleanup retains worker/source
        ownership until cancellation settles; caller cancellation still escapes.
        """
        from ..dashboard.progress import sql_tool_timeout

        parent = asyncio.current_task()
        expired = None

        def timeout(seconds):
            nonlocal expired
            expired = seconds
            operation.cancel()

        with sql_tool_timeout(timeout) as guard, self.threads.track() as workers:
            guard.workers = workers
            guard.source = None
            guard.owns_source = False

            async def invoke():
                try:
                    source = self.scope.resolve(args.get("db_id"))
                except (TypeError, ValueError, LookupError, PermissionError):
                    return await self._timed_call(name, args)
                lock = self._sql_locks.setdefault(source.id, asyncio.Lock())
                with timing_stage("tool_serial_wait"):
                    await lock.acquire()
                guard.source, guard.owns_source = source, True
                try:
                    # Keep the source through submit_final_sql's full-save wait,
                    # which continues after _dispatch returned the SQL preview.
                    return await self._timed_call(name, args)
                finally:
                    try:
                        if guard.expired:
                            await self._cleanup_sql_guard(source, guard)
                    finally:
                        guard.owns_source = False
                        lock.release()

            operation = asyncio.create_task(invoke())
            try:
                return await operation
            except asyncio.CancelledError:
                if expired is None or parent.cancelling():
                    raise
                source = guard.source
                if guard.cleanup_task is not None:
                    await finish_pool_task(guard.cleanup_task)
                # Only discard reuse entries for this cancelled query; previous
                # messages, frames and unrelated SQL results remain available.
                query = args.get("sql", "").strip()
                if source is not None:
                    self.base_results.pop((source.id, query), None)
                    self._run_sql_results.pop((source.id, query), None)
                detail = f"SQL query timed out after {expired:g} seconds (dashboard execution guard)"
                result = {"error": detail}
                text = model_tool_content(name, result, args, max_rows=self.model_rows)
                text += "\n" + TIMEOUT_GUIDANCE.format(seconds=expired)
                return ToolOutcome(text, query_error_summary(detail), False, error="tool_error", result=result,
                                   extra={"sql_timeout": True, "timeout_s": expired})

    async def _cleanup_sql_guard(self, source, guard):
        if guard.cleanup_task is None:
            if not guard.owns_source or guard.source is not source:
                return
            # Also covers final-result waits after _call returned its preview.
            source.cancel_sql()
            self.threads.cancel_queued(guard.workers)

            async def cleanup():
                await self.threads.drain(guard.workers)
                task = self._sql_source_tasks.get(source.id)
                if task is not None:
                    await asyncio.gather(task, return_exceptions=True)
                # A cancelled Hive handle/event cannot serve the next SQL.
                # Release it only after its real worker returned its leases.
                await self.threads.run_save(source.dispose)
                if not guard.owner.cancelling():
                    source._open_cancelled.clear()

            guard.cleanup_task = asyncio.create_task(cleanup())
        await finish_pool_task(guard.cleanup_task)

    async def _timed_call(self, name: str, args: dict[str, Any]) -> ToolOutcome:
        from ..documents.tools import DOCUMENT_TOOL_NAMES, model_document_result
        if self.mode == "documents" and name not in DOCUMENT_TOOL_NAMES | {"read_tool_result", "ask_user", "finish"}:
            return ToolOutcome(_dump({"error": "tool unavailable in document-only mode"}), "文档模式不支持该工具", False, error="tool_unavailable")
        if name in DOCUMENT_TOOL_NAMES:
            if self.documents is None or not self.documents.has_documents:
                return ToolOutcome(_dump({"error": "unknown tool"}), "未知工具", False, error="unknown_tool")
            try:
                params = dict(args)
                if name == "search_documents":
                    params["entities"] = self.document_entities.permitted(params.get("entities"), self.scope)
                    function = self.documents.search
                else:
                    function = self.documents.read
                result = await self.threads.run(function, **params)
                for chunk in result.get("chunks", []):
                    did = chunk.get("doc_id") or chunk.get("document_id") or result.get("id")
                    if did:
                        self.used_documents[did] = (chunk.get("display_name") or result.get("display_name")
                                                    or chunk.get("path") or did)
                result = model_document_result(name, result, citation_numbers=self.document_citation_numbers,
                                               query=params.get('query'))
                return self.bound_outcome(name, ToolOutcome(_dump(result), name, result=result))
            except EngineError as exc:
                return ToolOutcome(_dump({"error": exc.message, "code": exc.code}), exc.message[:160], False, error=exc.code)
            except (TypeError, ValueError, LookupError, PermissionError) as exc:
                feedback = format_validation_error(exc, submitted=args)
                return ToolOutcome(_dump({"error": feedback}), feedback[:160], False, error="bad_args")
        if name == "run_python":
            async with self._python_lock:
                return self.bound_outcome(name, await self.tool_run_python(args.get("code"), args.get("input_ids")))
        if name == "finish":
            await self.wait_for_answer(args.get("main_frame_id"))
        if name == "read_tool_result":
            try:
                text = await self.threads.run(self.result_pages.read, **args)
                if not text.startswith("Tool result page: "):
                    error = json.loads(text).get("error")
                    if error:
                        return ToolOutcome(text, str(error), False, error="result_unavailable")
                self._used_result_ids.add(args["result_id"])
                if self.documents is not None and self.documents.has_documents:
                    frame = next((frame for frame in self.frames.values() if frame.result_id == args["result_id"] and frame.kind == "sql"), None)
                    if frame is not None:
                        source = self.scope.resolve(frame.source_id)
                        dialect = getattr(getattr(source, "_handle", None), "sqlglot_dialect", None)
                        self.document_entities.remember(source, frame.sql, {"columns": frame.columns, "rows": frame.rows}, self.model_rows, dialect, text)
                return ToolOutcome(text, name)
            except ResultSaveUnavailable as exc:
                summary = "查询结果仍在保存" if exc.pending else "查询结果保存失败"
                code = "result_saving" if exc.pending else "result_save_failed"
                return ToolOutcome(_dump({"error": str(exc), "code": code, "retryable": exc.pending}), summary, False, error=code)
            except (OSError, sqlite3.Error):
                return ToolOutcome(_dump({"error": "已保存的查询结果暂时无法读取。请重试续读，或按原查询重新生成结果。"}),
                                   "已保存的查询结果读取失败", False, error="result_unavailable")
            except (TypeError, ValueError, LookupError) as exc:
                feedback = format_validation_error(exc, submitted=args)
                return self.bound_outcome(name, ToolOutcome(_dump({"error": feedback}), "续读参数无效", False, error="bad_args"))
        outcome = await self._dispatch(name, args)
        if name == "finish" and outcome.ok and "citations" in outcome.extra:
            outcome.extra["citations"] = await self.threads.run(self.documents.validate_citations, outcome.extra["citations"])
            unresolved = [item for item in outcome.extra['citations'] if item.get('verbatim') is False]
            if unresolved and not getattr(self, '_citation_feedback_sent', False):
                self._citation_feedback_sent = True
                # Give the model an opportunity to repair its own citation.
                # The next finish may retain the marked original quote, so a
                # citation check cannot trap an otherwise usable answer.
                feedback = [{'number': item.get('number'), 'status': item.get('status'),
                             **({'quote': item.get('quote'), 'doc_id': item.get('doc_id'),
                                 'chunk_id': item.get('chunk_id')} if item.get('accessible', True) else {})}
                            for item in unresolved]
                return ToolOutcome(_dump({'citation_feedback': feedback,
                    'instruction': '部分引用未与原文匹配。请用 read_document 核对并修正；也可保留原回答再次 finish，未匹配的引用会明确标注。'}),
                    '请核对文档引用', False, error='citation_feedback')
        if name == "submit_final_sql" and outcome.frame_id and outcome.ok:
            # The UI preview and export have already been published. The final
            # writer needs this selected result's terminal record, not a live
            # saved-row progress count. Exploratory tools still return early.
            await self.complete_sql_results(frame_ids=[outcome.frame_id])
            self.result_pages.refresh_sql_result(outcome.result)
            frame = self.frames[outcome.frame_id]
            outcome.text = model_tool_content(name, outcome.result, args, max_rows=self.model_rows)
            for hint in outcome.result.get("review_hints", []):
                outcome.text += "\n" + hint
            note = display_note(frame, self.model_rows)
            if note:
                outcome.text += "\n" + note
            outcome.summary = f"{name}：{total_text(frame)}" + ("（与前面执行过的同一条 SQL，直接复用结果）" if outcome.diagnosis_reused else "")
            outcome.extra["answer_markdown"] = f"查询已完成，{total_text(frame)}。"
            self.last_submission = dict(outcome.extra)
            self.bound_outcome(name, outcome)
            if self.on_frame is not None:
                saved = self.on_frame(frame)
                if inspect.isawaitable(saved):
                    await saved
        outcome = self.bound_outcome(name, outcome)
        frame = self.frames.get(outcome.frame_id)
        if frame is not None and frame.truncation_kind == "shards":
            source = self.scope.resolve(frame.source_id)
            dialect = getattr(source._handle, "sqlglot_dialect", None)
            self._offer_date_recovery(outcome, source, frame.sql, dialect,
                                      "原日期统计无法核对分片，可以改用逐分片日期计数。")
        if self.documents is not None and self.documents.has_documents and name in {"run_sql", "run_sql_base", "submit_final_sql"} and outcome.ok and isinstance(outcome.result, dict):
            source = self.scope.resolve(args.get("db_id"))
            dialect = getattr(getattr(source, "_handle", None), "sqlglot_dialect", None)
            self.document_entities.remember(source, args.get("sql", ""), outcome.result, self.model_rows, dialect, outcome.text)
        return outcome

    def bound_outcome(self, name: str, outcome: ToolOutcome) -> ToolOutcome:
        frame = self.frames.get(outcome.frame_id)
        note = display_note(frame, self.model_rows) if outcome.ok and frame is not None and name in {
            "run_sql", "run_sql_base", "submit_final_sql", ES_DATE_COUNT} else ""
        if note and isinstance(outcome.result, dict):
            outcome.result["display_note"] = note
        with timing_stage("serialization"):
            outcome.text = self.bound_text(name, outcome.text, outcome.result)
        if outcome.frame_id and outcome.text.startswith("Tool result page: "):
            receipt = json.loads(outcome.text.splitlines()[0][len("Tool result page: "):])
            self.frames[outcome.frame_id].result_id = receipt["result_id"]
        return outcome

    @staticmethod
    async def _python_io(function, *args, **kwargs):
        """Keep staging/output files alive until an already-started IO finishes."""
        task = asyncio.create_task(run_in_pool("python", function, *args, **kwargs))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.shield(task)
            raise

    async def tool_run_python(self, code: str, input_ids: list[str]) -> ToolOutcome:
        """Read selected scoped snapshots; report terminal partial inputs plainly."""
        python_run_id = "python_" + uuid4().hex
        report = {"python_run_id": python_run_id, "code": code, "inputs": [], "outputs": []}
        workspace = self.python_workspace
        result = None
        try:
            if workspace is None or not workspace.available:
                raise PermissionError("Python workspace is unavailable on this host")
            if not isinstance(code, str) or not code.strip():
                raise ValueError("code must be non-empty Python source")
            if not isinstance(input_ids, list) or any(not isinstance(value, str) for value in input_ids):
                raise ValueError("input_ids must be a list of saved result IDs")
            if self.ask_first and self.query_refusals < MAX_ASK_REFUSALS:
                self.query_refusals += 1
                raise PermissionError(ASK_FIRST_GUIDANCE)
            canonical, aliases = [], {}
            for value in input_ids:
                frame = self.frames.get(value)
                result_id = frame.result_id if frame else value
                if not result_id:
                    raise ValueError("The selected frame has no complete saved input")
                if result_id not in canonical:
                    canonical.append(result_id)
                aliases.setdefault(result_id, value)
            await self.complete_sql_results(frame_ids=(), result_ids=canonical)
            self._used_result_ids.update(canonical)
            maximum = int(getattr(workspace, "config", {}).get("max_input_bytes", 512 * 1024**2))
            with tempfile.TemporaryDirectory(prefix="rubik-python-inputs-") as directory:
                prepared, used = [], 0
                for result_id in canonical:
                    item = await self._python_io(self.result_pages.materialize_input, result_id, Path(directory), max_bytes=maximum-used)
                    used += item.pop("size_bytes")
                    item["id"] = aliases[result_id]
                    prepared.append(item)
                report["inputs"] = [{"id": item["id"], "row_count": item["row_count"], "loaded_row_count": 0, "columns": item["columns"],
                                      "completeness": item.get("completeness"), "notice": item.get("notice")} for item in prepared]
                report["input_notices"] = [item["notice"] for item in prepared if item.get("notice")]
                task = asyncio.create_task(run_in_pool("python", workspace.run, code, prepared))
                try:
                    result = await asyncio.shield(task)
                except asyncio.CancelledError:
                    workspace.cancel()
                    # The process still owns these input files until its backend
                    # has observed cancellation and joined its process tree.
                    result = await asyncio.shield(task)
                    raise
            for key in ("stdout", "stderr", "traceback", "elapsed_ms", "startup_elapsed_ms", "code_elapsed_ms", "peak_memory_bytes", "termination_reason", "returncode"):
                if key in result:
                    report[key] = result[key]
            loaded = {item["id"]: item["row_count"] for item in result.get("inputs", [])}
            for item in report["inputs"]:
                item["loaded_row_count"] = loaded.get(item["id"], 0)
            for output in result.get("outputs", []):
                def rows():
                    with Path(output["path"]).open(encoding="utf-8") as file:
                        for line in file:
                            row = json.loads(line)
                            if not isinstance(row, list) or len(row) != len(output["columns"]):
                                raise ValueError("Python output must contain complete positional rows matching its columns")
                            yield row
                saved = await self._python_io(self.result_pages.capture_sql_rows, "run_python", output["columns"], rows(),
                                              input_completeness=prepared)
                if saved["row_count"] != output["row_count"]:
                    raise ValueError("Python output is incomplete; no sampled table was published")
                text = self.result_pages.bound("run_python", _dump(saved), saved)
                result_id = json.loads(text.splitlines()[0][len("Tool result page: "):])["result_id"]
                frame_id = "frame_" + uuid4().hex
                columns = list(saved["columns"])
                preview = [[row.get(column) for column in columns] for row in saved["rows"][:self.frame_max_rows]]
                while preview and len(_dump({"columns": columns, "rows": preview}).encode()) > self.frame_max_bytes:
                    preview = preview[:len(preview)//2]
                frame = Frame(frame_id, "__python__", "", columns, preview, saved["row_count"],
                              bool(saved["truncated"]) or len(preview) < saved["row_count"], int(result.get("elapsed_ms") or 0),
                              row_count_exact=saved["row_count_exact"], count_status=saved["count_status"],
                              row_count_lower_bound=saved["row_count"], rows_truncated=len(preview) < saved["row_count"],
                              truncated_cells=saved["truncated_cells"], preview_row_count=len(preview), observed_row_count=saved["row_count"],
                              kind="python", result_id=result_id, python_name=output["name"], python_run_id=python_run_id,
                              input_ids=canonical, python_scope=self.result_pages._scope(), completeness=saved.get("completeness"),
                              possibly_truncated=bool(saved.get("possibly_truncated")),
                              truncation_kind=saved.get("truncation_kind"), truncation_limit=saved.get("truncation_limit"),
                              value_accuracy=dict(saved.get("value_accuracy") or {}),
                              source_result_notice=saved.get("source_result_notice"))
                self.frames[frame_id] = frame
                from .completeness import completeness_notice
                output_notice = completeness_notice(frame.completeness)
                output = {**output, "completeness": frame.completeness, "notice": output_notice,
                          "result_id": result_id, "source_result_meta": dict(frame.completeness.get("source_bounds") or {})}
                if self.on_python_export is not None:
                    try:
                        exported = self.on_python_export(frame_id, output)
                        if inspect.isawaitable(exported):
                            export_task = asyncio.ensure_future(exported)
                            try:
                                exported = await asyncio.shield(export_task)
                            except asyncio.CancelledError:
                                await asyncio.shield(export_task)
                                raise
                        frame.export_id = exported["export_id"]
                    except Exception:
                        frame.export_error = "Python 完整结果导出失败"
                if self.on_frame is not None:
                    recorded = self.on_frame(frame)
                    if inspect.isawaitable(recorded):
                        await recorded
                report["outputs"].append({"name": output["name"], "columns": columns, "row_count": frame.row_count,
                                          "frame_id": frame_id, "result_id": result_id, "export_id": frame.export_id,
                                          "export_error": frame.export_error,
                                          "completeness": frame.completeness, "notice": output_notice,
                                          "source_result_meta": output["source_result_meta"],
                                          "shown": output.get("shown") is True,
                                          "preview": preview[:self.model_rows]})
            failed = (bool(result.get("traceback")) or result.get("returncode", 0) != 0
                      or result.get("termination_reason") not in (None, "", "completed", "success")
                      or any(output.get("export_error") for output in report["outputs"]))
            if not failed:
                for output in report["outputs"]:
                    self.frames[output["frame_id"]].python_success = True
                previous = self.frames.get((self.last_submission or {}).get("main_frame_id") or "")
                shown = [output for output in report["outputs"] if output["shown"]]
                # A helper never replaces an explicitly submitted SQL answer.
                if shown and (self.last_submission is None or previous is not None and previous.kind == "python"):
                    frame = self.frames[shown[-1]["frame_id"]]
                    self.last_submission = {"main_frame_id": frame.frame_id, "followups": [], "chart": None,
                                            "answer_markdown": f"分析已完成，{total_text(frame)}。"}
            return ToolOutcome(_dump(report), "Python 执行失败" if failed else "Python 执行完成", not failed,
                               error="python_error" if failed else None, result=report, extra={"python_run": report})
        except asyncio.CancelledError:
            if workspace is not None and hasattr(workspace, "cancel"):
                workspace.cancel()
            raise
        except Exception as exc:
            report["error"] = str(exc)
            report["validation_reason"] = format_validation_error(exc, submitted={"code": code, "input_ids": input_ids})
            return ToolOutcome(_dump(report), "Python 执行失败", False, error="python_error", result=report, extra={"python_run": report})
        finally:
            if result is not None:
                workspace.release(result)

    def bound_text(self, name: str, text: str, result: Any = None) -> str:
        # A short head/tail rendering can omit rows even below the byte envelope.
        # Expose those original rows through the same pager, not only large text.
        sql_result = name in {"run_sql", "run_sql_base", "submit_final_sql", ES_DATE_COUNT}
        omitted_rows = (sql_result
                        and isinstance(result, dict) and isinstance(result.get("rows"), list)
                        and len(result["rows"]) > self.model_rows)
        from ..documents.tools import DOCUMENT_TOOL_NAMES
        return self.result_pages.bound(name, text, result, force=omitted_rows or name in DOCUMENT_TOOL_NAMES,
                                       initial_limit=self.model_rows if sql_result else None,
                                       display_note=result.get("display_note", "") if sql_result and isinstance(result, dict) else "")

    async def _dispatch(self, name: str, args: dict[str, Any]) -> ToolOutcome:
        if name not in _SOURCE_QUERY_TOOLS:
            return await self._call(name, args)
        try:
            source = self.scope.resolve(args.get("db_id"))
        except (TypeError, ValueError, LookupError, PermissionError):
            return await self._call(name, args)
        lock = self._sql_locks.setdefault(source.id, asyncio.Lock())
        from ..dashboard.progress import SQL_TOOL
        guard = SQL_TOOL.get()
        borrowed = guard is not None and getattr(guard, "owns_source", False) and guard.source is source
        if not borrowed:
            with timing_stage("tool_serial_wait"):
                await lock.acquire()
        try:
            if source.id in self.connection_failures:
                return copy.deepcopy(self.connection_failures[source.id])
            # Read-only operations can retry before any result was published.
            # A temporary-table operation may have already changed its session.
            retry_delays = (0.25, 0.5) if name != "save_sql_as_table" else ()
            for delay in (*retry_delays, None):
                try:
                    outcome = await self._call(name, args)
                except Exception as exc:
                    from ..hb.database.elasticsearch.auth import BasicAuthBlocked
                    from ..hb.database.net.errors import driver_errors

                    stopped = next((error for error in driver_errors(exc) if isinstance(error, BasicAuthBlocked)), None)
                    if stopped is not None:
                        from rubiksql_hb.redaction import public_error_text

                        outcome = self._basic_auth_failure(public_error_text(stopped.message))
                    else:
                        failure = connection_failure(exc)
                        if failure is None:
                            raise
                        outcome = self._connection_failure(failure)
                if outcome.error != "source_connection_transient" or delay is None:
                    break
                from .facts import CURRENT
                if (facts := CURRENT.get()) is not None:
                    facts.record("action", kind="source_connection_retry", source_id=source.id,
                                 message=outcome.summary, wait_seconds=delay)
                with timing_stage("connection_retry"):
                    await asyncio.sleep(delay)
            if outcome.error in {"source_unreachable", "source_auth"}:
                self.connection_failures[source.id] = copy.deepcopy(outcome)
            if self.ask_first and outcome.ok:
                outcome.text += "\n" + ASK_FIRST_GUIDANCE + " 本次查询已执行，请按用户的要求先确认口径再继续。"
            return outcome
        finally:
            if not borrowed:
                lock.release()

    @staticmethod
    def _basic_auth_failure(message: str) -> ToolOutcome:
        result = {"error": message, "code": "source_auth", "retryable": False}
        return ToolOutcome(_dump(result), message, False, error="source_auth", result=result,
                           extra={"source_auth_stop": True})

    @staticmethod
    def _connection_failure(failure: str = "permanent") -> ToolOutcome:
        if failure == "transient":
            result = {"error": "本次数据源连接暂时中断或超时。可再次调用查询或改用其他已授权的数据源。",
                      "code": "source_connection_transient", "retryable": True}
            return ToolOutcome(_dump(result), "数据源连接暂时中断", False, error=result["code"], result=result)
        result = {
            "error": "数据库不可达：连接失败或认证未通过，本次回答无法查询该数据源。"
                     "本次回答中不要修改 SQL、改查其他表、缩小查询或重试连接；"
                     "对该数据源的后续 SQL 调用会直接返回此结果，不会重新连接。",
            "code": "source_unreachable",
            "retryable": False,
        }
        return ToolOutcome(_dump(result), "数据库不可达，本次回答停止查询该数据源", False,
                           error="source_unreachable", result=result)

    @staticmethod
    def connection_failure_sources(scope: Scope, transcript: list[dict[str, Any]]) -> set[str]:
        """Read the existing answer-scoped failures before a scope can reconnect."""
        failed: set[str] = set()
        calls: dict[str, str] = {}
        for message in transcript:
            if message.get("role") == "assistant":
                for call in message.get("tool_calls", []):
                    function = call.get("function", {})
                    if function.get("name") not in _SOURCE_QUERY_TOOLS:
                        continue
                    try:
                        args = json.loads(function.get("arguments", "{}"))
                        source = scope.resolve(args.get("db_id"))
                    except (TypeError, ValueError, LookupError, AttributeError):
                        continue
                    calls[call.get("id", "")] = source.id
            elif message.get("role") == "tool" and message.get("tool_call_id") in calls:
                try:
                    result = json.loads(message.get("content", ""))
                except (TypeError, ValueError):
                    continue
                if isinstance(result, dict) and result.get("code") == "source_unreachable" and result.get("retryable") is False:
                    failed.add(calls[message["tool_call_id"]])
        return failed

    def restore_connection_failures(self, transcript: list[dict[str, Any]]) -> None:
        """Clarification resumes share the original answer's failure cache via its transcript."""
        for source_id in self.connection_failure_sources(self.scope, transcript):
            self.connection_failures[source_id] = self._connection_failure()

    def _offer_date_recovery(self, outcome: ToolOutcome, source, sql: str, dialect: str | None, summary: str) -> bool:
        if (source.kind != "elasticsearch" or source.id in self._offered_date_recovery
                or not dialect or not can_offer_date_count(sql, dialect)):
            return False
        self._offered_date_recovery.add(source.id)
        outcome.summary = summary
        outcome.text += ("\n若原问题只需要在同一索引或别名上按同一日期范围和时区进行文档计数，"
                         "请调用 es_count_by_date 并在成功后调用 finish。保留原过滤条件和统计口径。"
                         "若工具无法表达任一条件，请如实说明查询未完成。")
        outcome.extra["source_query_alternative"] = True
        return True

    async def _es_date_count(self, *, table: str, timestamp_field: str, start: str, end: str,
                             group_by_day: bool, db_id: str | None = None,
                             time_zone: str | None = None, day_column: str = "day") -> ToolOutcome:
        from rubiksql_hb.redaction import public_error_text
        from ..hb.database.elasticsearch.auth import BasicAuthBlocked
        from ..hb.database.elasticsearch.client import EsTimeout
        from ..hb.database.elasticsearch.date_counts import count_documents_by_date
        from ..hb.database.elasticsearch.errors import EsError
        from ..hb.database.net.errors import AuthRejected, ConnectError

        source = self.scope.resolve(db_id)
        if self.ask_first and self.query_refusals < MAX_ASK_REFUSALS:
            self.query_refusals += 1
            raise PermissionError(ASK_FIRST_GUIDANCE)
        relation = await self.threads.run(visible_date_field, source, table, timestamp_field)
        if relation is None:
            raise ValueError("请选择本次问答可见的确切 Elasticsearch 索引或别名及其日期字段。")
        if not isinstance(day_column, str) or not re.fullmatch(r"[^\W\d]\w{0,63}", day_column) or day_column == "n":
            raise ValueError("自然日列名须是有效字段名，且不能与计数列 n 相同。")
        handle = await source.handle(self.threads)
        cancelled = threading.Event()

        def check() -> None:
            if cancelled.is_set():
                raise asyncio.CancelledError()

        watch = Stopwatch()
        try:
            rows = await self.threads.run(count_documents_by_date, handle.runtime, relation.name, timestamp_field, start, end,
                                          group_by_day=group_by_day, time_zone=time_zone, check=check)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        except (EsError, EsTimeout, AuthRejected, ConnectError) as exc:
            if isinstance(exc, BasicAuthBlocked):
                return self._basic_auth_failure(public_error_text(exc.message, secrets=handle.secrets))
            detail = public_error_text(getattr(exc, "diagnostic", None) or str(exc), secrets=handle.secrets)
            result = {"error": detail}
            outcome = ToolOutcome(_dump(result), detail, False, error="tool_error", result=result)
            if isinstance(exc, AuthRejected):
                self.connection_failures[source.id] = copy.deepcopy(outcome)
            if source.id in self._offered_date_recovery and not isinstance(exc, AuthRejected):
                outcome.extra["source_recovery_exhausted"] = True
            return outcome

        columns = [day_column, "n"] if group_by_day else ["n"]
        positional = ([row["day"], row["n"]] for row in rows) if group_by_day else ([row["n"]] for row in rows)
        saved = await self.threads.run_save(self.result_pages.capture_sql_rows, ES_DATE_COUNT, columns, positional, source_id=source.id)
        if not (saved.get("completeness") or {}).get("complete") or saved["row_count"] != len(rows):
            detail = "完整日期计数无法保存，未发布部分结果。请缩小日期范围。"
            return ToolOutcome(_dump({"error": detail}), detail, False, error="tool_error")
        frame_id = "frame_" + uuid4().hex
        preview = [[row[column] for column in columns] for row in saved["rows"][:self.frame_max_rows]]
        while preview and len(_dump({"columns": columns, "rows": preview}).encode()) > self.frame_max_bytes:
            preview = preview[:len(preview) // 2]
        await self.threads.run_save(self.result_pages.bind_sql_frame, saved, frame_id,
                                    preview={"frame_preview_row_count": len(preview)})
        frame = Frame(frame_id, source.id, "", columns, preview, len(rows), len(preview) < len(rows), int(watch.ms),
                      kind=ES_DATE_COUNT, row_count_lower_bound=len(rows), rows_truncated=len(preview) < len(rows),
                      preview_row_count=len(preview), observed_row_count=len(rows), completeness=saved["completeness"])
        self.frames[frame_id] = frame
        outcome = self.bound_outcome(ES_DATE_COUNT, ToolOutcome(
            _dump({"columns": columns, "rows": preview[:self.model_rows], "row_count": len(rows)}),
            "日期计数已完成", frame_id=frame_id, result=saved))
        if self.on_export is not None:
            try:
                exported = self.on_export(source, frame_id, "")
                if inspect.isawaitable(exported):
                    exported = await exported
                frame.export_id = exported["export_id"]
            except Exception:
                frame.export_error = "完整日期计数导出未启动，请重新打开此结果后导出"
        if self.on_frame is not None:
            recorded = self.on_frame(frame)
            if inspect.isawaitable(recorded):
                await recorded
        outcome.extra = {"main_frame_id": frame_id, "followups": [], "chart": None,
                         "answer_markdown": f"日期计数已完成，{total_text(frame)}。"}
        self.last_submission = dict(outcome.extra)
        return outcome

    async def _call(self, name: str, args: dict[str, Any]) -> ToolOutcome:
        if name == ES_DATE_COUNT:
            try:
                return await self._es_date_count(**args)
            except (TypeError, ValueError, LookupError, PermissionError) as exc:
                feedback = format_validation_error(exc, submitted=args)
                return ToolOutcome(_dump({"error": feedback}), feedback[:160], False, error="bad_args")
        if name not in DEFAULT_TOOLS and name not in PRODUCT_TOOLS:
            return ToolOutcome(_dump({"error": f"unknown tool: {name}"}), "未知工具", False, error="unknown_tool")
        if name in PRODUCT_TOOLS:
            try:
                if name == "calculate":
                    result = calculate(**args)
                    if result["ok"]:
                        return ToolOutcome(_dump(result), "算式计算", result=result)
                    if result["error"]["code"] == "bad_args":
                        return ToolOutcome(_dump(result), "算式计算", False, error="bad_args", result=result)
                    return ToolOutcome(_dump(result), "算式计算", False, error="calculation_failed", result=result)
                if name == "ask_user":
                    return self.tool_ask_user(**args)
                return await self._tool_finish_async(**args)
            except (TypeError, ValueError, LookupError, PermissionError) as exc:
                feedback = format_validation_error(exc, submitted=args)
                return ToolOutcome(_dump({"error": feedback}), feedback[:160], False, error="bad_args")
        size_task = None
        try:
            params = dict(args)
            source = self.scope.resolve(params.get("db_id"))
            params["db_id"] = source.id
            served = self.served_rules.setdefault(source.id, set())
            if name == "get_rules" and served:
                params["exclude_ids"] = sorted(key[3:] for key in served if key.startswith("id:"))
            function = getattr(main_tools, name)
            if "session_id" in inspect.signature(function).parameters:
                params["session_id"] = self._session(source.id)
            if name == "get_tab_info" and "table" in params and "table_name" not in params:
                # 模型常把参数名写成 table：照收，不为一个参数名白费一步
                params["table_name"] = params.pop("table")
            for key in ("table_name",):
                if key in params and name != "save_sql_as_table":
                    matches = source.match_visible(params[key])
                    if len(matches) == 1:
                        params[key] = relation_id(matches[0])
                    elif source.is_denied(params[key]):
                        return ToolOutcome(_dump({"error": "table is outside the permitted scope"}), "没有表权限", False, error="permission_denied")
            sql = params.get("sql")
            dialect: str | None = None
            size_evidence = None
            sql_hints = []
            if name == "search_values":
                # The live fallback needs the same source handle as SQL tools,
                # including when this is the first data access in a question.
                await source.handle(self.threads)
            if name in {"run_sql", "run_sql_base", "save_sql_as_table", "submit_final_sql"}:
                with timing_stage("connection"):
                    handle = await source.handle(self.threads)
                dialect = handle.sqlglot_dialect
                allowed = set(source.allowed_tables)
                guard_sql = sql
                if name in {"run_sql", "save_sql_as_table"} and local_file(source.kind):
                    temps = main_tools.list_temp_tables(source.id, self._session(source.id))
                    allowed.update(temps)
                    if temps:
                        import sqlglot
                        from sqlglot import exp
                        statement = sqlglot.parse_one(sql, read="sqlite")
                        for table in statement.find_all(exp.Table):
                            if table.db == "sess" and table.name in temps:
                                table.set("db", None)
                        guard_sql = statement.sql(dialect="sqlite")
                kd = get_kind(source.kind)
                connection = getattr(getattr(source, "spec", None), "connection", None) or {}
                from ..sources.identifier_case import source_case
                if kd.sql.identifier_case == "mysql-server":
                    connection = {**connection, "lower_case_table_names": 1 if source_case(source) == "insensitive" else 0}
                with timing_stage("precheck"):
                    guard = check_sql(guard_sql, traits=kd.sql, connection=connection, label=kd.label,
                                      allowed_tables=allowed, denied_tables=source.effective_denied, max_rows=self.frame_max_rows)
                if not guard.ok:
                    return ToolOutcome(_dump({"error": guard.error}), guard.error or "SQL 被拒绝", False, error=guard.code or "rejected", diagnosis_rejection_stage="guard")
                if getattr(guard, "execution_sql", None) is not None:
                    sql = params["sql"] = guard.execution_sql
                    sql_hints.append("表名前的 catalog 与当前连接一致，使用同一对象的 schema.table 写法。")
                if not local_file(source.kind):
                    install_preview_timeout(source, handle)
                    async def probe_execute(query, timeout_s, *, explain=False):
                        with timing_stage("explain" if explain else "trial"):
                            return await self.threads.run(execute_external_probe, source, query, timeout_s, explain=explain)
                if local_file(source.kind) and name != "save_sql_as_table" and probe_target(sql, dialect) is not None:
                    params["timeout_s"] = min(20.0, float(params.get("timeout_s") or sql_timeout_s(source, name)))
                if name == "run_sql":
                    with timing_stage("precheck"):
                        type_hint = await self.threads.run(review_types, sql, dialect, source.column_type)
                        repeat_hint = review_repeats(sql, dialect, self.executed_sql.get(source.id, {}))
                    sql_hints.extend(hint for hint in (type_hint, repeat_hint) if hint)
                # Only use the product guard to check authorization. Its LIMIT
                # rewriting is intentionally not applied to restored main SQL.
                if name in {"run_sql", "run_sql_base", "submit_final_sql"}:
                    normal = sql_timeout_s(source, name)
                    if local_file(source.kind):
                        normal = min(normal, float(source.sql_timeout_s))
                    requested = params.get("timeout_s", min(20.0, normal) if name == "run_sql" and local_file(source.kind) else normal)
                    if isinstance(requested, bool) or not isinstance(requested, (int, float)) or not 0 < requested < float("inf"):
                        raise ValueError("timeout_s 必须是大于 0 的有限秒数")
                    params["timeout_s"] = min(float(requested), normal)
            reuse_key = (source.id, sql.strip()) if name in {"run_sql_base", "submit_final_sql"} and isinstance(sql, str) else None
            candidate = None
            if reuse_key is not None and reuse_key not in self.base_results:
                candidate = self._run_sql_results.get(reuse_key)
                if candidate is not None:
                    try:
                        candidate = copy.deepcopy(candidate)
                        candidate = self.result_pages.refresh_sql_result(candidate, complete_only=True)
                    except (OSError, sqlite3.Error, ValueError, LookupError):
                        candidate = None  # 保存结果不可读时，仍按原路径执行。
                    if candidate is not None:
                        self.base_results[reuse_key] = candidate
            reused = reuse_key is not None and reuse_key in self.base_results
            capture_submission = getattr(self, "capture_sql_submission", None)
            if capture_submission is not None and name in {"run_sql", "run_sql_base", "save_sql_as_table", "submit_final_sql"}:
                # Capture the effective, authorized parameters before any
                # execution await: timeouts/cancellation may never yield a frame.
                await capture_submission(name, params, reused=reused)
            sql_watch = Stopwatch()
            if reused:
                with timing_stage("result_reuse"):
                    result = copy.deepcopy(self.base_results[reuse_key])
                    if candidate is None:
                        self.result_pages.refresh_sql_result(result)
                    if name == "submit_final_sql":
                        result["final"] = True
            else:
                if name in DATA_TOOLS and not local_file(source.kind):
                    # Advisory probes and the real cursor start together only
                    # when a source execution is needed. Reuse issues neither.
                    size_task = asyncio.create_task(self.size_probe.before_sql(source, sql, dialect, probe_execute))
                with bind_source(source, self.embed, self.owner, self.run_descriptions, self.run_synonyms, self.run_examples):
                    if name in KNOWLEDGE_TOOLS:
                        options = None
                        if name == "get_db_info":
                            order = self.catalog_orders.setdefault(source.id, tuple(sorted(self.retrieved_tables.get(source.id, ()))))
                            options = {"priority_tables": order, "column_budget": self.catalog_column_characters,
                                       "first_catalog": source.id not in self.catalog_sent}
                        if name in {"get_db_info", "get_tab_info"} and not local_file(source.kind):
                            names = {relation_id(t): source.relation_name(t) for t in source.visible_tables}
                            options = {**(options or {}), "table_observation":
                                       lambda ref: self.size_probe.table_info(source, names.get(ref, ref))}
                        result = await self.threads.run(read_knowledge, name, params, catalog_options=options)
                        if name == "get_db_info" and not result.get("error"):
                            self.catalog_sent.add(source.id)
                    else:
                        if name in {"run_sql", "run_sql_base", "submit_final_sql"}:
                            from rubiksql_hb.tools.sql import capture_sql_result
                            from .result_save_concurrency import background_save_slot
                            loop = asyncio.get_running_loop()
                            ready = loop.create_future()
                            def publish(preview):
                                def deliver():
                                    if not ready.done():
                                        ready.set_result(preview)
                                loop.call_soon_threadsafe(deliver)
                            with capture_sql_result(
                                    lambda columns, rows: self.result_pages.capture_sql_rows(
                                        name, columns, rows, on_preview=publish, sql=sql, source_id=source.id,
                                        background_slot=lambda: background_save_slot(
                                            source, (self.owner, tuple(sorted(source.allowed_tables))), source._open_cancelled)),
                                    cancelled=source._open_cancelled.is_set):
                                from ..dashboard.progress import driver_execution, native_source_wait
                                @wraps(function)
                                def execute_sql():
                                    with (native_source_wait() if source.kind == "elasticsearch" else nullcontext()), driver_execution(params["timeout_s"]):
                                        return function(**params)
                                task = asyncio.create_task(self.threads.run_save(execute_sql))
                                self._sql_background.add(task)
                                self._sql_source_tasks[source.id] = task
                                def settled(done):
                                    self._sql_background.discard(done)
                                    if self._sql_source_tasks.get(source.id) is done:
                                        self._sql_source_tasks.pop(source.id, None)
                                    if not done.cancelled():
                                        done.exception()
                                    self.refresh_sql_frames()
                                    for result_id, pending_task in list(self._sql_result_tasks.items()):
                                        if pending_task is done:
                                            self._sql_result_tasks.pop(result_id, None)
                                task.add_done_callback(settled)
                                try:
                                    done, _ = await asyncio.wait({task, ready}, return_when=asyncio.FIRST_COMPLETED)
                                    result = await task if task in done else ready.result()
                                finally:
                                    if not ready.done():
                                        ready.cancel()
                            if getattr(result, "sql_result_id", None) and not task.done():
                                self._sql_result_tasks[result.sql_result_id] = task
                        else:
                            result = await self.threads.run(function, **params)
                if reuse_key is not None and isinstance(result, dict) and "rows" in result and not result.get("error"):
                    self.base_results[reuse_key] = copy.deepcopy(result)
                    self.base_results[reuse_key].pop("final", None)
                if name == "run_sql" and getattr(result, "sql_result_id", None) and not result.get("error"):
                    self._run_sql_results[(source.id, sql.strip())] = copy.deepcopy(result)
            sql_ms = sql_watch.ms
            if name in {"get_rules", "get_examples", "expand_examples", "search_columns", "search_values", "query_knowledge"}:
                self._remember_retrieved_tables(source, result)
            if name == "get_rules" and isinstance(result, list):
                result = [r for r in result if not isinstance(r, dict) or r.get("error")
                          or ("id:" + str(r.get("virtual_id") or "") not in served
                              and "title:" + str(r.get("title") or "") not in served)]
                for row in result:
                    if isinstance(row, dict) and not row.get("error"):
                        if row.get("virtual_id"):
                            served.add("id:" + str(row["virtual_id"]))
                        if row.get("title"):
                            served.add("title:" + str(row["title"]))
            public_source_failure = result.pop("_public_source_failure", None) if isinstance(result, dict) else None
            source_recovery_exhausted = result.pop("_source_recovery_exhausted", False) if isinstance(result, dict) else False
            error = result.get("error") if isinstance(result, dict) else next((r.get("error") for r in result if isinstance(r, dict) and r.get("error")), None) if isinstance(result, list) else None
            if isinstance(result, dict) and result.pop("_basic_auth_stop", False) and error:
                return self._basic_auth_failure(str(error))
            if size_task is not None:
                decision = await asyncio.shield(size_task)
                size_evidence = decision.evidence
                if decision.error:
                    return ToolOutcome(_dump({"error": decision.error, "size_probe": size_evidence}),
                                       decision.error[:160], False, error="rejected", diagnosis_rejection_stage="sql_review")
            table_rows = getattr(source, "table_row_count", None) if source.kind == "elasticsearch" else None
            if name == "run_sql" and dialect is not None and not error:
                hints = await self.threads.run(review_hints, sql, dialect, source.column_type,
                                               kind=source.kind, table_rows=table_rows)
            elif (name in {"run_sql_base", "submit_final_sql"} and source.kind == "elasticsearch"
                  and dialect is not None and not error and "like" in sql.lower()):
                hints = review_hints(sql, dialect, source.column_type, kind=source.kind, table_rows=table_rows)
            else:
                hints = []
            if not error:
                hints.extend(sql_hints)
            if size_evidence:
                hints.extend(decision.hints)
            if hints and isinstance(result, dict):
                result["review_hints"] = hints
            failure = connection_failure(str(error)) if error and name in DATA_TOOLS else None
            if failure == "transient":
                return self._connection_failure(failure)
            if error and name in DATA_TOOLS and source._handle is not None:
                # 核心把驱动错误当结果返回：从未成功建连就出错的才是连接失败（0918-003 §3.2）
                source._handle.note_failure(str(error))
            if failure:
                return self._connection_failure(failure)
            text = _dump(result) if name in KNOWLEDGE_TOOLS else model_tool_content(name, result, params, max_rows=self.model_rows)
            if size_evidence:
                text += "\n<size_probe>" + _dump(size_evidence) + "</size_probe>"
            if hints:
                text += "\n" + "\n".join(hints)
            outcome = ToolOutcome(text=text, result=result,
                                  summary=name, ok=not bool(error), error="tool_error" if error else None)
            if error:
                outcome.summary = (public_source_failure or query_error_summary(error)) if name in DATA_TOOLS else str(error)[:160]
                if source_recovery_exhausted is True:
                    if not self._offer_date_recovery(outcome, source, sql, dialect,
                                                     "原日期统计仍遇到集群负载限制，可以改用逐分片日期计数。"):
                        outcome.extra["source_recovery_exhausted"] = True
                if dialect is not None and looks_like_timeout(str(error)):
                    # 告诉模型实际的时限：SQLite 的探查和最终 SQL 各有 main 的上限，外部库按数据源的 sql_timeout_s
                    seconds = min(float(params.get("timeout_s") or sql_timeout_s(source, name)), sql_timeout_s(source, name))
                    outcome.text += "\n" + TIMEOUT_GUIDANCE.format(seconds=seconds)
                    outcome.extra.update(sql_timeout=True, timeout_s=seconds)
                    if sql:
                        note = note_timeout(sql, dialect, self.timeout_counts.setdefault(source.id, {}), seconds)
                        if note:
                            outcome.text += "\n" + note
            if name == "save_sql_as_table" and not error:
                self._temp_generations[source.id] = self._temp_generations.get(source.id, 0) + 1
            if sql and isinstance(result, dict) and "columns" in result and "rows" in result and not error:
                columns = list(result["columns"])
                from .result_columns import result_column_metadata
                # A ready SQL preview must not wait for the foreground tool pool.
                column_metadata = await self.threads.run_save(result_column_metadata, sql, dialect, columns, source)
                rows = [[row.get(c) for c in columns] if isinstance(row, dict) else list(row) for row in result["rows"]]
                frame_id = "frame_" + uuid4().hex
                # UI frames are a copy. The model receives main's exact result.
                shown = rows[:self.frame_max_rows]
                frame_payload_limit_reached = False
                truncated = bool(result.get("truncated")) or len(shown) < len(rows)
                while shown and len(_dump({"columns": columns, "rows": shown}).encode()) > self.frame_max_bytes:
                    shown = shown[:len(shown)//2]
                    frame_payload_limit_reached = True
                    truncated = True
                # 核心的 SQLite 结果不带耗时：没有就用这次调用实测的时间（复用的结果沿用第一次执行的耗时）
                elapsed = int(result.get("elapsed_ms") or 0) or (self._first_elapsed.get(reuse_key, 0) if reused else max(1, round(sql_ms)))
                if reuse_key is not None and not reused:
                    self._first_elapsed[reuse_key] = elapsed
                if name == "run_sql":
                    self._first_elapsed[(source.id, sql.strip())] = elapsed
                self.frames[frame_id] = Frame(frame_id, source.id, sql, columns, shown,
                    int(result.get("row_count", len(rows))), truncated, elapsed,
                    row_count_exact=bool(result.get("row_count_exact", not result.get("row_limit_reached") and not result.get("payload_limit_reached"))),
                    row_count_lower_bound=result.get("row_count_lower_bound", len(rows)),
                    rows_truncated=bool(result.get("rows_truncated")) or len(shown) < len(rows) or int(result.get("row_count", len(rows))) > len(shown),
                    truncated_cells=int(result.get("truncated_cells") or 0),
                    count_status=str(result.get("count_status", "complete")),
                    count_timeout_seconds=result.get("count_timeout_seconds"),
                    preview_row_count=result.get("preview_row_count", len(rows)),
                    observed_row_count=result.get("observed_row_count", len(rows)),
                    row_limit_reached=bool(result.get("row_limit_reached")),
                    payload_limit_reached=bool(result.get("payload_limit_reached")),
                    frame_payload_limit_reached=frame_payload_limit_reached,
                    possibly_truncated=bool(result.get("possibly_truncated")),
                    truncation_kind=result.get("truncation_kind"),
                    truncation_limit=result.get("truncation_limit"),
                    value_accuracy=dict(result.get("value_accuracy") or {}),
                    column_metadata=column_metadata,
                    source_result_notice=result.get("source_result_notice"),
                    export_sql=result.get("export_sql"), completeness=result.get("completeness"))
                if getattr(result, "sql_result_id", None):
                    bind_task = asyncio.create_task(run_in_pool("saves", self.result_pages.bind_sql_frame, result, frame_id, preview={
                        "frame_preview_row_count": len(shown),
                        "frame_payload_limit_reached": frame_payload_limit_reached,
                    }))
                    try:
                        await asyncio.shield(bind_task)
                    except asyncio.CancelledError:
                        # The worker still owns the result store until binding finishes.
                        await asyncio.shield(bind_task)
                        raise
                    self.frames[frame_id].completeness = result.get("completeness")
                if getattr(result, "sql_result_pending", False):
                    self._sql_frame_results[frame_id] = result
                    self.refresh_sql_frames()
                if name in {"run_sql", "save_sql_as_table"} and self._temp_generations.get(source.id):
                    self.frames[frame_id].session_snapshot_required = True
                    self.frames[frame_id].session_id = self._session(source.id)
                    self.frames[frame_id].session_generation = self._temp_generations[source.id]
                outcome.frame_id = frame_id
                outcome.summary = f"{name}：{total_text(self.frames[frame_id])}" + ("（与前面执行过的同一条 SQL，直接复用结果）" if reused else "")
                if name == "run_sql" and dialect is not None:
                    self.executed_sql.setdefault(source.id, {}).update(remember(sql, dialect, result_summary(columns, shown, self.frames[frame_id].row_count)))
                if name in {"run_sql", "run_sql_base", "submit_final_sql"}:
                    note = display_note(self.frames[frame_id], self.model_rows)
                    if note:
                        outcome.text += "\n" + note
                # Publish the scoped saved-result ID before queuing export.
                # The export thread can then wait on this same store, without
                # delaying the tool's preview or executing another query.
                self.bound_outcome(name, outcome)
            if name == "submit_final_sql" and isinstance(result, dict) and result.get("final") and not error:
                frame = self.frames[outcome.frame_id]
                if self.on_export is not None:
                    try:
                        exported = self.on_export(source, outcome.frame_id, sql)
                        if inspect.isawaitable(exported):
                            exported = await exported
                        frame.export_id = exported["export_id"]
                    except Exception:
                        frame.export_error = "完整导出无法启动，请重新提交查询后重试"
                outcome.extra = {"main_frame_id": outcome.frame_id, "followups": [], "chart": None,
                                 "answer_markdown": f"查询已完成，{total_text(frame)}。"}
                self.last_submission = dict(outcome.extra)
            if outcome.frame_id and self.on_frame is not None:
                saved = self.on_frame(self.frames[outcome.frame_id])
                if inspect.isawaitable(saved):
                    await saved
            if reuse_key is not None:
                outcome.diagnosis_reused = reused
            return outcome
        except asyncio.CancelledError:
            source.cancel_sql()
            raise
        except (TypeError, ValueError, LookupError, PermissionError) as exc:
            if name in DATA_TOOLS and (failure := connection_failure(exc)):
                return self._connection_failure(failure)
            feedback = format_validation_error(exc, submitted=args)
            return ToolOutcome(_dump({"error": feedback}), feedback[:160], False, error="bad_args")
        finally:
            if size_task is not None:
                await asyncio.shield(asyncio.gather(size_task, return_exceptions=True))

    # ---- 产品工具：ask_user / finish（定义见 tool_schemas.py 的 PRODUCT_TOOL_DEFS） ----

    def tool_ask_user(self, question: str, options: list[dict[str, str]], why_it_matters: str, evidence_frame_id: str | None = None) -> ToolOutcome:
        # 模型看到的是 main 原样的查询结果，里面没有结果帧的编号，所以证据由这里选：最近一次非空的查询结果。
        frame = self.frames.get(evidence_frame_id or "")
        if frame is None or frame.row_count == 0:
            frame = next((f for f in reversed(self.frames.values()) if f.row_count > 0), None)
        if self.mode != "documents" and frame is None and not self.ask_first and self.ask_refusals < MAX_ASK_REFUSALS:
            # 打回给模型，用户看不到（循环不发 tool.call / tool.result）。有上限：超过就带着「没有证据」放行。
            self.ask_refusals += 1
            return ToolOutcome(text=NO_EVIDENCE_GUIDANCE, summary="澄清被打回：没有证据", ok=False, error="no_evidence")
        evidence_frame_id = frame.frame_id if frame is not None else None
        clean = [{"title": str(o.get("title", "")).strip(), "description": str(o.get("description", "")).strip()} for o in options if str(o.get("title", "")).strip()]
        if not 2 <= len(clean) <= 4:
            feedback = format_issues([{"loc": ("options",), "type": "value_error",
                                      "msg": "需要 2 到 4 个选项，每个含 title 与 description", "input": options}])
            return ToolOutcome(text=feedback, summary="澄清被打回：选项不合法", ok=False, error="bad_options")
        long_options = [str(index) for index, option in enumerate(clean, 1)
                        if len(option["title"]) > 80 or len(option["description"]) > 200]
        advice = ("澄清选项 " + "、".join(long_options) + " 较长。请考虑缩短标题和说明，同时保留区分选项所需的信息。") if long_options else ""
        return ToolOutcome(text=advice, summary="等待用户确认", extra={"question": question.strip(), "options": clean, "evidence_frame_id": evidence_frame_id, "why_it_matters": why_it_matters.strip()})

    async def _tool_finish_async(self, **args: Any) -> ToolOutcome:
        """Keep finish state on the loop while reading an optional proposal on its worker."""
        description_proposal = args.pop("description_proposal", None)
        outcome = self.tool_finish(**args)
        if self.mode != "documents" and outcome.ok and self.offers_rules and description_proposal is not None:
            description = await self.threads.run(self._description_proposal, description_proposal)
            if description:
                outcome.extra["description_proposal"] = description
        return outcome

    def tool_finish(self, answer_markdown: str, followups: list[str] | None = None, chart: dict[str, Any] | None = None,
                    rule_proposal: dict[str, Any] | None = None, description_proposal: dict[str, Any] | None = None,
                    main_frame_id: str | None = None, citations: list[dict[str, Any]] | None = None,
                    referenced_rule_ids: list[str] | None = None) -> ToolOutcome:
        if not isinstance(answer_markdown, str):
            raise TypeError("answer_markdown 必须是字符串，请修正 finish 参数后重试")
        answer = (answer_markdown or "").strip()
        if not answer:
            feedback = format_issues([{"loc": ("answer_markdown",), "type": "value_error",
                                      "msg": "answer_markdown 不能为空", "input": answer_markdown}])
            return ToolOutcome(text=feedback, summary="答案为空", ok=False, error="empty_answer")
        if main_frame_id is not None:
            selected = self.frames.get(main_frame_id)
            if selected is None or selected.kind != "python" or selected.python_scope != self.result_pages._scope():
                return ToolOutcome(text="main_frame_id 必须是本轮 Python 输出的结果帧", summary="最终结果帧无效", ok=False, error="bad_frame")
            if not selected.python_success:
                return ToolOutcome(text="执行失败的 Python 输出只能作为中间结果查看或继续计算，不能提交为最终结果。", summary="Python 执行未成功", ok=False, error="python_error")
            self.last_submission = {"main_frame_id": main_frame_id}
        clean_followups = [str(f).strip() for f in (followups or []) if str(f).strip()]
        proposal = rule_draft(rule_proposal) if self.offers_rules else None
        outcome = self._finish(answer, clean_followups, None if self.mode == "documents" else chart)
        if outcome.ok and citations is not None:
            if self.documents is None or not self.documents.has_documents:
                raise ValueError("document citations are unavailable in this question scope")
            if not isinstance(citations, list) or any(not isinstance(citation, dict) for citation in citations):
                raise TypeError("citations must be a list of document references")
            outcome.extra["citations"] = citations
        if outcome.ok and referenced_rule_ids is not None:
            allowed = {str(row.get("id")) for row in self.run_rules if isinstance(row, dict) and row.get("id") is not None}
            outcome.extra["referenced_rule_ids"] = [str(value) for value in referenced_rule_ids if str(value) in allowed]
        if outcome.ok and proposal:
            outcome.extra["rule_proposal"] = proposal
        if self.mode != "documents" and outcome.ok and self.offers_rules:
            description = self._description_proposal(description_proposal)
            if description:
                outcome.extra["description_proposal"] = description
        return outcome

    def _description_proposal(self, value: Any) -> dict[str, Any] | None:
        """Resolve a correction against this run's visible knowledge and own override; never write it here."""
        if not isinstance(value, dict) or value.get("kind") not in ("table", "column"):
            return None
        table_ref, description = value.get("table"), value.get("description")
        if not isinstance(table_ref, str) or not isinstance(description, str):
            return None
        table_ref, description = table_ref.strip(), description.strip()[:2000]
        if not table_ref or not description:
            return None
        kind = value["kind"]
        column = value.get("column") if kind == "column" else None
        if kind == "column" and (not isinstance(column, str) or not column.strip()):
            return None
        column = column.strip() if column is not None else None
        try:
            visible = []
            for source in self.scope.sources:
                denied = source._folded_denied()
                visible.extend((source, table) for table in source.visible_tables
                               if not source._selected(table, source.denied, denied))
            matches = [(source, table) for source, table in visible
                       if table_ref in (relation_id(table), source.relation_name(table))]
            if not matches:
                matches = [(source, table) for source, table in visible if source._matches(table, table_ref)]
            if len(matches) != 1:
                return None
            source, table = matches[0]
            table_id = relation_id(table)
            # Host-resolved run descriptions are authoritative for this run and
            # may include an explicit empty value that clears baked metadata.
            for raw in self.run_descriptions:
                if not isinstance(raw, dict):
                    continue
                if (raw.get("source_id") or raw.get("logical_source_id")) not in (None, source.id):
                    continue
                raw_table = raw.get("table_name", raw.get("table"))
                raw_column = raw.get("column_name", raw.get("column"))
                if str(raw_table) not in (table_id, table.name, source.relation_name(table)):
                    continue
                if kind == "column" and str(raw_column or "") != str(column or ""):
                    continue
                if kind == "table" and raw_column not in (None, ""):
                    continue
                return {"source_id": source.id, "kind": kind, "table": table_id,
                        "column": column, "current": raw.get("content", ""),
                        "description": description}
            entity = source.ws.entities.Table if kind == "table" else source.ws.entities.Column
            where = {"name": {"$eq": table_id}} if kind == "table" else {
                "table_name": {"$eq": table_id}, "name": {"$eq": column}}
            rows = source.ws.rows(entity, where, select=["desc"])
            if len(rows) != 1:
                return None
            owner_tag = f"{user_rules.OWNER_TAG_PREFIX}{self.owner}"
            target_tag = user_rules._description_tag({"kind": kind, "table": table_id, "column": column})
            overrides = source.ws.rows(source.ws.entities.Rule, {"db_id": {"$eq": source.id}}, select=["desc", "tags"])
            current = next((row.get("desc") for row in overrides
                            if owner_tag in (row.get("tags") or []) and target_tag in (row.get("tags") or [])),
                           rows[0].get("desc"))
            return {"source_id": source.id, "kind": kind, "table": table_id, "column": column,
                    "current": current, "description": description}
        except Exception:
            # A confirmation proposal is optional; unavailable knowledge must not prevent the answer.
            return None

    def _finish(self, answer: str, clean_followups: list[str], chart: dict[str, Any] | None) -> ToolOutcome:
        self.refresh_sql_frames()
        if self.last_submission is None:
            # 不需要查数据的回答（问候、问能做什么、库里确实没有这类数据）可以直接收尾。
            # 但本轮已经查过数据却不提交，多半是漏了最后一步：先拒一次讲清规则，模型坚持（确实答不了）再放行。
            if self.frames and not self.direct_finish_refused:
                self.direct_finish_refused = True
                return ToolOutcome(text="你在本轮已经查询过数据。回答里要给出库里的数据，就先用 submit_final_sql 提交最终查询再 finish；如果结论是现有数据无法回答这个问题，再次调用 finish 并说明缺什么即可，不要给出未经提交的数字。", summary="finish 被拒绝：查过数据但没有提交", ok=False, error="no_submission")
            return ToolOutcome(text="", summary="已直接回答（没有查询结果）", extra={"main_frame_id": None, "answer_markdown": answer, "followups": clean_followups, "chart": None})
        frame = self.frames.get(self.last_submission.get("main_frame_id") or "")
        extra = {"main_frame_id": self.last_submission.get("main_frame_id"), "answer_markdown": answer, "followups": clean_followups}
        advice = [total_advice(answer, frame)] if frame is not None else []
        try:
            clean_chart = normalize_chart(chart, has_main_frame=frame is not None)
        except ValueError as exc:
            clean_chart = None
            advice.append(str(exc))
            extra["unrenderable_chart"] = chart
        if clean_chart is not None:
            unknown = [c for c in [clean_chart.get("x"), *clean_chart.get("y", [])] if c and c not in frame.columns]
            if unknown:  # 让模型照着真实列名改一次，而不是悄悄丢掉图表
                return ToolOutcome(text=_dump({"error": f"chart 里的列名不在最终结果里：{unknown}；可用列：{list(frame.columns)}"}), summary="图表列名不对", ok=False, error="chart_columns")
        return ToolOutcome(text="\n".join(filter(None, advice)), summary="已提交答案", extra={**extra, "chart": clean_chart})
