"""main setup inside the product's cancellable, versioned initialization job.

Product scheduling and missing-description fallback wrap main's setup. Progress
is emitted for stages that actually run; optional imports are omitted.
"""
from __future__ import annotations

import asyncio
import copy
import json
import math
import logging
import re
import shutil
import threading
import time
from contextlib import contextmanager, nullcontext
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rubiksql_hb.annotations import apply_metadata, merge_metadata
from rubiksql_hb.database_concurrency import DatabaseConcurrency, memory_ceiling
from rubiksql_hb.embedding import application_embedding
from rubiksql_hb.identifiers import RelationIdentifier
from rubiksql_hb.knowledge_profile import enrich_source_knowledge, _failure_code, _failure_note, _ProfileFailure
from rubiksql_hb.register import SourceSchema, reflect_db, _raise_storage_length
from rubiksql_hb.sampling import TableSampler
from rubiksql_hb.schema import normalize_rule_scope
from rubiksql_hb.tools.knowledge import rule_owner
from rubiksql_hb.setup import _verify_knowledge_batch

from ..concurrency.pools import finish_pool_task, pool_observation, run_in_pool, submit_in_pool
from ..hb.chroma_persist import persist_small_collections, prepare_collection_for_write, reset_chroma_system
from ..hb.database.net.steps import StepRecorder
from ..hb.entities import KNOWLEDGE_SCHEMA_VERSION, column_text, entity_set, rule_desc_text, rule_title_text
from ..hb.main_runtime import MainWorkspace
from ..hb.workspace import CHROMA_DIR, open_workspace
from ..sources import SourceSpec, introspect, open_database
from ..sources.introspect import AllTablesFailed
from ..sources.redact import public_error, redact
from ..sources.scope_check import discover_relations
from ..sources.change_signals import read_change_signals
from ..sources.kinds import local_file
from ..storage.db import now_iso
from ..settings import DEFAULT_TABLE_READINGS_MAX_AGE_DAYS
from . import profile
from .activity import ActivityTracker
from .build_cache import BuildCache
from .build_facts import emit as emit_fact, operation as fact_operation, span as fact_span
from .build_notes import (POLICY_SKIP_REASON, denied_columns_notice, filled_description_note, rule_display_label,
                          sampled_message, skipped_object_notice, statistics_notice)
from .checkpoint import fingerprint
from .build_identity import CONFIGURATION_VERSION, require_matching_configuration, source_configuration
from .table_readings import TableReadings, _changed
from .embedding_requests import embed_texts, embedding_endpoint, initial_batch_size, save_progress
from .generation import KNOWLEDGE_GENERATION, engine_build
from .meta import KnowledgeMeta, TableMeta
from .pause import BuildInterrupted, BuildPauseControl, PausableChatClient
from .load_throttle import (LOAD_RECOVERED, PROBE_RECOVERED, DedicatedProbe, LoadThrottle, load_probe)
from .parsers import RuleSpec, parse_descriptions, parse_rules_files, rule_files
from .safety import Schema, filter_import_documents, filter_import_items
from .profile_requests import select_columns
from .reconcile import reconcile_documents
from .rule_vectors import RuleVectorRequests
from .versions import version_dir, workspace_id

Progress = Callable[[str, int, str], None]


async def _build_worker(builder, function, *args, **kwargs):
    def observe(data):
        from ..ids import new_id
        data = dict(data)
        data["started_at"] = datetime.fromtimestamp(data.pop("started"), UTC).isoformat()
        data["ended_at"] = datetime.fromtimestamp(data.pop("ended"), UTC).isoformat()
        emit_fact(builder.observer, getattr(builder, "phase", "build"), "fact.span", id=new_id(),
                  key="builds_thread_pool_queue", status="done", **data)
    source_progress = nullcontext()
    if getattr(getattr(builder, "inp", None), "kind", None) == "elasticsearch":
        from ..hb.database.elasticsearch.client import es_progress
        source_progress = es_progress(builder._es_progress, phase=getattr(builder, "phase", "connect"))
    with pool_observation(observe), source_progress:
        return await finish_pool_task(submit_in_pool("builds", function, *args, **kwargs))


#: 「convert」是任务在构建前把非标准资料转成标准格式的一步（在 JobService 里做，不在 Builder 里）；
#: 只有这次任务真的转换过，它才计入进度权重，让总进度从转换那一格接着走而不是归零。
PHASE_WEIGHTS = [("convert", 10), ("connect", 5), ("introspect", 10), ("import_descriptions", 5), ("statistics", 20),
                 ("profile", 30), ("embedding", 15), ("write", 5), ("verify", 5), ("import_rules", 3), ("publish", 2)]
PHASES = [p for p, _ in PHASE_WEIGHTS]


def statistics_kind(table: dict[str, Any]) -> str:
    """Which one of sampled / exact / skipped a table counts as in the build summary.

    A short sample read the whole table, so it is exact; a table whose sample or
    exact statistics were skipped is skipped, not sampled or exact.
    """
    item = (table.get("knowledge_metadata") or {}).get("statistics", {})
    if item.get("skipped") or (table.get("n_rows") is None and not item.get("sampled")):
        return "skipped"
    return "sampled" if item.get("sampled") and not item.get("exact") else "exact"


def phase_percent(phases: list[str], phase: str, fraction: float) -> int:
    """按各阶段权重把「某阶段完成了几成」折成总进度百分比。"""
    weights = [(p, w) for p, w in PHASE_WEIGHTS if p in phases]
    start = sum(w for p, w in weights if phases.index(p) < phases.index(phase))
    weight = dict(weights)[phase]
    return int(100 * (start + weight * max(0, min(1, fraction))) / sum(w for _, w in weights))
#: 阶段的中文标签：心跳、停滞告警与引擎日志用（web 有一份同义的 phaseLabel）
PHASE_LABELS = {
    "queued": "等待开始", "convert": "转换资料格式", "connect": "准备数据源连接", "introspect": "读取结构与基础统计", "import_descriptions": "导入业务说明",
    "statistics": "采集字段统计", "profile": "整理表和字段说明", "embedding": "生成检索向量", "write": "写入知识库",
    "verify": "校验知识库", "import_rules": "导入规则", "publish": "启用数据库", "rebuild": "重建知识库",
    "completed": "初始化完成", "failed": "失败", "cancelled": "已取消", "pausing": "暂停中", "paused": "已暂停",
}


def allowlist_case_sensitive(kind: str, handle=None) -> bool:
    """白名单采用源名称规则；MySQL 从已打开句柄读取实例观测。"""
    from ..sources import kinds

    from ..sources.identifier_case import handle_case_sensitive
    return handle_case_sensitive(handle, kind)


def embedding_notice(observer, phase, message, payload, items, fresh):
    """Attach source-object identities to a successful shortened-text embedding."""
    if payload.get("code") == "embedding_text_truncated":
        objects, labels = [], []
        for position in payload.get("positions", []):
            row, field, _ = items[fresh[position]]
            identity = {"object_id": row.get("object_id"), "table": row.get("table_name"),
                        "name": row.get("name") or row.get("title"), "vector_field": field}
            objects.append({key: value for key, value in identity.items() if value is not None})
            labels.append(".".join(str(value) for value in (identity["table"], identity["name"]) if value)
                          or str(identity["object_id"] or field))
        payload = {**payload, "objects": objects}
        message += "；截短对象：" + "、".join(labels)
    observer.info(phase, message, **payload)


class BuildObserver:
    """构建过程的观测出口：活动登记、一次性事实（info）与告警（warn）。默认什么都不做，测试与旧调用方不用传。

    进度仍走 ``Builder(progress=...)``；这里只是把「现在在做什么」「值得记一笔的事」交给 JobService 落成事件。
    """

    tracker: ActivityTracker | None = None

    def activity(self, text: str) -> None:
        if self.tracker is not None:
            self.tracker.enter(text)

    def statement(self, summary: str, started: bool = True, elapsed_ms: int | None = None) -> None:
        if self.tracker is not None:
            self.tracker.statement(summary, started, elapsed_ms)

    def waiting(self, text: str | None) -> None:
        if self.tracker is not None:
            self.tracker.waiting(text)

    def info(self, phase: str, message: str, **payload: Any) -> None:
        return None

    def warn(self, phase: str, message: str, **payload: Any) -> None:
        return None

    def fact(self, phase: str, kind: str, data: dict[str, Any]) -> None:
        return None


@dataclass
class BuildInput:
    source_id: str
    kind: str
    spec: SourceSpec
    options: dict[str, Any]
    knowledge_root: Path
    version: int
    embedding_model_id: str
    embedding_model_name: str
    dimension: int
    embed: Callable[[str], list[float]]
    #: 一次调用 = 一个 HTTP 请求，按输入顺序返回；None 时退化为逐条调用 ``embed``
    embed_many: Callable[[list[str]], list[list[float]]] | None
    profile_client: Any | None
    profile_timeout_s: float
    sql_timeout_s: float
    descriptions_dir: Path | None
    rules_path: Path | None
    previous_rules: list[dict[str, Any]]
    generate_descriptions: bool = True
    metadata: dict[str, Any] | None = None
    metadata_path: Path | None = None
    #: 本次任务在构建前转换过资料：进度从「convert」这一格接着算
    converted: bool = False
    #: 默认对话模型（可能没配）：说明里对不上的表名 / 字段名最后问它一次
    chat_client: Any | None = None
    #: 连接观测回调（0918-003）：结构读到了报一次成功；失败由任务服务按分类报
    link: Callable[..., None] | None = None
    checkpoint: Any | None = None
    recheck_structure: bool = False
    defer_transient_profile: bool = False
    #: Live source settings for identity; execution may use frozen job options.
    identity_options: dict[str, Any] | None = None
    reuse_database_readings: bool = True
    readings_max_age_days: float = DEFAULT_TABLE_READINGS_MAX_AGE_DAYS
    previous_version: int | None = None
    embedding_snapshot: Callable | None = None
    embed_snapshot: Callable[[list[str]], list[list[float]]] | None = None
    reading_context: str = ""
    automatic_rebuild: bool = False
    public_descriptions: dict[str, str | None] | None = None
    public_revision: int = 0
    public_signatures: dict[str, str] | None = None
    public_rules: dict[str, dict | None] | None = None
    diagnosis_config: dict[str, Any] | None = None


class BuildCancelled(Exception):
    pass


class NoReadableBuildObjects(Exception):
    """Public reasons for every object that failed to read during this build."""

    def __init__(self, notes, *, code):
        self.code = code
        self.notes = list(notes)
        super().__init__("本次构建没有可用的对象。\n" + "\n".join(self.notes))


@dataclass
class _State:
    handle: Any = None
    schema: Any = None
    batch: SourceSchema | None = None
    relations: tuple[RelationIdentifier, ...] = ()
    ws: Any = None
    rules: list[Any] = field(default_factory=list)
    sampler: Any = None
    table_readings: dict[str, dict[str, Any]] = field(default_factory=dict)
    reading_signatures: dict[str, str] = field(default_factory=dict)
    reading_signals: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Only automatic load yields reuse this in-memory state. A new Builder for
    # pause/restart recovery starts empty and reads fresh source change signals.
    classified_readings: set[str] = field(default_factory=set)
    physical_type_signatures: dict[str, dict[str, str | None]] = field(default_factory=dict)


class Builder:
    def __init__(self, inp: BuildInput, progress: Progress, cancelled: Callable[[], bool], *, observer: BuildObserver | None = None, pause: BuildPauseControl | None = None, retain_workspace: bool = False, retain_source_connection: bool = False) -> None:
        self.inp, self.progress, self.cancelled = inp, progress, cancelled
        self.retain_workspace = retain_workspace
        self.retain_source_connection = retain_source_connection
        self._source_state = None
        self.starter_changed_tables: list[str] | None = None
        #: 连接器建连时判出的引擎管理键（ES 的风味、版本）；构建成功后由任务服务写回连接
        self.connection_updates: dict[str, Any] = {}
        self._completed_workspace = None
        self.checkpoint = inp.checkpoint
        self._interrupted = False
        self.pause = pause
        self._unpause = None
        self._load = None
        self._unload = None
        if pause is not None:
            client = getattr(inp.embed_many or inp.embed, "__self__", None)
            set_pause = getattr(client, "set_pause", None)
            if callable(set_pause):
                set_pause(pause)
        self.observer = observer or BuildObserver()
        self.directory = version_dir(inp.knowledge_root, inp.source_id, inp.version)
        self.entities = entity_set(inp.dimension)
        self.stage_progress = 0
        #: Things that went wrong without stopping the build; the job's final message lists them
        self.warnings: list[str] = []
        self.cache = BuildCache(self.directory.parent)
        self.reading_summary = ""
        self.phase = "connect"
        self.database_concurrency = DatabaseConcurrency(memory_ceiling(), adaptive=True,
            kind=inp.kind, manual_cap=inp.options.get("database_max_concurrency"))
        #: 连接步骤记录器：Hive / Trino 的发现、取票、握手等步骤在这里留痕，逐步转成 info 事件
        self.steps = StepRecorder()
        self._steps_seen = 0
        self._fact_tables: list[str] = []
        self._fact_sql: dict[tuple[int, str], tuple[str, float, str, str | None, str]] = {}
        self._fact_introspect_table: dict[int, str] = {}
        self._unlisten: Callable[[], None] | None = None
        omitted = set()
        if not inp.converted:
            omitted.add("convert")
        if not (inp.descriptions_dir or inp.metadata is not None or inp.metadata_path):
            omitted.add("import_descriptions")
        if not (inp.generate_descriptions and inp.profile_client is not None):
            omitted.add("profile")
        if not (inp.rules_path or inp.previous_rules):
            omitted.add("import_rules")
        self.phases = [p for p in PHASES if p not in omitted]
        # Reconciliation consumes enum samples before statistics. Keep the
        # original registration probes only for that imported-document path.
        self._defer_enum_values = "import_descriptions" not in self.phases

    def _warn_once(self, phase, note, **payload):
        # Report a repeated warning only once per build.
        if note not in self.warnings:
            self.warnings.append(note)
            self.observer.warn(phase, note, **payload)

    @staticmethod
    def _checkpoint_batch(batch):
        """Vectors already have per-item checkpoints; never copy them into state."""
        if batch is None:
            return None
        return {item.name: [{key: value for key, value in row.items()
                            if not key.endswith(("_vec", "_vector"))} for row in value]
                if isinstance(value := getattr(batch, item.name), list) and all(isinstance(row, dict) for row in value)
                else value for item in fields(batch)}

    def _check(self):
        self._check_cancellation()
        if self._load is not None:
            self._load.raise_if_failed()
        if self.pause is not None:
            self.pause.check()

    def _check_cancellation(self):
        if self.cancelled():
            raise BuildCancelled()
        if self._interrupted:
            raise BuildInterrupted()

    def _check_sql(self):
        # Shutdown already drains the current logical observation. Only a user
        # pause forbids its next SQL statement; preserve restart checkpoints.
        if self.cancelled():
            raise BuildCancelled()
        if self._load is not None:
            self._load.raise_if_failed()
        if self.pause is not None:
            self.pause.check()

    def _before_source_statement(self):
        self._check_sql()
        if self._load is not None:
            with fact_span(self.observer, self.phase, "source_load_gate", "waiting"):
                self._load.before_statement()

    def _report(self, phase: str, fraction: float, message: str, *, check: bool = True) -> None:
        """报告进度。``check=False`` 供驱动线程里的回调使用：那里抛出的 BuildCancelled 会被内省的异常包装吞掉，
        取消仍由主协程在下一个阶段边界或下一次常规报告处理。"""
        if check:
            self._check()
        percent = phase_percent(self.phases, phase, fraction)
        self.stage_progress = int(100 * max(0, min(1, fraction)))
        self.phase = phase
        if self._load is not None:
            self._load.set_active(phase in {"introspect", "statistics"})
            if phase not in {"introspect", "statistics"}:
                self.observer.waiting(None)
        self.observer.activity(message)
        self.progress(phase, percent, message)

    def _es_progress(self, data):
        """Feed safe HTTP recovery events into the ordinary job activity stream."""
        if data.get("event") == "request_failed":
            return
        message = data.get("message") or "Elasticsearch 正在处理请求"
        self.observer.activity(message)
        self.progress(self.phase, phase_percent(self.phases, self.phase, self.stage_progress / 100), message)
        self.observer.info(self.phase, message, code="elasticsearch_" + data.get("event", "request"),
                           recovery_in_progress=data.get("event") in {"request_retry", "sample_reduced", "index_retry", "field_retry"},
                           **{key: data[key] for key in ("operation", "index", "field", "attempt", "max_attempts", "delay_s", "elapsed_s") if key in data})

    def _flush_steps(self) -> None:
        """把连接步骤记录器里新增的记录转成 info 事件（连接后与内省后各看一次；惰性连接的步骤发生在内省里）。"""
        records = self.steps.records[self._steps_seen:]
        self._steps_seen = len(self.steps.records)
        for record in records:
            step = record.as_dict()
            label = step["label"]
            status = "完成" if record.status == "ok" else "未完成，连接检查已停止" if record.status == "failed" else "未执行"
            self.observer.info(self.phase, f"连接步骤「{label}」{status} · {record.ms} ms", step=step)

    def _on_statement(self, summary: str, started: bool, elapsed_ms: int) -> None:
        self.observer.statement(summary, started, elapsed_ms)
        # SQL text is never persisted here. Match only known relation identifiers.
        key = threading.get_ident(), summary
        if started:
            from ..ids import new_id
            normalized = summary.replace('"', '').replace('`', '').replace('[', '').replace(']', '')
            candidates = [name for name in self._fact_tables if re.search(r"(?<![\w])" + re.escape(name) + r"(?![\w])", normalized)]
            if not candidates:
                candidates = [name for name in self._fact_tables if re.search(r"(?<![\w])" + re.escape(name.rsplit('.', 1)[-1]) + r"(?![\w])", normalized)]
            table = candidates[0] if len(candidates) == 1 else self._fact_introspect_table.get(threading.get_ident())
            self._fact_sql[key] = new_id(), time.monotonic(), now_iso(), table, self.phase
        else:
            value = self._fact_sql.pop(key, None)
            if value is not None:
                identity, since, at, table, phase = value
                emit_fact(self.observer, phase, "fact.span", id=identity, key="database_statement", category="database", table=table,
                          started_at=at, ended_at=now_iso(), seconds=elapsed_ms / 1000, status="done")

    @contextmanager
    def _request_observation(self, phase, metadata, *, tables=None):
        from ..llm.request_facts import LOGICAL, request_fact_scope
        from ..ids import new_id
        tables = sorted(set(tables or []))
        table = tables[0] if len(tables) == 1 else None
        safe = {key: metadata[key] for key in ("outer_attempt", "target_id", "logical_id", "outer_retry_of") if key in metadata}
        if metadata.get("positions") is not None:
            safe["item_positions"] = list(metadata["positions"])
        if metadata.get("queued_at") is not None:
            queue_id, ended_at = new_id(), now_iso()
            emit_fact(self.observer, phase, "fact.span", id=queue_id, key=phase + "_limiter_queue", category="waiting",
                      table=table, tables=tables, started_at=metadata["queued_at"], ended_at=now_iso(),
                      seconds=metadata.get("queue_seconds"), status="done", **safe)
            if metadata.get("outer_retry_of"):
                emit_fact(self.observer, phase, "fact.retry_wait", id=queue_id, request_id=metadata["outer_retry_of"],
                          started_at=metadata["queued_at"], ended_at=ended_at, seconds=metadata.get("queue_seconds"), **safe)
        def receive(kind, data):
            if kind in ("fact.model_request", "fact.embedding_request") and data.get("id"):
                metadata["physical_request_id"] = data["id"]
            emit_fact(self.observer, phase, kind, **{**data, **safe, "table": table, "tables": tables})
        receive.wait_capacity = getattr(self.observer, "wait_facts", None)
        logical = LOGICAL.set(metadata["logical_id"]) if metadata.get("logical_id") else None
        try:
            with request_fact_scope(receive):
                with fact_span(self.observer, phase, phase + "_request", "embedding" if phase == "embedding" else "model",
                               table=table, tables=tables, **safe):
                    yield
        finally:
            if logical is not None:
                LOGICAL.reset(logical)

    async def run(self) -> KnowledgeMeta:
        from ..llm.waits import request_class
        with request_class("background"):
            return await self._run()

    async def _run(self) -> KnowledgeMeta:
        target = self.directory.resolve()
        root = self.inp.knowledge_root.resolve()
        relative = target.relative_to(root)
        if len(relative.parts) != 2 or relative.parts[1] != f"v{self.inp.version}":
            raise ValueError("invalid candidate version directory")
        if getattr(self.inp, "embedding_snapshot", None) is not None:
            from .reembed import reembed_workspace
            return await _build_worker(self, reembed_workspace, self)
        if target.exists() and self.checkpoint is None:
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
        st = _State()
        completed = []
        try:
            if self.checkpoint is not None:
                identity = {"source": self.inp.source_id, "kind": self.inp.kind,
                    "configuration_version": CONFIGURATION_VERSION,
                    "source_spec": source_configuration(self.inp.spec, self.inp.identity_options if self.inp.identity_options is not None else self.inp.options),
                    "embedding": [self.inp.embedding_model_id,
                    self.inp.embedding_model_name, self.inp.dimension], "schema": KNOWLEDGE_SCHEMA_VERSION,
                    "public_revision": self.inp.public_revision, "public_descriptions": self.inp.public_descriptions,
                    "public_signatures": self.inp.public_signatures,
                    **({"public_rules": self.inp.public_rules} if self.inp.public_rules else {})}
                await save_progress(require_matching_configuration, self.checkpoint, identity)
                await save_progress(self.checkpoint.compute, "generation", lambda: KNOWLEDGE_GENERATION)
                saved = await _build_worker(self, self.checkpoint.get, "state")
                if saved:
                    completed = saved["completed"]
                    st.batch = SourceSchema(**saved["batch"]) if saved["batch"] else None
                    st.relations = tuple(RelationIdentifier.from_stable_id(name) for name in saved["relations"])
                    st.table_readings = saved.get("table_readings", {})
                    st.reading_signatures = saved.get("reading_signatures", {})
                    st.reading_signals = saved.get("reading_signals", {})
                    st.physical_type_signatures = saved.get("physical_type_signatures", {})
                    self.warnings = saved["warnings"]
                    if completed:
                        (await save_progress(self.observer.info, completed[-1], f"已恢复 {len(completed)} 个已完成步骤，继续未完成的工作", code="checkpoint_restored", completed=completed))
                control = self.checkpoint.child("control")
                if self.inp.recheck_structure or (await save_progress(control.get, "recheck_structure", False)):
                    changed = await self._recheck_structure(st)
                    if changed:
                        completed[:] = [phase for phase in completed if self.phases.index(phase) < self.phases.index("introspect")]
                        st.batch, st.sampler = None, None
                        # Existing entity collections can contain enum rows
                        # removed by the changed data. Recreate the candidate
                        # output while keeping source/model checkpoints outside
                        # this already validated version directory.
                        shutil.rmtree(target, ignore_errors=True)
                        target.mkdir(parents=True, exist_ok=True)
                        # A changed source invalidates writes as well as source
                        # reads; vectors/profile caches remain keyed by input.
                        for entity in (self.entities.Table, self.entities.Column, self.entities.EnumValue, self.entities.Database):
                            await save_progress(self.checkpoint.delete, "written:" + entity.__name__)
                        await save_progress(self.checkpoint.delete, "embedding_copied")
                        await save_progress(self.checkpoint.delete, "admitted_rules")
                        await _build_worker(self, self._save_state, st, completed)
                    await save_progress(control.set, "recheck_structure", False)
            if self.inp.rules_path:
                # 一个文件或一个目录（多文件上传 + 模型转换出的 converted/）：跨文件同名规则只留先出现的，其余记入提示
                def load_rule_uploads():
                    root = self.inp.rules_path if self.inp.rules_path.is_dir() else None
                    rules, duplicates = parse_rules_files(rule_files(self.inp.rules_path), root)
                    return {"rules": [asdict(rule) for rule in rules],
                            "warnings": [f"规则 '{d.title}' 在 {d.second} 与 {d.first} 里重复，只保留了 {d.first} 里的那条"
                                         for d in duplicates]}

                uploads = await _build_worker(self, self.checkpoint.compute, "rule_uploads", load_rule_uploads) if self.checkpoint else await _build_worker(self, load_rule_uploads)
                st.rules = [RuleSpec(**row) for row in uploads["rules"]]
                self.warnings.extend(note for note in uploads["warnings"] if note not in self.warnings)
            with application_embedding(self.inp.embed, self.inp.dimension):
                for phase in self.phases:
                    self._check()
                    if phase in completed:
                        if phase == "connect" and "statistics" not in completed and st.handle is None:
                            await self._connect(st, resuming=True)
                        elif phase == "write":
                            st.ws = await _build_worker(self, open_workspace, self.directory,
                                workspace_id(self.inp.source_id, self.inp.version), self.entities)
                        elif phase == "embedding" and st.batch is not None and (
                            any("desc_vec" not in row for row in st.batch.columns)
                            or any("value_vec" not in row for row in st.batch.enum_values)
                        ):
                            # State deliberately omits vectors. Reuse the exact
                            # per-item/cache lookup path before writing/verifying.
                            await self._load_vectors(st)
                        elif phase == "publish":
                            result = await _build_worker(self, KnowledgeMeta.load, self.directory)
                        continue
                    # Shield sync workers so shutdown never closes their cache/workspace
                    # while they are still saving a completed observation.
                    while True:
                        task = asyncio.create_task(getattr(self, f"_{phase}")(st))
                        try:
                            result = await asyncio.shield(task)
                            break
                        except asyncio.CancelledError:
                            self._interrupted = True
                            try:
                                await finish_pool_task(task)
                            except BaseException:
                                pass
                            raise
                        except Exception:
                            self._check()
                            raise
                    completed.append(phase)
                    if self.checkpoint is not None:
                        await _build_worker(self, self._save_state, st, completed)
                if self.retain_workspace and st.ws is not None:
                    self._check()
                    await _build_worker(self, st.ws.reconnect_after_publish)
                    self._completed_workspace, st.ws = st.ws, None
                self.starter_changed_tables = [name for name, reading in st.table_readings.items() if not reading.get("reuse")]
                if self.retain_source_connection:
                    # Starter validation follows activation and uses this build's
                    # live load gate and concurrency measurements until close_source.
                    self._source_state = st
                return result
        except BaseException as exc:
            (await save_progress(self._flush_steps))
            (await save_progress(self._note_link_failure, st, exc))
            (await save_progress(self._release_workspace, st))
            # JobService classifies failures and owns retention/expiry. Keep
            # checkpoint-backed candidates until it makes that decision.
            if self.checkpoint is None or self.cancelled() or isinstance(exc, BuildCancelled):
                shutil.rmtree(target, ignore_errors=True)
            raise
        finally:
            (await save_progress(self.cache.close))
            self.observer.waiting(None)
            (await save_progress(self._release_workspace, st))
            if self._source_state is None:
                (await save_progress(self._close_source, st))

    def _save_state(self, st, completed):
        self.checkpoint.set("state", {"completed": list(completed), "batch": self._checkpoint_batch(st.batch),
            "relations": [r.stable_id for r in st.relations], "warnings": self.warnings,
            "table_readings": self._checkpoint_readings(st), "reading_signatures": st.reading_signatures,
            "reading_signals": st.reading_signals, "physical_type_signatures": st.physical_type_signatures})

    def close_source(self) -> None:
        """Release the source connection and any candidate not handed to the cache."""
        try:
            if self._source_state is not None:
                self._close_source(self._source_state)
                self._source_state = None
        finally:
            if self.retain_workspace and (workspace := self.take_workspace()) is not None:
                workspace.release()

    def _close_source(self, st) -> None:
        if self._load is not None:
            self._load.stop()
            self._load = None
        for name in ("_unload", "_unlisten", "_unpause"):
            remove = getattr(self, name)
            if remove is not None:
                remove()
                setattr(self, name, None)
        if st.handle is not None:
            st.handle.dispose()
            st.handle = None

    @staticmethod
    def _release_workspace(st: _State) -> None:
        """释放候选版本的工作区，并把 chromadb 为它缓存的连接摘掉：_publish 落盘改过集合配置，
        旧连接在同进程里再读会间歇失败，预热/问答必须拿到新连接（见 hb/chroma_persist.py）。"""
        if st.ws is None:
            return
        directory = st.ws.directory
        st.ws.release()
        st.ws = None
        reset_chroma_system(directory / CHROMA_DIR)

    def take_workspace(self):
        """Transfer the successful candidate once; caller must cache or release it."""
        ws, self._completed_workspace = self._completed_workspace, None
        return ws

    def _note_link_failure(self, st: _State, exc: BaseException) -> None:
        """构建在第一次成功建连之前就失败 → 记一次连接失败（0918-003 §3.2）；取消不算。"""
        link = self.inp.link
        if link is None or isinstance(exc, (BuildCancelled, BuildInterrupted, asyncio.CancelledError)):
            return
        handle = st.handle
        if handle is not None:
            handle.note_failure(exc)  # 规则与问答期相同：从未成功建连才报
            return
        if self.phase != "connect":
            return
        from ..sources.redact import public_error

        try:
            link(False, stage=None, error=public_error(exc, max_chars=300), node=None)
        except Exception:  # noqa: BLE001
            pass

    async def _convert(self, st):
        """转换在 JobService 里、构建开始前就做完了；这里只占一个阶段位，让进度从它之后接着算。"""

    @staticmethod
    def _schema_signature(schema):
        signature = {table.qualified_name: {column.name: column.type for column in table.columns} for table in schema.tables}
        # A table whose structure could not be read is unknown, not removed or added.
        signature.update({name: None for name, _ in getattr(schema, "skipped", ())})
        return signature

    async def _recheck_structure(self, st):
        from ..errors import Unprocessable

        saved = await _build_worker(self, self.checkpoint.get, "schema_signature")
        structure = self.checkpoint.child("structure")
        relations = (await save_progress(structure.get, "relations"))
        if saved is None and relations is None:
            return  # A queued pause has not read any source structure yet.
        await self._connect(st, resuming=True)
        self.observer.activity("继续前正在重新核对数据源结构")
        fresh_schema = await _build_worker(
            self, introspect, st.handle, self.inp.spec, include_counts=False, allow_missing_tables=True,
            reuse_local_readings=self.inp.reuse_database_readings and self.inp.previous_version is not None,
        )
        fresh = self._schema_signature(fresh_schema)
        if saved is None:
            saved = {}
            for schema, name, _ in relations:
                detail = (await save_progress(structure.get, json.dumps([schema, name])))
                saved[f"{schema}.{name}" if schema else name] = ({c["name"]: c["type"] for c in detail["columns"]} if detail else None)
        removed = sorted(saved.keys() - fresh.keys())
        changed_structure = set(fresh.keys() - saved.keys())
        for name in sorted(saved.keys() & fresh.keys()):
            old, new = saved[name], fresh[name]
            if old is None or new is None:
                continue  # Unfinished or unreadable inspection: nothing to compare.
            if old != new:
                changed_structure.add(name)
        self._check()
        if removed:
            changes = [f"表移除：{name}" for name in removed]
            suffix = f"；另有 {len(changes) - 8} 项变化" if len(changes) > 8 else ""
            raise Unprocessable("继续前发现数据源表已移除：" + "；".join(changes[:8]) + suffix + "。请重新发起新的构建。", code="schema_changed_while_paused")
        st.schema = fresh_schema
        changed = await self._classify_table_readings(st)
        changed.extend(RelationIdentifier(table.name, table.schema or "main").stable_id
                       for table in fresh_schema.tables if table.qualified_name in changed_structure)
        changed = sorted(set(changed))
        if changed_structure:
            (await save_progress(self.observer.info, self.phase, "数据源部分表结构已改变，只重新读取变化的表", code="resume_schema_changed", tables=changed))
        else:
            (await save_progress(self.observer.info, self.phase, "已恢复保存的表结构，继续未完成的工作", code="pause_schema_checked"))
        return changed

    @fact_operation("connection_setup", "database")
    async def _connect(self, st, *, resuming=False):
        if st.handle is not None:
            return
        if not resuming:
            (await save_progress(self._report, "connect", 0, "正在连接数据源"))
        i = self.inp
        loop = asyncio.get_running_loop()
        def changed(before, after, reason):
            phase = self.phase
            self.observer.info(phase,
                f"同时查询数据库的数量从 {before} 调整为 {after}，最多 {self.database_concurrency.maximum} 条（{reason}）",
                code="database_concurrency", previous=before, current=after, maximum=self.database_concurrency.maximum, reason=reason)
        self.database_concurrency.on_change = changed
        self.observer.activity("正在准备连接配置")
        st.handle = await _build_worker(self, open_database, i.kind, i.spec.connection,
            sqlite_path=i.spec.connection.get("path"), timeout_s=i.sql_timeout_s, source_key=i.source_id, steps=self.steps, link=i.link,
            max_connections=None, build=True, adaptive_pool=True, source_allowlist=i.spec.allowlist)
        if hasattr(st.handle.runtime, "build_concurrency"):
            st.handle.runtime.build_concurrency = self.database_concurrency
            st.handle.runtime.build_check = self._check_sql
        if hasattr(st.handle.runtime, "build_progress"):
            st.handle.runtime.build_progress = self._es_progress
        self.connection_updates = dict(getattr(st.handle.runtime, "connection_updates", None) or {})
        changed = {key: value for key, value in self.connection_updates.items() if i.spec.connection.get(key) != value}
        if changed:
            (await save_progress(self.observer.info, self.phase, "连接时判出的数据源信息与保存的不同，构建完成后更新：" + "，".join(f"{k}={v}" for k, v in changed.items()),
                               code="connection_updates", changed=changed))
        from ..hb.database.pause import install_pause
        from sqlalchemy import event
        self._unpause = install_pause(st.handle.engine, self.pause, self._before_source_statement,
                                     kind=i.kind, connection=i.spec.connection, build_tag=True)
        # Register activity after the gate: a statement still waiting for load
        # is not an issued statement and its wait is not SQL execution time.
        self._unlisten = st.handle.listen_statements(self._on_statement)
        def pool_wait(data):
            from ..ids import new_id
            if data.get("started") is None:
                emit_fact(self.observer, self.phase, "fact.connection_pool", **data)
            elif data.get("blocking"):
                emit_fact(self.observer, self.phase, "fact.span", id=new_id(), key="connection_pool_wait", category="waiting",
                          table=self._fact_introspect_table.get(threading.get_ident()),
                          started_at=datetime.fromtimestamp(data["started"], UTC).isoformat(),
                          ended_at=datetime.fromtimestamp(data["ended"], UTC).isoformat(), seconds=data["seconds"],
                          status="failed" if data.get("error") else "done", error=data.get("error"))
        try:
            listen_pool = getattr(st.handle, "listen_pool_wait", None)
            unpool = listen_pool(pool_wait) if listen_pool is not None else None
        except Exception:
            unpool = None
        if unpool is None:
            (await save_progress(emit_fact, self.observer, self.phase, "fact.connection_pool", applicable=None, recorded=False))
            unpool = lambda: None
        unstatement = self._unlisten
        def remove_observers():
            try:
                unpool()
            except Exception:
                pass
            unstatement()
        self._unlisten = remove_observers
        throttled = load_probe(i.kind) is not None and i.options.get("load_throttle", True)
        control, calibration, hibernate_until_wall = (await save_progress(self._load_checkpoint_state)) if throttled else (None, None, 0.0)
        # Even with load detection disabled, reject the result of a statement
        # cancelled by the user-pause grace timer (some drivers return success).
        if self._unpause is not None:
            # The probe thread hands messages to the loop. One queued just before
            # a pause/cancel must not land after "已暂停" and overwrite it.
            throttle = None
            def activity(message, decision, waiting):
                def emit():
                    if throttle.stopped.is_set() or self._interrupted or self.cancelled() or (self.pause is not None and self.pause.requested):
                        return
                    self.observer.waiting(message if waiting else None)
                    self.observer.activity(message)
                emit()
            def state(message, decision, waiting):
                from dataclasses import asdict
                phase = self.phase
                def emit():
                    if throttle.stopped.is_set() or self._interrupted or self.cancelled() or (self.pause is not None and self.pause.requested):
                        return
                    self.observer.info(phase, message, code="load_throttle" if waiting else "load_throttle_recovered" if message in (LOAD_RECOVERED, PROBE_RECOVERED) else "load_throttle_baseline",
                                       waiting=waiting, source_id=i.source_id, **asdict(decision))
                emit()
            # Environment ceilings remain live even when p334 load waiting is
            # disabled. The controller then relies on our statement latency.
            probe = DedicatedProbe(i.kind, i.spec.connection, i.source_id) if load_probe(i.kind) is not None else None
            throttle = self._load = LoadThrottle(i.kind, probe, self._check_sql, self._unpause.interrupt,
                                      self._unpause.inflight_count, state, on_activity=activity, ratio=i.options.get("query_pacing_ratio", 0),
                                      calibration=calibration, hibernate_until_wall=hibernate_until_wall,
                                      save_calibration=(lambda value: control.set("load_calibration", value)) if control else None,
                                      save_hibernate=(lambda value: control.set("load_hibernate_until", value)) if control else None,
                                      concurrency=self.database_concurrency, protect_load=throttled)
            def ended(_conn, _cursor, _statement, _params, context, _many):
                self._load.statement_finished()
                if getattr(context, "_rubik_source_interrupted", False):
                    self._check_sql()
                    # Explicit pause/cancel remains authoritative even when a
                    # driver reports success after its cancellation request.
                    raise BuildInterrupted()
                self._load.mark_source_reached()
            def connected(_dbapi, _record):
                # A real new connection counts; checking out an old pooled
                # connection alone would not prove reachability on this start.
                self._load.mark_source_reached()
            def connecting(_dialect, _record, _args, _kwargs):
                # The source can already be critical before a socket handshake.
                # Wait here without occupying a cursor/statement permit.
                self._load.wait_before_connection()
            def failed(context):
                execution = context.execution_context
                if execution is not None:
                    self._load.statement_failed(context.original_exception)
                    if getattr(execution, "_rubik_source_interrupted", False):
                        if self.pause is not None and self.pause.requested:
                            # Preserve p189's original driver interruption error;
                            # phase/dispatch checks settle the requested pause.
                            return
                        self._check_sql()
                        raise BuildInterrupted()
            event.listen(st.handle.engine, "after_cursor_execute", ended)
            event.listen(st.handle.engine, "handle_error", failed)
            event.listen(st.handle.engine, "connect", connected)
            event.listen(st.handle.engine, "do_connect", connecting)
            def remove_load():
                event.remove(st.handle.engine, "after_cursor_execute", ended)
                event.remove(st.handle.engine, "handle_error", failed)
                event.remove(st.handle.engine, "connect", connected)
                event.remove(st.handle.engine, "do_connect", connecting)
            self._unload = remove_load
            await save_progress(self._load.start)
        (await save_progress(self._flush_steps))
        if not resuming:
            (await save_progress(self._report, "connect", 1, "连接配置已准备好，读取数据库结构时开始连接"))

    def _load_checkpoint_state(self):
        """Keep one build's calibration and fixed hold across pause/restart.

        Earlier p198 attempts already emitted real calibration facts but lacked
        these optional control keys. Recover only that single-source job's own
        events; never synthesize statistics or another source's baseline.
        """
        if self.checkpoint is None:
            return None, None, 0.0
        from datetime import datetime
        from .load_throttle import CRITICAL_HIBERNATE_S

        control = self.checkpoint.child("control")
        calibration = control.get("load_calibration")
        until = control.get("load_hibernate_until", 0.0)
        if calibration is None:
            db, job_id = self.checkpoint.db, self.checkpoint.job_id
            job = db.one("SELECT kind,target_id FROM jobs WHERE id=?", (job_id,))
            if job and job["kind"] == "source_build" and job["target_id"] == self.inp.source_id:
                event = db.one("SELECT payload_json,message FROM job_events WHERE job_id=? "
                               "AND json_extract(payload_json,'$.code')='load_throttle_baseline' "
                               "AND json_extract(payload_json,'$.baseline_ms') IS NOT NULL ORDER BY seq LIMIT 1", (job_id,))
                if event:
                    payload = json.loads(event["payload_json"])
                    start = re.search(r"Threads_running 启动值 (\d+)", (payload.get("detail") or "") + " " + (event["message"] or ""))
                    calibration = {"baseline_ms": payload["baseline_ms"],
                                   "start_threads": int(start[1]) if start else None,
                                   "busy_threads": payload.get("busy_threads"), "critical_threads": payload.get("critical_threads")}
                    control.set("load_calibration", calibration)
                    critical = db.one("SELECT at FROM job_events WHERE job_id=? AND json_extract(payload_json,'$.code')='load_throttle' "
                                      "AND (message LIKE '源库临界负载，取消%' OR message LIKE '数据库当前很忙，等待%') ORDER BY seq DESC LIMIT 1", (job_id,))
                    if critical:
                        until = datetime.fromisoformat(critical["at"].replace("Z", "+00:00")).timestamp() + CRITICAL_HIBERNATE_S
                        control.set("load_hibernate_until", until)
        return control, calibration, until

    async def _report_structure_skips(self, skipped, reasons):
        for name, detail in skipped:
            reason = reasons.get(name, "数据库未能返回这个对象的结构。")
            note = skipped_object_notice(name, reason)
            await save_progress(self._warn_once, "introspect", note, code="table_structure_skipped", table=name,
                                reason=reason, detail=detail, plain_build_note=True)

    @fact_operation("schema_and_values", "database")
    async def _introspect(self, st):
        (await save_progress(self._report, "introspect", 0, "正在读取表结构和字段取值"))

        def on_table(name: str, index: int, total: int) -> None:
            # 驱动线程里：只登记与报进度，不做取消检查（见 _report）；表结构读取占本阶段前 30%
            self._report("introspect", 0.3 * index / max(total, 1), f"正在读取第 {index + 1}/{total} 张表 {name} 的结构", check=False)
            self._fact_introspect_table[threading.get_ident()] = name

        if st.schema is None:
            try:
                st.schema = await _build_worker(self, introspect, st.handle, self.inp.spec, include_counts=False, on_table=on_table,
                    checkpoint=self.checkpoint.child("structure") if self.checkpoint else None,
                    reuse_local_readings=self.inp.reuse_database_readings and self.inp.previous_version is not None)
            except AllTablesFailed as exc:
                await self._report_structure_skips(exc.skipped, exc.skipped_reasons)
                failure_codes = {_failure_code(error) for error in exc.failures}
                code = "source_error"
                if exc.no_fields == exc.total:
                    code = "source_no_fields"
                elif "timeout" in failure_codes:
                    code = "source_timeout"
                elif failure_codes == {"permission"}:
                    code = "source_permission"
                raise NoReadableBuildObjects(self.warnings, code=code) from exc
        self._fact_introspect_table.clear()
        self._fact_tables = [RelationIdentifier(t.name, t.schema or "main").stable_id for t in st.schema.tables]
        await self._report_structure_skips(st.schema.skipped, getattr(st.schema, "skipped_reasons", {}))
        if self.checkpoint is not None:
            await _build_worker(self, lambda: self.checkpoint.set("schema_signature", self._schema_signature(st.schema)))
        await save_progress(self._flush_steps)
        if self.inp.link is not None:
            # 内省走 sqlalchemy.inspect，不经 handle.execute：结构读到了就是真正连上了
            (await save_progress(self.inp.link, True, stage=None, error=None, node=st.handle.node))
        if not st.schema.tables:
            raise ValueError("没有匹配到任何表，请检查连接信息与允许查询的表")
        st.relations = tuple(RelationIdentifier(t.name, t.schema or "main") for t in st.schema.tables)
        st.physical_type_signatures = {relation.stable_id: {
            column.name: column.profile_type_signature for column in table.columns
        } for relation, table in zip(st.relations, st.schema.tables, strict=True)}
        await self._classify_table_readings(st)
        await self._prepare_sampling(st)
        detail = "字段取值随统计一起采集" if self._defer_enum_values else "正在读取字段取值，供业务说明核对使用"
        (await save_progress(self._report, "introspect", 0.3, f"结构读取完成：{len(st.schema.tables)} 张表；{detail}"))

        loop = asyncio.get_running_loop()

        def enum_skipped(table, column, error, expired):
            logging.getLogger(__name__).warning("enum probe %s.%s failed: %s", table, column,
                public_error(error, st.handle.secrets, max_chars=len(str(error)) + len(type(error).__name__) + 10))
            reason = _failure_note(error)
            note = (f"这张表读取取值超时，已跳过其余字段的取值（{table}：{reason}）" if expired
                    else f"这个字段读取取值时出错，已跳过取值。（{table}.{column}：{reason}）")
            self._warn_once("introspect", note, code="enum_probe_skipped",
                                                              table=table, column=column, timed_out=expired, reason=reason)

        def enum_progress(done, total, tables_done, tables_total):
            limit = self.database_concurrency
            mode = f"同时最多查询 {limit.current} 条，上限 {limit.maximum} 条" if limit.adaptive else f"同时最多查询 {limit.maximum} 条"
            self._report("introspect", 0.3 + 0.7 * (done / total if total else 1),
                f"已读取 {done}/{total} 个字段的取值（完成 {tables_done}/{tables_total} 张表）；{mode}")

        st.batch = await _build_worker(self, reflect_db, self.inp.source_id, st.handle.facade,
            relations=st.relations, schemas=tuple(dict.fromkeys(r.schema for r in st.relations)), include_statistics=True,
            include_row_counts=False, defer_enum_values=self._defer_enum_values,
            max_workers=self.database_concurrency.maximum,
            check_cancelled=self._check,
            checkpoint=self.checkpoint.child("enums") if self.checkpoint else None,
            on_enum_retry=lambda table, field: self.observer.info("introspect",
                f"字段 {table}.{field} 的取值未读完，将在其余字段之后重新读取",
                code="elasticsearch_enum_retry", table=table, field=field, recovery_in_progress=True),
            concurrency=self.database_concurrency,
            sampling=st.sampler,
            table_readings=st.table_readings,
            reflected_tables=st.schema.tables,
            on_enum_progress=enum_progress,
            on_enum_skipped=enum_skipped)
        def prepare_metadata():
            st.batch.overview = ""
            apply_metadata(st.batch, {"version": 1, "source_id": self.inp.source_id, "tables": []})
            self._attach_sampling(st)
        await _build_worker(self, prepare_metadata)
        await save_progress(self._report, "introspect", 1, f"读取完成：{len(st.batch.tables)} 张表，{len(st.batch.columns)} 个字段，{len(st.batch.enum_values)} 个字段取值")

    async def _import_descriptions(self, st):
        from ..sources import kinds

        await save_progress(self._report, "import_descriptions", 0, "正在解析并合并业务说明")
        documents = []
        inp = self.inp
        if inp.metadata is not None:
            documents.append(await _build_worker(self, copy.deepcopy, inp.metadata))
        elif inp.metadata_path:
            documents.append(await _build_worker(self, lambda: json.loads(inp.metadata_path.read_text(encoding="utf-8-sig"))))
        for document in documents:
            # The upload belongs to this product source. Main requires its ID.
            document.setdefault("source_id", inp.source_id)
        if inp.descriptions_dir:
            notes = await _build_worker(self, parse_descriptions, inp.descriptions_dir)
            # 解析时的提示（忽略的未知列、并入说明的无表头列）进构建结果，接入页能看到
            self.warnings.extend(notes.warnings)
            for note in notes.warnings:
                (await save_progress(self.observer.info, "import_descriptions", note))
            for raw in notes.documents:
                document = copy.deepcopy(raw)
                document.update(version=1, source_id=inp.source_id)
                documents.append(document)
        # 说明里的表名 / 字段名对照数据库真实结构核对；转换出来的 CSV、直接上传的 CSV、元数据 JSON 都走这一段。
        # 以前一个字段名写错整个初始化就失败（main 报 "metadata column was not reflected"）。
        tables = sum(len(d.get("tables", [])) for d in documents)
        columns = sum(len(t.get("columns", [])) for d in documents for t in d.get("tables", []))
        await save_progress(self._report, "import_descriptions", 0.3, f"正在对照数据库核对说明里的 {tables} 张表、{columns} 个字段的名称")
        def prepare_facts():
            columns_of: dict[str, list[str]] = {}
            # Keep the exact model-visible catalog; only its execution thread changes.
            facts: dict[str, Any] = {"tables": {}, "columns": {}}
            for row in st.batch.tables:
                facts["tables"][row["name"]] = {"comment": row.get("desc") or ""}
            for row in st.batch.columns:
                columns_of.setdefault(row["table_name"], []).append(row["name"])
                facts["columns"].setdefault(row["table_name"], {})[row["name"]] = {"comment": row.get("desc") or "", "type": row.get("datatype_orig") or "", "samples": []}
            for row in st.batch.enum_values:
                info = facts["columns"].get(row["table_name"], {}).get(row["col_name"])
                if info is not None and len(info["samples"]) < 5:
                    info["samples"].append(row["value"])
            return columns_of, facts
        columns_of, facts = await _build_worker(self, prepare_facts)
        client = PausableChatClient(inp.chat_client, self._check, self.pause) if inp.chat_client else None
        all_relations = None
        if tables and st.handle is not None:
            discovered = await _build_worker(self, discover_relations, st.handle, inp.spec, self._check)
            all_relations = tuple(RelationIdentifier(name, schema) for schema, name, _ in discovered)
        async def report_reconciliation(message):
            await save_progress(self._report, "import_descriptions", 0.5, message, check=False)
        scope_case_sensitive = allowlist_case_sensitive(inp.spec.kind, st.handle)
        relation_case_sensitive = (scope_case_sensitive
                                   if kinds.get(inp.spec.kind).sql.identifier_case == "mysql-server" else False)
        reconciled = await reconcile_documents(documents, st.relations, columns_of, chat_client=client, cache=self.cache, facts=facts,
                                               all_relations=all_relations,
                                               allowlist=None if local_file(inp.spec.kind) else inp.spec.allowlist,
                                               case_sensitive=scope_case_sensitive,
                                               relation_case_sensitive=relation_case_sensitive,
                                               column_case_sensitive=False,
                                               progress=report_reconciliation)
        scope_note = ""
        if reconciled.out_of_scope_tables:
            names = reconciled.out_of_scope_tables
            shown = "、".join(names[:5]) + (" 等" if len(names) > 5 else "")
            scope_note = f"{len(names)} 张表不在「允许查询的表」范围内，说明没有导入（{shown}）"
            guidance = "要导入这些表，请在「修改资料并重建」里把它们加进「允许查询的表」"
            self.warnings.insert(0, f"{scope_note}；{guidance}")
            (await save_progress(self.observer.info, "import_descriptions", f"{scope_note}；{guidance}"))
        self.warnings.extend(reconciled.notes)
        for note in reconciled.notes:
            await save_progress(self.observer.info, "import_descriptions", note)
        documents, reference_notes = await _build_worker(self, lambda: filter_import_documents(
            Schema(st.batch.tables, st.batch.columns, st.batch.enum_values), reconciled.documents))
        self.warnings.extend(reference_notes)
        for note in reference_notes:
            await save_progress(self.observer.info, "import_descriptions", note)
        def merge_documents():
            metadata = merge_metadata(documents, source_id=inp.source_id, relations=st.relations)
            apply_metadata(st.batch, metadata)
            self._attach_sampling(st)
        await _build_worker(self, merge_documents)
        fixed = sum(1 for n in reconciled.notes if "改为" in n)
        summary = f"已合并 {len(documents)} 份业务说明"
        if scope_note:
            summary += f"；{scope_note}"
        if fixed:
            summary += f"；{fixed} 个名称已按数据库实际名称修正"
        if reconciled.table_name_problems:
            summary += f"；{reconciled.table_name_problems} 张表对不上数据库，已跳过"
        if reconciled.column_name_problems:
            summary += f"；{reconciled.column_name_problems} 个字段对不上数据库，已跳过"
        (await save_progress(self._report, "import_descriptions", 1, summary))

    def _expected_read_requests(self, table, handle=None):
        """Only explicit expected-value requests affect SQL; prose edits do not."""
        from ..sources import kinds

        case_sensitive = allowlist_case_sensitive(self.inp.kind, handle)
        normalize = (lambda value: value) if case_sensitive else str.casefold
        if not hasattr(self, "_expected_by_relation"):
            document = self.inp.metadata
            if document is None and self.inp.metadata_path:
                document = json.loads(self.inp.metadata_path.read_text(encoding="utf-8-sig"))
            self._expected_by_relation = {}
            for position, item in enumerate((document or {}).get("tables", [])):
                raw = item.get("relation", "")
                relation = RelationIdentifier.from_dict(raw).stable_id if isinstance(raw, dict) else str(raw)
                self._expected_by_relation.setdefault(normalize(relation), []).append((position, item))
        if not self._expected_by_relation:
            return {}
        candidates = {normalize(name) for name in
                      (table.name, table.qualified_name, RelationIdentifier(table.name, table.schema or "main").stable_id)}
        matches = sorted((entry for name in candidates for entry in self._expected_by_relation.get(name, [])),
                         key=lambda entry: entry[0])
        result = {}
        for _, item in matches:
            for column in item.get("columns", []):
                if "expected_values" in column:
                    result[column["name"]] = column["expected_values"]
        return result

    def _reading_signatures(self, st):
        return {RelationIdentifier(table.name, table.schema or "main").stable_id:
                self._table_reading_signature(st, table, self._expected_read_requests(table, st.handle))
                for table in st.schema.tables}

    def _checkpoint_readings(self, st):
        """Keep one durable sample, rather than copying wide rows at every phase."""
        result = {}
        sampling = self.checkpoint.child("sampling")
        for name, raw in st.table_readings.items():
            item = dict(raw)
            if raw.get("sampling") is not None:
                sample = dict(raw["sampling"])
                if sample.get("rows") is not None:
                    rows_key = json.dumps(["rows", name])
                    marker = json.dumps(["reading_rows_saved", name])
                    if not sampling.get(marker):
                        existing = sampling.get(json.dumps(["result", name]), {})
                        if existing.get("rows_key") != rows_key or sampling.get(rows_key) is None:
                            if sampling.set(rows_key, sample["rows"]) is False:
                                continue  # Keep live rows; a resumed unit reads its source again.
                        sampling.set(marker, True)
                    sample.pop("rows")
                    sample["rows_key"] = rows_key
                item["sampling"] = sample
            result[name] = item
        return result

    def _table_reading_signature(self, st, table, expected):
        columns = [{key: value for key, value in asdict(column).items()
                    if key not in {"comment", "raw_comment", "default"}} for column in table.columns]
        # Source policy is independent of the entire allowlist and business prose.
        keys = ("sample_row_threshold", "sample_size", "sample_values", "sql_timeout_s")
        options = {"sample_row_threshold": 5_000_000, "sample_size": 10_000, "sample_values": True,
                   "sql_timeout_s": self.inp.sql_timeout_s}
        options.update({key: self.inp.options[key] for key in keys if key in self.inp.options})
        context = self.inp.reading_context or fingerprint([self.inp.kind, self.inp.spec.connection])
        return fingerprint({"reader_version": 1, "source": self.inp.source_id, "context": context,
                            "node": getattr(st.handle, "node", None), "kind": self.inp.kind,
                            "table": [table.schema, table.name, table.is_view], "columns": columns,
                            "options": options, "expected_values": expected})

    async def _classify_table_readings(self, st):
        return await _build_worker(self, self._classify_table_readings_worker, st)

    def _classify_table_readings_worker(self, st):
        unavailable = []
        changed_tables = []
        prior = self.checkpoint.get("reading_classification", {}) if self.checkpoint else {}
        signatures = self._reading_signatures(st)
        with TableReadings(self.directory.parent) as readings:
            for table in st.schema.tables:
                self._check()
                name = RelationIdentifier(table.name, table.schema or "main").stable_id
                signature = signatures[name]
                if name in st.classified_readings and st.reading_signatures.get(name) == signature:
                    signals = st.reading_signals[name]
                else:
                    signals = read_change_signals(st.handle, self.inp.spec, table)
                    previous = {"signature": st.reading_signatures.get(name), "signals": st.reading_signals.get(name)}
                    if previous["signature"] is None:
                        previous = prior.get(name, {})
                    changed = bool(previous.get("signature") and
                        (previous["signature"] != signature or _changed(previous.get("signals") or {}, signals)))
                    if changed:
                        changed_tables.append(name)
                        if self.checkpoint:
                            self.checkpoint.discard_table(name)
                    cached = None
                    candidate_cached = False
                    if self.checkpoint and not changed and not table.is_view:
                        cached = readings.lookup(name, signature, signals, active_version=None,
                            candidate_version=self.inp.version, max_age_days=self.inp.readings_max_age_days)
                        candidate_cached = cached is not None
                    if self.inp.reuse_database_readings and not table.is_view:
                        cached = cached or readings.lookup(name, signature, signals, active_version=self.inp.previous_version,
                                                 max_age_days=self.inp.readings_max_age_days)
                    # Resume can skip completed reads without changing their original provenance.
                    reused_for_job = (prior.get(name, {}).get("reused", bool(cached))
                                      if candidate_cached else bool(cached))
                    st.reading_signatures[name], st.reading_signals[name] = signature, signals
                    own = st.table_readings.get(name) if not changed and previous.get("signature") == signature else None
                    st.table_readings[name] = cached or own or {"reuse": False, "complete": True,
                                                               "observed_at": datetime.now(UTC).isoformat()}
                    # Commit only after the complete decision. An interrupted
                    # table retries; completed sampling/enum state is preserved.
                    st.classified_readings.add(name)
                    if self.checkpoint:
                        prior[name] = {"signature": signature, "signals": signals, "reused": reused_for_job}
                        self.checkpoint.set("reading_classification", prior)
                    emit_fact(self.observer, "introspect", "fact.reuse", reuse_type="database_readings", table=name,
                              reused=reused_for_job, recomputed=not reused_for_job, count=1)
                if signals.get("missing") or signals.get("errors"):
                    unavailable.append({"table": name, "missing": signals.get("missing", []),
                                        "errors": signals.get("errors", [])})
        if unavailable:
            def notice():
                self.observer.info("introspect", f"{len(unavailable)} 张表有部分变化信息拿不到（不影响沿用判断）",
                                   code="table_change_signal_missing", count=len(unavailable), tables=unavailable,
                                   detail=json.dumps(unavailable, ensure_ascii=False))
            if self.checkpoint:
                self.checkpoint.compute("change_signal_notice", notice)
            else:
                notice()
        return changed_tables

    @fact_operation("sampling", "database")
    async def _prepare_sampling(self, st):
        """Read each selected sample once, retaining it in the job checkpoint."""
        loop = asyncio.get_running_loop()

        def on_sample(name, metadata):
            def emit():
                if metadata.get("skipped"):
                    if metadata.get("skip_reason_code") in {"permission", "invalid_view", "no_columns"}:
                        return  # Emit the object-level decision once the statistics stage has applied it.
                    emit_note = self.observer.info if POLICY_SKIP_REASON in metadata["skip_reason"] else self.observer.warn
                    detail = getattr(st.sampler, "skip_details", {}).get(name)
                    emit_note("introspect", statistics_notice(name, metadata["skip_reason"], read=metadata.get("data_read") is True),
                              code="table_statistics_skipped", table=name, reason=metadata["skip_reason"],
                              detail=redact(detail, st.handle.secrets) if detail else None, plain_build_note=True)
                    return
                self.observer.info("introspect", sampled_message(name, metadata),
                    code="table_sampled", table=name, **metadata)
                database_statistics = metadata.get("database_statistics", {})
                if not database_statistics:
                    kind = "视图" if metadata.get("is_view") else "表"
                    self.observer.info("introspect", f"{kind} {name} 没有数据库自带的字段统计，改用读到的数据统计",
                                       code="database_statistics_unavailable", table=name)
                elif metadata.get("database_statistics_missing_columns"):
                    self.observer.info("introspect", f"表 {name} 的部分字段没有数据库自带的统计，改用读到的数据统计",
                                       code="database_statistics_unavailable", table=name)
            emit()

        if st.sampler is None:
            st.sampler = TableSampler(st.handle.facade,
                threshold=self.inp.options.get("sample_row_threshold", 5_000_000),
                sample_size=self.inp.options.get("sample_size", 10_000),
                checkpoint=self.checkpoint,
                concurrency=self.database_concurrency, check_cancelled=self._check, on_sample=on_sample,
                table_readings=getattr(st, "table_readings", None),
                catalog_counts=({RelationIdentifier(table.name, table.schema or "main").stable_id: table.row_count_estimate
                                 for table in st.schema.tables} if st.schema is not None else None))
        def sampling_items():
            if st.schema is not None:
                return [(RelationIdentifier(table.name, table.schema or "main").stable_id,
                         [column.name for column in table.columns], table.is_view) for table in st.schema.tables]
            by_table = {}
            for column in st.batch.columns:
                by_table.setdefault(column["table_name"], []).append(column["name"])
            return [(table["name"], by_table.get(table["name"], []),
                     (table.get("knowledge_metadata") or {}).get("statistics", {}).get("is_view", False))
                    for table in st.batch.tables]
        items = await _build_worker(self, sampling_items)
        for name, columns, is_view in items:
            self._check()
            await _build_worker(self, st.sampler.prepare, name, columns, is_view=is_view)
        if self.inp.kind == "elasticsearch":
            for name, columns, is_view in items:
                saved = st.sampler.get(name)
                if saved and saved["metadata"].get("skipped") and saved["metadata"].get("skip_reason_code") != "policy":
                    self._check()
                    self.observer.info("statistics", f"其余索引已处理，正在重新读取索引 {name} 的样本", code="index_sample_retry", table=name, recovery_in_progress=True)
                    await _build_worker(self, st.sampler.retry_failed, name, columns, is_view=is_view)

    def _attach_sampling(self, st):
        if st.sampler is None or st.batch is None:
            return
        for table in st.batch.tables:
            sample = st.sampler.get(table["name"])
            if sample is not None:
                table.setdefault("knowledge_metadata", {})["statistics"] = copy.deepcopy(sample["metadata"])
        enum_columns = {(row["table_name"], row["col_name"]) for row in st.batch.enum_values}
        for column in st.batch.columns:
            sample = st.sampler.get(column["table_name"])
            if sample and sample["metadata"]["sampled"] and (column["table_name"], column["name"]) in enum_columns:
                column.setdefault("knowledge_metadata", {})["enum_from_sample"] = True

    @fact_operation("statistics", "database")
    async def _statistics(self, st):
        await self._prepare_sampling(st)
        await _build_worker(self, self._attach_sampling, st)
        workers = self.database_concurrency.maximum
        concurrency = getattr(self, "database_concurrency", None)
        mode = (f"自动调整，当前同时最多查询 {concurrency.current} 条" if concurrency and concurrency.adaptive else "按设置执行")
        total = len(st.batch.tables)
        (await save_progress(self._report, "statistics", 0, f"正在采集 {total} 张表、{len(st.batch.columns)} 个字段的统计和取值；{mode}，环境允许最多 {workers} 条查询"))
        loop = asyncio.get_running_loop()

        def on_fallback(table, error):
            logging.getLogger(__name__).warning("statistics fallback %s: %s", table,
                public_error(error, st.handle.secrets, max_chars=len(str(error)) + len(type(error).__name__) + 10))
            reason = _failure_note(error)
            stage = getattr(error, "aggregate_stage", "build")
            columns = getattr(error, "aggregate_columns", None)
            position = {"build": "生成查询", "execute": "数据库执行", "decode": "解析结果"}[stage]
            # SQL workers only enqueue: job events are written on the job loop.
            self.observer.info(
                "statistics", f"表 {table} 的统计改为分组查询，继续使用已成功的结果（{position}出错：{reason}）",
                code="aggregate_fallback", table=table, reason=reason, stage=stage, columns=columns)

        def progress(done, total):
            remaining = total - done
            detail = (f"；剩余 {remaining} 张表，" if remaining else "；") + f"环境允许最多 {concurrency.maximum if concurrency else workers} 条查询"
            if concurrency and concurrency.adaptive:
                detail += f"，当前自动调整为同时最多查询 {concurrency.current} 条"
            self._report("statistics", done / max(total, 1), f"字段统计 {done}/{total} 张表{detail}")

        def on_shared(table, fields, batches):
            self.observer.info(
                "statistics", f"正在分 {batches} 组统计视图 {table} 的 {fields} 个字段，同组字段共用查询结果",
                code="shared_view_statistics", table=table, fields=fields, batches=batches)

        def on_count_failure(table, detail):
            # Normal log rows remain readable; copied admin payloads retain the
            # technical count failure independently of earlier column failures.
            detail = redact(detail, st.handle.secrets)
            self.observer.info(
                "statistics", f"表 {table} 的行数统计未完成，可稍后重新构建；请管理员查看技术详情",
                code="statistics_count_failed", table=table, details=detail)

        read_results = {}
        failures = await _build_worker(self, enrich_source_knowledge, st.batch, st.handle.facade,
            max_workers=workers, combine_aggregates=True, combine_grouped_values=True,
            check_cancelled=self._check, progress=progress, on_aggregate_fallback=on_fallback,
            on_shared_view=on_shared, on_count_failure=on_count_failure,
            checkpoint=self.checkpoint.child("statistics") if getattr(self, "checkpoint", None) else None,
            concurrency=concurrency, sampling=st.sampler, table_readings=getattr(st, "table_readings", None),
            include_enum_values=self._defer_enum_values,
            physical_type_signatures=getattr(st, "physical_type_signatures", {}),
            read_results=read_results,
            on_unit_retry=lambda table, field: self.observer.info("statistics",
                f"索引 {table}" + (f" 的字段 {field}" if field else "") + " 未完成统计，将在其余字段之后重新读取",
                code="elasticsearch_field_retry", table=table, field=field, recovery_in_progress=True))
        profile.drop_quoted_documentation(st.batch)
        self._apply_statistics_access(st, read_results, failures)
        (await save_progress(self._report, "statistics", 1, f"完成 {len(st.batch.columns)} 个字段的统计处理" + (f"；{len(failures)} 项统计已跳过，原因见完成摘要" if failures else "")))
        kinds = [statistics_kind(table) for table in st.batch.tables]
        sampled, exact, skipped = (kinds.count(kind) for kind in ("sampled", "exact", "skipped"))
        summary = "，".join(text for count, text in ((sampled, f"{sampled} 张表读取了部分数据"),
            (exact, f"{exact} 张表读取了全部数据"), (skipped, f"{skipped} 张表跳过统计")) if count)
        (await save_progress(self.observer.info, "statistics", "统计汇总：" + (summary or "没有需要统计的表"),
            code="sampling_summary", sampled=sampled, exact=exact, skipped=skipped))
        if not getattr(st, "table_readings", None):
            return
        has_previous_readings = await save_progress(self._stage_readings, st)
        classification = (await save_progress(self.checkpoint.get, "reading_classification", {})) if self.checkpoint else {}
        reused = [raw for name, raw in st.table_readings.items()
                  if classification.get(name, {}).get("reused", raw.get("reuse"))]
        if self.inp.automatic_rebuild:
            self.reading_summary = "自动重建会重新读取全部表"
        elif not self.inp.reuse_database_readings:
            self.reading_summary = "本次重新读取全部表"
        elif not reused and not has_previous_readings:
            read = sum(data["read"] for name, data in read_results.items() if name in st.table_readings)
            self.reading_summary = (f"还没有可以沿用的统计，读取了全部 {read} 张表" if read == len(st.table_readings)
                                    else f"本次成功读取 {read}/{len(st.table_readings)} 张表的数据")
        else:
            parts = []
            if reused:
                earliest = min(datetime.fromisoformat(raw["observed_at"]) for raw in reused)
                parts.append(f"{len(reused)} 张表沿用上次读取的统计（最早读取于 {earliest.month} 月 {earliest.day} 日）")
            fresh = len(st.table_readings) - len(reused)
            if fresh:
                parts.append(f"只读取了 {fresh} 张新增或有变化的表")
            self.reading_summary = "，".join(parts)
        if self.checkpoint:
            (await save_progress(self.checkpoint.set, "reading_summary", self.reading_summary))
        if self.reading_summary:
            (await save_progress(self.observer.info, "statistics", self.reading_summary, code="table_readings_summary", reused=len(reused),
                               read=len(st.table_readings) - len(reused)))

    def _apply_statistics_access(self, st, read_results, failures):
        skipped, denied, handled, readable = {}, {}, set(), {}
        for name, data in read_results.items():
            codes = data["codes"]
            blocked = set(data["denied"])
            readable[name] = data["read"] and not blocked
            readable.update({f"{name}.{column}": readable[name] for column in codes})
            code = data["skip_code"]
            if code in {"permission", "invalid_view", "no_columns"}:
                skipped[name] = code
                reason = _failure_note(_ProfileFailure(code))
                detail = getattr(st.sampler, "skip_details", {}).get(name)
                note = skipped_object_notice(name, reason)
                self._warn_once("statistics", note, code="table_data_skipped", table=name, reason=reason,
                                detail=redact(detail, st.handle.secrets) if detail else None, plain_build_note=True)
                handled.add(f"{name}: {reason}")
                handled.update(f"{name}.{column}: {reason}" for column in codes)
            elif blocked:
                denied[name] = blocked
                self._warn_once("statistics", denied_columns_notice(name, data["denied"]),
                                code="column_read_permission_skipped", table=name, columns=data["denied"],
                                plain_build_note=True)
                reason = _failure_note(_ProfileFailure("permission"))
                handled.update(f"{name}.{column}: {reason}" for column in blocked)
        for note in failures:
            if note not in handled:
                name, reason = note.rsplit(": ", 1) if ": " in note else ("统计", note)
                self.warnings.append(statistics_notice(name, reason, read=readable.get(name, False)))
        if not skipped and not denied:
            return
        st.batch.tables[:] = [table for table in st.batch.tables if table["name"] not in skipped]
        if not st.batch.tables:
            code = "source_permission" if set(skipped.values()) == {"permission"} else "source_error"
            raise NoReadableBuildObjects(self.warnings, code=code)
        lost_keys = {table["name"] for table in st.batch.tables
                     if denied.get(table["name"], set()).intersection(table.get("pks") or ())}
        for table in st.batch.tables:
            if table["name"] in lost_keys:
                table["pks"] = []
        st.batch.columns[:] = [row for row in st.batch.columns if row["table_name"] not in skipped
                               and row["name"] not in denied.get(row["table_name"], ())]
        for row in st.batch.columns:
            if row["table_name"] in lost_keys:
                row["is_pk"] = False
        st.batch.enum_values[:] = [row for row in st.batch.enum_values if row["table_name"] not in skipped
                                   and row["col_name"] not in denied.get(row["table_name"], ())]
        st.relations = tuple(relation for relation in st.relations if relation.stable_id not in skipped)
        for name in skipped:
            st.table_readings.pop(name, None)

    def _stage_readings(self, st):
        with TableReadings(self.directory.parent) as readings:
            has_previous_readings = readings.has_published_readings(self.inp.previous_version)
            for name, raw in st.table_readings.items():
                if "rows_key" in raw.get("sampling", {}):
                    raw["sampling"] = {key: value for key, value in st.sampler.get(name).items() if key != "rows_key"}
                readings.stage(self.inp.version, name, st.reading_signatures[name], st.reading_signals[name], raw)
        return has_previous_readings

    def _selection_key(self, batch: profile.Batch) -> str:
        target = batch.targets[0]
        evidence = profile.complete_value(batch.evidence)
        return self.cache.selection_key(target.kind, target.table, target.column,
                                        [evidence[eid] for eid in profile.complete_value(target.allowed)])

    def _remember_selection(self, batch: profile.Batch) -> None:
        target = batch.targets[0]
        evidence = profile.complete_value(batch.evidence)
        self.cache.remember_selection(self._selection_key(batch), [evidence[eid] for eid in target.selected])
        self.cache.set_description_pending(target.kind, target.table, target.column, False)

    async def _profile(self, st):
        cleared = await _build_worker(self, profile.clear_generated_table_descriptions, st.batch)
        batches = await _build_worker(self, profile.requests_for, st.batch)
        await save_progress(self._report, "profile", 0, f"正在整理数据源、表和字段的说明，共 {len(batches)} 项")
        # Same evidence offered as in an earlier build: the model's answer is already on disk
        fresh = []
        pending_ids = await _build_worker(self, profile.pending_description_ids, st.batch)
        for batch in batches:
            target = batch.targets[0]
            cached = (await save_progress(self.cache.selection, self._selection_key(batch)))
            evidence = profile.complete_value(batch.evidence)
            by_text = {evidence[eid]: eid for eid in profile.complete_value(target.allowed)}
            pending = target.id in pending_ids or (await save_progress(self.cache.description_pending, target.kind, target.table, target.column))
            if not pending and cached and target.id.removeprefix("table:") not in cleared and profile.cached_selection_is_clean(cached) and all(text in by_text for text in cached):
                target.selected = [by_text[text] for text in cached]
            else:
                fresh.append(batch)
            # Large schemas must leave the job loop responsive between decisions.
            await asyncio.sleep(0)
        reused = len(batches) - len(fresh)
        fresh_ids = {id(batch) for batch in fresh}
        for batch in batches:
            target = batch.targets[0]
            recomputed = id(batch) in fresh_ids
            (await save_progress(emit_fact, self.observer, "profile", "fact.reuse", reuse_type="descriptions", target_id=target.id,
                      table=target.table if target.kind != "source" else None, reused=not recomputed,
                      recomputed=recomputed, count=1))
            # Emitting all reuse facts must not monopolize the shared API loop.
            await asyncio.sleep(0)
        table_by_target = {batch.targets[0].id: batch.targets[0].table for batch in batches if batch.targets[0].kind != "source"}
        if reused:
            (await save_progress(self._report, "profile", 0, f"{reused}/{len(batches)} 项说明沿用上次结果" + (f"，只向模型请求其余 {len(fresh)} 项" if fresh else "，无需请求模型")))
        client = PausableChatClient(self.inp.profile_client, self._check, self.pause)
        profile_notices = []

        def notice(message, payload):
            profile_notices.append(payload)
            self.observer.info("profile", message, **payload)

        fallen_back = await select_columns(fresh, client, maximum=None, per_table=True,
            defer_transient=self.inp.defer_transient_profile,
            timeout_s=self.inp.profile_timeout_s, check_cancelled=self._check_cancellation, remember=self._remember_selection, pause=self.pause,
            progress=lambda done, total, window, message: self._report("profile", (reused + done) / max(len(batches), 1), f"已整理说明 {reused + done}/{len(batches)}（{message}）", check=False),
            warn=notice,
            observation_scope=lambda metadata: self._request_observation("profile", metadata,
                tables=[table_by_target[metadata["target_id"]]] if metadata["target_id"] in table_by_target else []))
        self._check()
        def apply_selections():
            profile.apply_selection(st.batch, batches)
            for batch in fresh:
                target = batch.targets[0]
                self.cache.set_description_pending(target.kind, target.table, target.column, target.pending_rewrite)
        await _build_worker(self, apply_selections)
        if fallen_back:
            denied = any(item.get("code") == "profile_configuration_stop" for item in profile_notices)
            detail = next((item["detail"] for item in reversed(profile_notices) if item.get("detail")), "模型未能生成有效说明")
            summary = ("写说明失败：模型服务拒绝访问，请检查模型配置。所有说明暂时用现有资料生成，下次构建时会自动重写。" if denied else
                       f"有 {len(fallen_back)} 个对象的说明暂时用现有资料生成，下次构建时会自动重写。")
            (await save_progress(self._warn_once, "profile", summary + "\n具体错误：" + detail,
                            code="description_pending_rewrite", count=len(fallen_back), detail=detail))
        note = f"；{len(fallen_back)} 项说明已改用现有资料，等待下次构建自动重写" if fallen_back else ""
        (await save_progress(self._report, "profile", 1, "表和字段说明已整理并校验，原始文档保留" + (f"；{reused} 项沿用上次结果" if reused else "") + note))

    async def _embedding(self, st):
        if self.inp.public_descriptions is not None:
            from .public_compile import MANIFEST, compile_rows
            def compile_public():
                database = {"profile_desc": st.batch.overview, "knowledge_metadata": st.batch.knowledge_metadata}
                manifest, _archived, _metrics = compile_rows(st.batch.tables, st.batch.columns, [database],
                    self.inp.public_descriptions, dimension=self.inp.dimension, dialect=self.inp.kind, check=self._check,
                    signatures=self.inp.public_signatures)
                st.batch.overview = database["profile_desc"]
                st.batch.knowledge_metadata = database["knowledge_metadata"]
                self.directory.mkdir(parents=True, exist_ok=True)
                (self.directory / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            await _build_worker(self, compile_public)
        await self._load_vectors(st)

    def _vector_inputs(self, st):
        """Prepare and hydrate the complete ordered embedding input in a worker."""
        b = st.batch
        profile.clear_generated_table_descriptions(b)
        self._report("embedding", 0, "正在为字段说明和真实取值生成检索向量")
        copied = set(self.checkpoint.get("embedding_copied", []) if self.checkpoint else [])
        # Decide per entity: one uploaded description must not disable the
        # existing profile fallback for every other field in the source.
        counts, truncated = [], 0
        for entity, rows in ((self.entities.Table, b.tables), (self.entities.Column, b.columns)):
            count = 0
            limit = entity.schema().get("desc").dtype.max_chars
            for row in rows:
                if str(row.get("desc") or "").strip() or not row.get("profile_desc"):
                    continue
                text = profile.table_description_fallback(row) if entity is self.entities.Table else row["profile_desc"]
                if not text:
                    continue
                if len(text) > limit:
                    marker = "\n[说明过长，完整内容已保留]"
                    text = text[:max(0, limit - len(marker))] + marker
                    truncated += 1
                row["desc"] = text[:limit]  # Preserve the pre-existing fallback text and capacity guard.
                row["knowledge_metadata"] = {**(row.get("knowledge_metadata") or {}), "description_source": "profile_fallback"}
                count += 1
                if entity is self.entities.Column:
                    copied.add(row["object_id"])
            counts.append(count)
        if any(counts):
            message = filled_description_note(*counts)
            if truncated:
                message += f"；{truncated} 项说明太长，已截短，完整内容已保留"
            self._report("embedding", 0, message)
        if self.checkpoint:
            self.checkpoint.set("embedding_copied", sorted(copied))
        # Copied profiles already form desc: embed the final bounded text once,
        # without appending the same (possibly much longer) profile a second time.
        items = [(r, "desc_vec", r["desc"] if r["object_id"] in copied else
                  column_text(r["table_name"], r["name"], r.get("desc", ""), r.get("profile_desc", ""), r.get("datatype_orig", ""))) for r in b.columns]
        items += [(r, "value_vec", r.get("value") or "") for r in b.enum_values]
        embed_many = self.inp.embed_many or (lambda texts: [self.inp.embed(text) for text in texts])
        model, dimension = self.inp.embedding_model_name, self.inp.dimension
        limit_key = embedding_endpoint(embed_many, f"{self.inp.embedding_model_id}:{model}")
        configured = self.inp.options.get("embedding_batch_size")
        batch_size = initial_batch_size(embed_many, configured, limit_key)
        def cached_vectors():
            keys = [self.cache.vector_key(model, dimension, text) for _, _, text in items]
            vectors = [self.cache.vector(key, dimension) if text.strip() else None for key, (_, _, text) in zip(keys, items, strict=True)]
            checkpoint_keys = ["embedding:" + fingerprint([row["object_id"], field, text]) for row, field, text in items]
            if self.checkpoint:
                vectors = [self.checkpoint.get(key, vector) for key, vector in zip(checkpoint_keys, vectors, strict=True)]
            return keys, vectors, checkpoint_keys
        keys, vectors, checkpoint_keys = cached_vectors()
        fresh = [i for i, vector in enumerate(vectors) if vector is None]
        reused = len(items) - len(fresh)
        fresh_set = set(fresh)
        reuse_counts = {}
        for index, (row, _field, _text) in enumerate(items):
            name = row.get("table_name")
            counts = reuse_counts.setdefault(name, {"reused": 0, "recomputed": 0})
            counts["recomputed" if index in fresh_set else "reused"] += 1
        for name, counts in reuse_counts.items():
            emit_fact(self.observer, "embedding", "fact.reuse", reuse_type="vectors", table=name, **counts)
        if reused:
            self._report("embedding", 0, f"{reused}/{len(items)} 个向量沿用上次结果" + (f"，只请求其余 {len(fresh)} 个" if fresh else "，无需请求模型"))
        pending = [items[i][2] for i in fresh if items[i][2].strip()]
        distinct = len(set(pending))
        if pending:
            client = getattr(embed_many, "__self__", None)
            control = getattr(client, "adaptive_limiter", None)
            message = f"正在分批生成检索向量，每次最多 {batch_size} 条，向量：当前同时 {control.current if control else 4} 个请求，自动适应模型服务；{len(pending)} 条内容待生成"
            if distinct < len(pending):
                message += f"（去掉重复后 {distinct} 条）"
            self._report("embedding", 0, message)

        return items, keys, vectors, checkpoint_keys, fresh, reused, embed_many, dimension, limit_key, batch_size

    async def _load_vectors(self, st):
        """Generate missing vectors or hydrate a vector-free resumed batch."""
        items, keys, vectors, checkpoint_keys, fresh, reused, embed_many, dimension, limit_key, batch_size = (
            await _build_worker(self, self._vector_inputs, st))

        def remember(position, vector):
            index = fresh[position]
            if self.checkpoint:
                self.checkpoint.set(checkpoint_keys[index], vector)
            if items[index][2].strip():
                self.cache.remember_vector(keys[index], vector)

        computed, notes = await embed_texts([items[i][2] for i in fresh], embed_many, dimension=dimension,
            maximum=None, batch_size=batch_size, check_cancelled=self._check_cancellation, remember=remember, pause=self.pause,
            limit_key=limit_key,
            progress=lambda done, total, window, message: self._report("embedding", (reused + done) / max(len(items), 1), f"已生成检索向量 {reused + done}/{len(items)}（{message}）", check=False),
            warn=lambda message, payload: embedding_notice(self.observer, "embedding", message, payload, items, fresh),
            observation_scope=lambda metadata: self._request_observation("embedding", metadata,
                tables=[items[fresh[position]][0].get("table_name") for position in metadata["positions"]
                        if items[fresh[position]][0].get("table_name")]))
        self._check()
        for index, vector in zip(fresh, computed, strict=True):
            vectors[index] = vector
        for (row, vector_field, _), vector in zip(items, vectors, strict=True):
            row[vector_field] = vector
        self.warnings.extend(notes)
        await save_progress(self._report, "embedding", 1, f"已生成 {len(items)} 个检索向量" + (f"；{reused} 个沿用上次结果" if reused else "") + (f"；{len(notes)} 条内容过长，截短后已生成向量" if notes else ""))

    @staticmethod
    def _validate_write_rows(groups):
        for entity, rows in groups:
            for row in rows:
                for name, descriptor in entity.schema().fields.items():
                    if name not in row and descriptor.has_default:
                        row[name] = copy.deepcopy(descriptor.default)
                    value = row.get(name)
                    if value is None:
                        if descriptor.required:
                            raise ValueError(f"prepared {entity.__name__} row lacks required field {name}")
                    else:
                        try:
                            descriptor.dtype.validate(value)
                        except ValueError:
                            _raise_storage_length(entity, row)
                            raise
                for name in ("desc_vec", "value_vec"):
                    if name in row and not all(math.isfinite(float(v)) for v in row[name]):
                        raise ValueError("prepared knowledge vectors must contain only finite numbers")

    @fact_operation("knowledge_write", "other")
    async def _write(self, st):
        await save_progress(self._report, "write", 0, "正在校验待写记录并写入知识库")
        b, ent = st.batch, self.entities
        database = {"object_id": b.source_id, "db_id": b.source_id, "profile_desc": b.overview, "knowledge_metadata": b.knowledge_metadata}
        groups = [(ent.Table, b.tables), (ent.Column, b.columns), (ent.EnumValue, b.enum_values), (ent.Database, [database])]
        await _build_worker(self, Builder._validate_write_rows, groups)
        self.observer.activity("正在打开新版本知识库")
        st.ws = await _build_worker(self, open_workspace, self.directory, workspace_id(self.inp.source_id, self.inp.version), ent)
        for index, (entity, rows) in enumerate(groups):
            self._check()
            key = "written:" + entity.__name__
            if self.checkpoint and (await save_progress(self.checkpoint.get, key)):
                continue
            if rows:
                (await save_progress(self._report, "write", 0.2 + 0.8 * index / len(groups), f"正在写入{ {ent.Table: '表说明', ent.Column: '字段说明', ent.EnumValue: '字段取值', ent.Database: '数据源说明'}[entity]}，共 {len(rows)} 条"))
                replay_single = False
                if entity in (ent.Column, ent.EnumValue):
                    replay_single = await _build_worker(self, prepare_collection_for_write, st.ws, entity, len(rows))
                await _build_worker(self, st.ws.upsert_many, entity, rows)
                if replay_single:
                    # Chroma's legal minimum is two WAL operations. Replay the
                    # same fully prepared one-row payload, without new vectors
                    # or logical records; this is not an error/reopen retry.
                    await _build_worker(self, st.ws.upsert_many, entity, rows)
            if self.checkpoint:
                (await save_progress(self.checkpoint.set, key, True))
        (await save_progress(self._report, "write", 1, "知识记录已写入新版本"))

    @fact_operation("knowledge_verify", "other")
    async def _verify(self, st):
        # 列/枚举在首次写入前已设小集合阈值；正常回读的 WAL backfill 会完整落盘。
        # _publish 的既有阈值更新仍放在所有验证之后，避免改已运行的 writer 再读。
        (await save_progress(self._report, "verify", 0.3, "正在检查写入的知识记录和检索向量"))
        await _build_worker(self, _verify_knowledge_batch, MainWorkspace(st.ws), st.batch)
        (await save_progress(self._report, "verify", 1, "知识记录、所属数据源和检索向量检查通过"))

    def _merge_rules(self, rules):
        """Product upload policy: replace by title, then emit stable order."""
        # Replacing the uploaded rules never drops the rules users saved from the question page.
        replace = self.inp.options.get("replace_rules")
        merged = {r["title"]: dict(r) for r in self.inp.previous_rules if not replace or rule_owner(r.get("tags"))}
        for rule in rules:
            merged[rule.title] = {"title": rule.title, "desc": rule.description, "tags": rule.tags, "triggers": rule.triggers, "scope": rule.scope, "example": rule.example}
        from .public_rules import merge_public_rules
        return merge_public_rules(merged.values(), self.inp.public_rules)

    @fact_operation("rule_import", "embedding")
    async def _import_rules(self, st):
        (await save_progress(self._report, "import_rules", 0, "正在导入业务规则"))
        rows = []
        items = []
        def admit_rules():
            new_rows, notes = filter_import_items(Schema(st.batch.tables, st.batch.columns, st.batch.enum_values),
                [{"title": rule.title, "desc": rule.description, "example": rule.example} for rule in st.rules])
            accepted = {row["title"] for row in new_rows}
            return self._merge_rules([rule for rule in st.rules if rule.title in accepted]), notes

        plan = await _build_worker(self, self.checkpoint.compute, "admitted_rules", admit_rules) if self.checkpoint else await _build_worker(self, admit_rules)
        merged, reference_notes = plan
        self.warnings.extend(note for note in reference_notes if note not in self.warnings)
        for note in reference_notes:
            (await save_progress(self.observer.info, "import_rules", note))
        for index, source in enumerate(merged):
            self._check()
            title = source["title"]
            (await save_progress(self._report, "import_rules", 0.9 * index / max(len(merged), 1), f"正在为规则 {index + 1}/{len(merged)}「{rule_display_label(source, index)}」生成检索向量"))
            row = {"db_id": self.inp.source_id, "title": title, "desc": source["desc"],
                   "tags": source.get("tags") or [], "triggers": source.get("triggers") or [],
                   "scope": normalize_rule_scope(source.get("scope")), "example": source.get("example") or ""}
            for field, text in (("title_vec", rule_title_text(title)), ("desc_vec", rule_desc_text(row["desc"], row["example"]))):
                items.append((row, field, text))
            rows.append(row)
        requests = RuleVectorRequests(self.inp)
        dimension = self.inp.dimension
        identity = await save_progress(requests.identity)
        keys = [self.cache.vector_key(identity, dimension, text) for _, _, text in items]
        vectors = [(await save_progress(self.cache.vector, key, dimension)) if text.strip() else [0.0] * dimension
                   for key, (_, _, text) in zip(keys, items, strict=True)]
        fresh = [i for i, vector in enumerate(vectors) if vector is None]
        reused = len(items) - len(fresh)
        if reused:
            (await save_progress(self._report, "import_rules", 0, f"{reused}/{len(items)} 个规则向量沿用已有结果" + ("，无需请求模型" if not fresh else "")))

        def remember(position, vector):
            _, _, text = items[fresh[position]]
            # Rejected/shortened content is usable for this build under the existing
            # scheduler policy, but is not a successful embedding of the original text.
            actual = getattr(vector, "identity", None)
            if actual and getattr(vector, "text", None) == text.strip():
                self.cache.remember_vector(self.cache.vector_key(actual, dimension, text), vector)

        computed, notes = await embed_texts([items[i][2] for i in fresh], requests.embed_many,
            dimension=dimension, maximum=None,
            batch_size=self.inp.options.get("embedding_batch_size"),
            limit_key=identity, check_cancelled=self._check_cancellation, remember=remember, pause=self.pause,
            progress=lambda done, total, window, message: self._report("import_rules", 0.9 * (reused + done) / max(len(items), 1), f"已准备规则检索向量 {reused + done}/{len(items)}（{message}）", check=False),
            warn=lambda message, payload: embedding_notice(self.observer, "import_rules", message, payload, items, fresh))
        self._check()
        self.warnings.extend(notes)
        for index, vector in zip(fresh, computed, strict=True):
            vectors[index] = vector
        for (row, field, text), vector in zip(items, vectors, strict=True):
            row[field] = list(vector)
        if rows:
            await _build_worker(self, st.ws.upsert_many, self.entities.Rule, rows)
        count = await _build_worker(self, st.ws.count, self.entities.Rule, {"db_id": {"$eq": self.inp.source_id}})
        if count != len(rows):
            raise RuntimeError("规则回读数量不一致")
        (await save_progress(self._report, "import_rules", 1, f"已导入并校验 {count} 条规则"))

    @fact_operation("prepare_publication", "other")
    async def _publish(self, st):
        (await save_progress(self._report, "publish", 0, "正在准备知识版本"))
        await _build_worker(self, persist_small_collections, st.ws)
        meta = await _build_worker(self, self._publication_meta, st)
        # The engine owns this read-only projection; native HB persistence and
        # verification above remain authoritative and unchanged.
        await _build_worker(self, st.ws.build_value_sidecar)
        await save_progress(self._report, "publish", 0.5, "新版本知识库已准备好，正在启用")
        return meta

    def _publication_meta(self, st):
        """Prepare and save publication metadata in one linear worker operation."""
        from ..sources import kinds

        columns_by_table = {}
        for column in st.batch.columns:
            name = column["table_name"]
            columns_by_table[name] = columns_by_table.get(name, 0) + 1
        tables = []
        for row in st.batch.tables:
            relation = RelationIdentifier.from_stable_id(row["name"])
            tables.append(TableMeta(schema=relation.schema or "", name=relation.relation,
                columns=columns_by_table.get(row["name"], 0), row_count=row.get("n_rows")))
        meta = KnowledgeMeta(source_id=self.inp.source_id, version=self.inp.version, built_at=now_iso(), source_kind=self.inp.kind,
            embedding_model_id=self.inp.embedding_model_id, model=self.inp.embedding_model_name, dimension=self.inp.dimension,
            schema_version=KNOWLEDGE_SCHEMA_VERSION, tables=tables, source_metadata=st.batch.knowledge_metadata,
            generation=self.checkpoint.get("generation", KNOWLEDGE_GENERATION) if self.checkpoint else KNOWLEDGE_GENERATION, engine_build=engine_build(),
            applied_public_revision=self.inp.public_revision, base_version=self.inp.previous_version,
            public_compiler=1 if self.inp.public_descriptions is not None else 0)
        if kinds.get(self.inp.kind).sql.identifier_case == "mysql-server":
            handle = getattr(st, "handle", None)
            observed = (getattr(handle, "source_info", None) or {}).get("lower_case_table_names")
            if observed is None:
                observed = getattr(getattr(getattr(handle, "engine", None), "dialect", None), "_casing", None)
            # Publication can consume a prepared state without a connection.
            # Persist only an actual instance fact, never an unknown fallback.
            if observed in (0, 1, 2, "0", "1", "2"):
                meta.case_sensitive_names = allowlist_case_sensitive(self.inp.kind, handle)
        meta.save(self.directory)
        return meta


def cleanup_versions(knowledge_root: Path, source_id: str, keep: set[int]) -> None:
    root = knowledge_root.resolve()
    base = (root / source_id).resolve()
    if base.parent != root:
        raise ValueError("invalid knowledge source directory")
    if not base.is_dir():
        return
    for child in base.iterdir():
        if child.is_dir() and child.name.startswith("v") and child.name[1:].isdigit() and int(child.name[1:]) not in keep:
            target = child.resolve()
            if target.parent != base:
                raise ValueError("invalid knowledge version directory")
            # Chroma can retain Windows handles after release. Retiring an old
            # version must not turn successful activation into a failed job.
            shutil.rmtree(target, ignore_errors=True)
