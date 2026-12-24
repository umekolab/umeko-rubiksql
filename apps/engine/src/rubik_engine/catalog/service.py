"""项目、数据源、知识库版本记录。数据源的连接信息加密存放，对外只给脱敏摘要。

知识库状态（`knowledge.state`）由 `knowledge_state` 算，这里只把它拼进数据源行。
"""

from __future__ import annotations

import logging
import math
import shutil
import threading
import time
from dataclasses import asdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

from ..assist.config import assist_default, load_assist
from ..admin_diagnosis import TestObservation, connection_endpoint
from ..errors import Conflict, Gone, NotFound, Unprocessable, ValidationError
from ..hb.database import StepFailure, StepRecorder
from ..hb.database.connectors import CONNECTORS, error_pattern
from ..hb.database.net import kerberos as krb
from ..hb.database.net.errors import without_driver_labels
from ..hb.database.net.steps import mark_warn
from ..hb.database.net.tls import OFF_WARNING as TLS_OFF_WARNING
from ..ids import new_id, new_lower_id
from ..knowledge.schedule import parse_schedule, schedule_view
from ..knowledge.table_descriptions import is_fallback_description
from ..knowledge.versions import WorkspaceCache, version_dir
from ..llm.models import ModelService
from ..settings import Settings
from ..sources import SourceSpec, SourceSpecError, introspect, kinds, open_database
from ..sources.diagnostics import explain_failure, step_hint
from ..sources.introspect import AllTablesFailed
from ..sources.kinds import engine as kinds_engine
from ..sources.probe_tables import ProbeTables
from ..sources.profile import connection_profile
from ..sources.readability import retry_source_read
from ..sources.redact import public_error, redact
from ..sources.spec import connection_fields, normalize_allowlist
from ..storage import Database, Secrets
from ..storage.db import dumps, loads, now_iso
from ..utils.timing import Stopwatch
from .drafts import SourceDrafts
from .knowledge_state import QUERYABLE_STATES, KnowledgeState
from .uploads import UploadStore

log = logging.getLogger(__name__)


_NETWORK_ERROR = error_pattern("network")


def _guess_step(message: str) -> str:
    """没有分步记录的类型（PG / MySQL / Oracle / ClickHouse / SQLite / Trino）：按错误文本猜失败在哪一步。"""
    lowered = without_driver_labels(message).lower()
    checks: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("resolve", ("name or service not known", "nodename nor servname", "getaddrinfo", "could not translate host", "解析")),
        ("tls", ("ssl:", "tls handshake", "certificate", "证书")),
        ("handshake", ("password", "authentication", "口令", "login denied", "ora-01017", "access denied", "1045", "401", "403", "身份")),
        ("database", ("does not exist", "unknown database", "不存在", "ora-12514", "no such database", "database \"")),
        ("scope", ("范围", "匹配", "白名单")),
    )
    for step, needles in checks:
        if any(needle in lowered for needle in needles):
            return step
    return "tcp" if _NETWORK_ERROR.search(lowered) else "session"


#: 成功连接的落库节流（秒）：每条提问都建连，不必每次 UPDATE；失败与体检总是立即写
_LINK_OK_WRITE_INTERVAL_S = 60.0
_LINK_ERROR_MAX_CHARS = 300


_FIXED_CONNECTION_KEYS = {"kind", "source_type", "database", "schema", "catalog", "service_name", "path", "upload_id"}
#: 一次性存储迁移的标记（``settings`` 表）：写过就不再跑
_TLS_VERIFY_MIGRATION = "migration:connection-tls-verify-enum"


def _keep_blank_keys(kind: str) -> frozenset[str]:
    """改连接时留空 = 保留旧值的键（秘密与证书）。"""
    return kinds_engine.keep_blank_keys(kinds.get(kind))


class CatalogService:
    def __init__(self, db: Database, secrets: Secrets, settings: Settings, workspaces: WorkspaceCache, uploads: UploadStore, models: ModelService) -> None:
        self.db = db
        self.secrets = secrets
        self.drafts = SourceDrafts(db, secrets)
        self.settings = settings
        self.workspaces = workspaces
        self.uploads = uploads
        self.models = models
        self.documents = None
        #: 连接状态（0918-003 §3.2）：内存里的最新值 + 上次成功落库的时刻；正在体检的源
        self._link: dict[str, dict[str, Any]] = {}
        self._link_written_ok: dict[str, float] = {}
        self._link_lock = threading.Lock()
        self._checking: set[str] = set()
        self._probe_tables = ProbeTables()
        #: 最近的表单测试判出的引擎管理键（ES 的风味与版本）：按「类型 + 非管理键」的指纹，新建数据源时并入
        self._recent_updates: dict[str, dict[str, Any]] = {}
        self.knowledge_state = KnowledgeState(settings.knowledge_dir)
        self._migrate_connections()
        self._sync_kerberos()

    def attach_documents(self, documents) -> None:
        """Attach the document index for source purge lifecycle hooks."""
        self.documents = documents

    # ---------- 存储迁移 ----------
    def _migrate_connections(self) -> None:
        """一次性：``tls_verify`` 由布尔改为 full / ca / off（true → full、false → off），顺带删掉各源不活跃的键。

        连接是整段加密存放的，SQL 迁移碰不到，所以在这里解密改写；写完记 ``settings`` 标记，之后代码里不留布尔分支。
        """
        if self.db.setting(_TLS_VERIFY_MIGRATION) is not None:
            return
        for row in self.db.query("SELECT id, kind, conn_enc FROM sources"):
            try:
                kd = kinds.get(row["kind"])
                conn = loads(self.secrets.decrypt(row["conn_enc"]), {})
            except Exception:  # noqa: BLE001 —— 解不开的旧行不阻塞启动，也不改它
                log.warning("迁移 tls_verify 时跳过解不开的数据源 %s", row["id"])
                continue
            migrated = dict(conn)
            if isinstance(migrated.get("tls_verify"), bool):
                migrated["tls_verify"] = "full" if migrated["tls_verify"] else "off"
            migrated = kinds_engine.clean(kd, migrated)
            if migrated != conn:
                self.db.execute("UPDATE sources SET conn_enc = ? WHERE id = ?", (self.secrets.encrypt(dumps(migrated)), row["id"]))
        self.db.set_setting(_TLS_VERIFY_MIGRATION, now_iso())

    # ---------- Kerberos ----------
    def _sync_kerberos(self) -> None:
        """启动时把所有用到 Kerberos 的数据源登记进受管 krb5.conf；没有这类数据源就什么都不写。"""
        for row in self.db.query("SELECT * FROM sources"):
            try:
                spec = self._spec_from_row(row)
            except Exception:  # noqa: BLE001 —— 解不开的旧行不阻塞启动
                continue
            self._register_kerberos(row["id"], spec)

    def _register_kerberos(self, source_id: str, spec: SourceSpec) -> None:
        if kinds.uses_kerberos(spec.kind, spec.connection):
            krb.register(source_id, krb.KerberosConfig.from_connection(spec.connection))

    def _reset_runtime(self, source_id: str, spec: SourceSpec) -> None:
        """换了连接：按源 id 缓存的票据与发现记录作废，按新连接重新登记。只对会留下这类现场的类型做。"""
        kd = kinds.get(spec.kind)
        if kd.kerberos_when or kd.caps.discovery:
            CONNECTORS[spec.kind].forget_source(source_id)
            self._register_kerberos(source_id, spec)

    def _runtime(self, row: Any, spec: SourceSpec) -> dict[str, Any] | None:
        """详情页的运行时事实（进程内现场）：票据状态、最近发现的节点、最近一次接触 ZooKeeper 的结果。由连接器给。"""
        return CONNECTORS[spec.kind].runtime_facts(row["id"], spec.connection)

    # ---------- 连接状态（0918-003 §3.2） ----------
    def observe_link(self, source_id: str, ok: bool, via: str, *, stage: str | None = None, error: str | None = None, node: str | None = None, check: dict[str, Any] | None = None) -> None:
        """记一次连接层的成败：内存即时更新；失败与体检立即落库，成功按源节流 60 秒。

        ``stage`` 缺省时按错误文本猜（`_guess_step`）；``check`` 是体检的完整结果，写进 ``last_check``。
        """
        now = now_iso()
        text = (error or "")[:_LINK_ERROR_MAX_CHARS] or None
        with self._link_lock:
            link = dict(self._link.get(source_id) or self._load_link(source_id))
            identity = {"diagnosis_id": check["diagnosis_id"]} if check and check.get("diagnosis_id") else {}
            if ok:
                link["last_ok"] = {"at": now, "via": via, **identity, **({"node": node} if node else {})}
            else:
                link["last_error"] = {"at": now, "via": via, **identity, "stage": stage or _guess_step(text or ""), "error": text}
            if check is not None:
                link["last_check"] = {"at": now, **check}
            self._link[source_id] = link
            last_write = self._link_written_ok.get(source_id, 0.0)
            persist = (not ok) or check is not None or (time.monotonic() - last_write) >= _LINK_OK_WRITE_INTERVAL_S
            if persist:
                self._link_written_ok[source_id] = time.monotonic()
        if persist:
            try:
                self.db.execute("UPDATE sources SET link_json = ? WHERE id = ?", (dumps(link), source_id))
            except Exception:  # noqa: BLE001 —— 观测不得影响连接本身
                pass

    def _load_link(self, source_id: str) -> dict[str, Any]:
        row = self.db.one("SELECT link_json FROM sources WHERE id = ?", (source_id,))
        return dict(loads(row["link_json"], None) or {}) if row else {}

    def _link_view(self, row: Any) -> dict[str, Any] | None:
        from ..jobs.failures import classify, display_exception

        with self._link_lock:
            link = self._link.get(row["id"])
        if link is None:
            link = loads(row["link_json"], None) if "link_json" in row.keys() else None
        if not link:
            return None
        last_error = link.get("last_error")
        if last_error:
            # 连接记录与构建终态分别保存；直接解释这一条记录，不靠时间或另一份脱敏文本关联。
            raw = last_error.get("error")
            failure = classify(RuntimeError(raw), phase="introspect") if isinstance(raw, str) and raw.strip() else None
            last_error = {**last_error, "error_code": failure.code if failure and failure.category == "source_connect" else None}
        last_check = link.get("last_check")
        if last_check and last_check.get("ok") is False and not last_check.get("failure"):
            raw = last_check.get("error")
            if isinstance(raw, str) and raw.strip():
                # 只解释本次体检自己的诊断；投影不改内存或历史 link_json。
                failure = classify(RuntimeError(raw), phase="introspect").as_dict()
                failure.update(exception=raw, display_exception=display_exception(raw))
                last_check = {**last_check, "failure": failure}
        return {"last_ok": link.get("last_ok"), "last_error": last_error, "last_check": last_check}

    def link_observer(self, source_id: str, via: str):
        """给 ``open_database(link=…)`` 的回调：把 handle 报的成败记到这个源。"""

        def observe(ok: bool, *, stage: str | None = None, error: str | None = None, node: str | None = None) -> None:
            self.observe_link(source_id, ok, via, stage=stage, error=error, node=node)

        return observe

    def check_source(self, source_id: str) -> dict[str, Any]:
        """用已保存的连接信息跑一遍体检（与表单测试同一流程），并记进连接状态。阻塞调用，路由放线程池。"""
        row = self._row(source_id)
        spec = self._spec_from_row(row)
        with self._link_lock:
            if source_id in self._checking:
                raise Conflict("这个数据源正在体检中，请稍后", code="check_running")
            self._checking.add(source_id)
        try:
            # 体检要如实：连接器丢掉会让结果不如实的缓存（Hive 的 ZooKeeper 发现结果）
            CONNECTORS[spec.kind].before_check(spec.connection)
            result = self._probe(spec, source_key=source_id)
        finally:
            with self._link_lock:
                self._checking.discard(source_id)
        if result.get("ok") and result.get("connection_updates"):
            self._write_managed(source_id, spec, result["connection_updates"])
        self._record_check(source_id, result)
        return result

    def write_managed(self, source_id: str, updates: dict[str, Any]) -> None:
        """构建期判出的引擎管理键（ES 的风味、版本）与存的不同就写回；和体检、改连接走同一条写回路径。"""
        if updates:
            self._write_managed(source_id, self._spec_from_row(self._row(source_id)), updates)

    def _write_managed(self, source_id: str, spec: SourceSpec, updates: dict[str, Any]) -> None:
        """把探测判出的引擎管理键（只限 ``FieldDef.managed``）加密写回这个源的连接。"""
        merged = {**spec.connection, **_managed_only(spec.kind, updates)}
        if merged != dict(spec.connection):
            self.db.execute("UPDATE sources SET conn_enc = ? WHERE id = ?", (self.secrets.encrypt(dumps(merged)), source_id))

    def _record_check(self, source_id: str, result: dict[str, Any]) -> None:
        """把一次体检结果记进连接状态（详情页「连接」行与列表的健康点）。"""
        node = None
        if result.get("discovered"):
            picked = result["discovered"]["nodes"][result["discovered"]["picked"]] if result["discovered"]["nodes"] else None
            node = f"{picked['host']}:{picked['port']}" if picked else None
        self.observe_link(
            source_id, bool(result["ok"]), "check", stage=result.get("stage"), error=result.get("error"), node=node,
            check={"ok": bool(result["ok"]), "ms": result["elapsed_ms"], "stage": result.get("stage"), "error": result.get("error"), "tables_matched": result["tables_matched"], "steps": result["steps"], "diagnosis_id": result.get("diagnosis_id"),
                   **{key: result[key] for key in ("es_indices", "skipped_objects", "failure") if key in result}},
        )

    @staticmethod
    def editable_connection_keys(spec: SourceSpec) -> set[str]:
        """所有创建时的连接字段均可编辑，固定库身份和 SQLite 文件除外。"""
        return connection_fields(spec.kind) - _FIXED_CONNECTION_KEYS

    def test_allowlist(self, source_id: str, allowlist: list[str] | str) -> dict[str, Any]:
        """用已保存的连接测试新表范围；不保存选项、连接检查或构建任务。"""
        source = self.get_source(source_id)
        if source["last_job"] and source["last_job"]["status"] in ("queued", "running", "pausing", "paused"):
            raise Conflict("数据源正在构建，请等任务结束（或取消）后再测试表范围", code="source_building")
        return self.probe_allowlist(source_id, allowlist)

    def probe_allowlist(self, source_id: str, allowlist: list[str] | str) -> dict[str, Any]:
        spec = self.source_spec(source_id)
        if not spec.kind_def.remote:  # 本地文件库：整个文件都在范围内
            return TestObservation(self.db, "connection", source_id, source_id=source_id).finish({"ok": False, "tables_matched": 0, "tables": [], "error": "SQLite 使用文件中的全部表，不能修改「允许查询的表」", "stage": "config", "steps": [], "elapsed_ms": 0})
        source = self.get_source(source_id)
        return self.test_connection(spec.kind, dict(spec.connection), {**source["options"], "allowlist": allowlist}, probe_source_id=source_id)

    def update_connection(self, source_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        """先用新连接体检，通过才保存；空秘密保留旧值，端口留空采用默认。"""
        row = self._row(source_id)
        src = self._source_row(row, self._active_dimension())
        if src["last_job"] and src["last_job"]["status"] in ("queued", "running", "pausing", "paused"):
            raise Conflict("数据源正在构建，请等任务结束（或取消）后再改连接", code="source_building")
        spec = self._spec_from_row(row)
        patch = _without_managed(spec.kind, patch)  # 引擎管理的键只由探测写，请求里带了就忽略
        editable = self.editable_connection_keys(spec)
        extra = sorted(set(patch) - editable)
        if extra:
            if set(extra) & _FIXED_CONNECTION_KEYS:
                raise ValidationError(f"不能修改 {', '.join(extra)}：换库等于换了一个数据源，请新建数据源；类型和 SQLite 文件也不能修改")
            if "allowlist" in extra:
                raise ValidationError("表范围请在「修改资料并重建」中修改")
            raise ValidationError(f"这个数据源不接受连接参数 {', '.join(extra)}")
        keep_blank = _keep_blank_keys(spec.kind)
        merged = dict(spec.connection)
        for key, value in patch.items():
            if key in keep_blank and (value is None or value == ""):
                continue
            if key == "port" and (value is None or value == ""):
                merged.pop("port", None)
                continue
            merged[key] = value.strip() if isinstance(value, str) and key not in keep_blank else value
        merged = kinds_engine.clean(spec.kind_def, merged)
        if merged == spec.connection:
            # 空的修改（或只填了留空的密码）不该跑一遍体检再报「已保存」
            raise ValidationError("连接信息没有变化：请填写要修改的连接设置")
        options = loads(row["options_json"], {})
        try:
            candidate = self.build_spec(spec.kind, merged, options)
        except ValidationError as exc:
            observation = TestObservation(self.db, "connection", source_id, source_id=source_id)
            observation.secrets = tuple(v for key, v in merged.items() if key in keep_blank and isinstance(v, str))
            return observation.finish({"saved": False, "ok": False, "elapsed_ms": 0, "tables_matched": 0, "steps": [], "error": exc.message, "stage": "config"})
        if (spec.kind == "elasticsearch" and candidate.connection.get("auth", "basic") == "basic"
                and patch.get("password") not in (None, "")
                and candidate.connection.get("password") != spec.connection.get("password")):
            from ..hb.database.elasticsearch.auth import BasicAuthBlocked, authorize_password_correction

            try:
                authorize_password_correction(candidate.connection, secrets=self.secrets)
            except BasicAuthBlocked as exc:
                raise ValidationError(str(exc)) from None
        result = self._probe(candidate, source_key=None, diagnosis_source_id=source_id)
        if not result["ok"]:
            return {"saved": False, **result}
        saved = {**candidate.connection, **_managed_only(spec.kind, result.get("connection_updates") or {})}
        self.db.execute("UPDATE sources SET conn_enc = ?, updated_at = ? WHERE id = ?", (self.secrets.encrypt(dumps(saved)), now_iso(), source_id))
        # 票据与 ZooKeeper 发现记录都按源 id 缓存，换了凭据要丢掉旧的
        self._reset_runtime(source_id, candidate)
        self._record_check(source_id, result)
        return {"saved": True, **result}

    # ---------- 项目 ----------
    def list_projects(self) -> list[dict[str, Any]]:
        rows = self.db.query("SELECT p.*, (SELECT count(*) FROM sources s WHERE s.project_id = p.id) AS source_count FROM projects p ORDER BY created_at")
        return [{"id": r["id"], "name": r["name"], "source_count": r["source_count"], "created_at": r["created_at"], "assist": load_assist(r["assist_json"], level="project")} for r in rows]

    def get_project(self, project_id: str) -> dict[str, Any]:
        row = self.db.one("SELECT * FROM projects WHERE id = ?", (project_id,))
        if row is None:
            raise NotFound("项目不存在")
        return {"id": row["id"], "name": row["name"], "created_at": row["created_at"], "assist": load_assist(row["assist_json"], level="project")}

    def project_view(self, project_id: str) -> dict[str, Any]:
        """项目 + 数据源数：与 `list_projects` 的每一项同形。"""
        count = self.db.one("SELECT count(*) AS n FROM sources WHERE project_id = ?", (project_id,))
        return {**self.get_project(project_id), "source_count": count["n"] if count else 0}

    def create_project(self, name: str) -> dict[str, Any]:
        name = (name or "").strip()
        if not name or len(name) > 80:
            raise ValidationError("项目名称须为 1 至 80 个字符")
        project_id = new_id()
        self.db.execute("INSERT INTO projects(id, name, created_at) VALUES (?,?,?)", (project_id, name, now_iso()))
        return {**self.get_project(project_id), "source_count": 0}

    def rename_project(self, project_id: str, name: str) -> dict[str, Any]:
        self.get_project(project_id)
        name = name.strip()
        if not name or len(name) > 80:
            raise ValidationError("项目名称须为 1 至 80 个字符")
        self.db.execute("UPDATE projects SET name = ? WHERE id = ?", (name, project_id))
        return self.project_view(project_id)

    def delete_project(self, project_id: str) -> None:
        """只删空项目：数据源连着知识库、权限和自动重建计划，必须先逐个删掉，不随项目连带删除。"""
        self.get_project(project_id)
        count = self.db.one("SELECT count(*) AS n FROM sources WHERE project_id = ?", (project_id,))["n"]
        if count:
            raise Conflict(f"项目里还有 {count} 个数据源，请先删除数据源再删除项目", code="project_not_empty")
        self.db.execute("DELETE FROM projects WHERE id = ?", (project_id,))

    def purge_project(self, project_id: str, *, extra_source_ids: list[str] | None = None) -> dict[str, Any]:
        """Delete a project and every durable run/build/diagnosis artifact it owns.

        This is intentionally idempotent.  Older databases have optional diagnosis
        tables, so deletion is guarded by the live schema rather than migrations.
        """
        project = self.db.one("SELECT id FROM projects WHERE id=?", (project_id,))
        source_ids = {r["id"] for r in self.db.query("SELECT id FROM sources WHERE project_id=?", (project_id,))}
        source_ids.update(str(s) for s in (extra_source_ids or []) if s)
        documents = getattr(self, "documents", None)
        if documents is not None:
            for sid in source_ids:
                documents.purge_source(sid)
        run_ids = {r["id"] for r in self.db.query("SELECT id FROM runs WHERE project_id=?", (project_id,))}
        if source_ids:
            for row in self.db.query("SELECT id,scope_json FROM runs"):
                try:
                    scope = loads(row["scope_json"], {}) or {}
                except (TypeError, ValueError):
                    scope = {}
                if source_ids.intersection(str(s) for s in (scope.get("source_ids") or [])):
                    run_ids.add(row["id"])
        jobs = {r["id"] for r in self.db.query("SELECT id FROM jobs WHERE target_id IN ({})".format(",".join("?" * len(source_ids)) if source_ids else "NULL"), tuple(source_ids))} if source_ids else set()
        tables = {r["name"] for r in self.db.query("SELECT name FROM sqlite_master WHERE type='table'")}
        columns = {table: {r["name"] for r in self.db.query(f"PRAGMA table_info({table})")} for table in tables}
        admin_ids = {r["id"] for r in self.db.query(
            "SELECT id FROM admin_diagnoses WHERE source_id IN ({})".format(",".join("?" * len(source_ids))),
            tuple(source_ids))} if source_ids and "admin_diagnoses" in tables and "source_id" in columns.get("admin_diagnoses", set()) else set()
        dashboard_ids: set[str] = set()
        if "dashboard_operations" in tables:
            rows = self.db.query("SELECT id,request_json FROM dashboard_operations")
            for row in rows:
                try:
                    request = loads(row["request_json"], {}) or {}
                except (TypeError, ValueError):
                    request = {}
                requested_sources = {str(s) for s in (request.get("source_ids") or [])}
                if request.get("source_id"):
                    requested_sources.add(str(request["source_id"]))
                if request.get("project_id") == project_id or requested_sources.intersection(source_ids):
                    dashboard_ids.add(row["id"])
        purged_runs = 0
        purged_jobs = 0
        purged_diagnoses = 0
        owner_ids = run_ids | jobs | admin_ids
        with self.db.tx() as cur:
            if run_ids:
                marks = ",".join("?" * len(run_ids))
                for table in ("run_events", "frames", "result_exports", "run_knowledge_text", "run_diagnosis_hints",
                              "diagnosis_context", "diagnosis_contradictions", "diagnosis_model_requests",
                              "reasoning_chains", "model_diagnostics", "model_raw", "admin_diagnoses"):
                    if table in tables and "run_id" in columns.get(table, set()):
                        cur.execute(f"DELETE FROM {table} WHERE run_id IN ({marks})", tuple(run_ids))
                        if table in {"diagnosis_context", "diagnosis_contradictions", "diagnosis_model_requests", "reasoning_chains", "model_diagnostics", "model_raw", "admin_diagnoses"}:
                            purged_diagnoses += cur.rowcount
                cur.execute(f"DELETE FROM runs WHERE id IN ({marks})", tuple(run_ids))
                purged_runs = cur.rowcount
            if owner_ids and "request_baseline_history" in tables:
                owner_marks = ",".join("?" * len(owner_ids))
                cur.execute(f"DELETE FROM request_baseline_history WHERE owner IN ({owner_marks})", tuple(owner_ids))
            if owner_ids and "diagnosis_agent_items" in tables:
                owner_marks = ",".join("?" * len(owner_ids))
                cur.execute(f"DELETE FROM diagnosis_agent_items WHERE conversation_id IN ({owner_marks})", tuple(owner_ids))
            if dashboard_ids:
                dashboard_marks = ",".join("?" * len(dashboard_ids))
                if "dashboard_operation_events" in tables:
                    cur.execute(f"DELETE FROM dashboard_operation_events WHERE operation_id IN ({dashboard_marks})", tuple(dashboard_ids))
                if "dashboard_operations" in tables:
                    cur.execute(f"DELETE FROM dashboard_operations WHERE id IN ({dashboard_marks})", tuple(dashboard_ids))
            for table, column in (("admin_diagnosis_model_requests", "diagnosis_id"), ("admin_diagnosis_exchanges", "diagnosis_id")):
                if admin_ids and table in tables and column in columns.get(table, set()):
                    admin_marks = ",".join("?" * len(admin_ids))
                    cur.execute(f"DELETE FROM {table} WHERE {column} IN ({admin_marks})", tuple(admin_ids))
            if jobs:
                marks = ",".join("?" * len(jobs))
                for table in ("job_events", "job_checkpoints"):
                    if table in tables:
                        cur.execute(f"DELETE FROM {table} WHERE job_id IN ({marks})", tuple(jobs))
                cur.execute(f"DELETE FROM jobs WHERE id IN ({marks})", tuple(jobs))
                purged_jobs = cur.rowcount
            if source_ids:
                marks = ",".join("?" * len(source_ids))
                for table in ("knowledge_versions", "public_knowledge_entries", "public_knowledge_changes", "public_knowledge_receipts", "source_drafts"):
                    if table in tables and "source_id" in columns.get(table, set()):
                        cur.execute(f"DELETE FROM {table} WHERE source_id IN ({marks})", tuple(source_ids))
                if "source_drafts" in tables and "project_id" in columns.get("source_drafts", set()):
                    cur.execute("DELETE FROM source_drafts WHERE project_id=?", (project_id,))
                if "admin_diagnoses" in tables and "source_id" in columns.get("admin_diagnoses", set()):
                    cur.execute(f"DELETE FROM admin_diagnoses WHERE source_id IN ({marks})", tuple(source_ids))
                    purged_diagnoses += cur.rowcount
                if "sources" in tables:
                    cur.execute(f"DELETE FROM sources WHERE id IN ({marks})", tuple(source_ids))
            if "projects" in tables:
                cur.execute("DELETE FROM projects WHERE id=?", (project_id,))
        removed_files = 0
        deferred_deletes: list[str] = []
        for sid in source_ids:
            self.workspaces.drop(sid)
            path = self.settings.knowledge_dir / sid
            if path.exists():
                try:
                    shutil.rmtree(path)
                    removed_files += 1
                except OSError:
                    log.warning("项目清理暂缓删除知识库目录：%s", path)
                    deferred_deletes.append(str(path))
            self.knowledge_state.forget(sid)
        for run_id in run_ids:
            for directory in (self.settings.data_dir / "result-exports", self.settings.data_dir / "tool-results", self.settings.data_dir / "number-provenance"):
                if directory.is_dir():
                    encoded = quote(run_id, safe="")
                    for item in directory.rglob("*"):
                        if not (item.name.startswith(run_id) or item.name.startswith(encoded)):
                            continue
                        try:
                            if item.is_dir(): shutil.rmtree(item)
                            else: item.unlink()
                            removed_files += 1
                        except OSError:
                            log.warning("项目清理暂缓删除文件：%s", item)
                            deferred_deletes.append(str(item))
        return {"deleted_sources": len(source_ids), "purged_runs": purged_runs, "purged_jobs": purged_jobs,
                "purged_diagnoses": purged_diagnoses, "removed_files": removed_files, "deferred_deletes": deferred_deletes}

    # ---------- 数据源 ----------
    def _source_row(self, row: Any, active_dimension: int | None) -> dict[str, Any]:
        from ..jobs.progress import executed_stages, queue_started_at
        from ..jobs.failures import stored_failure
        from ..jobs.recovery import resume_metadata
        spec = self._spec_from_row(row)
        job = self.db.one(
            "SELECT id, kind, status, phase, progress, message, error, error_code, hint, created_at, started_at, finished_at, last_activity_at, activity, stalled, triggered_by, retained_until, retained_bytes, resume_reason, engine_version "
            "FROM jobs WHERE target_id = ? AND kind = 'source_build' ORDER BY created_at DESC LIMIT 1",
            (row["id"],),
        )
        knowledge = self.knowledge_state.describe(row, job, active_dimension, spec=spec)
        from ..sources.kinds import names_case_sensitive
        meta = self.knowledge_state.load_meta(row["id"], row["active_version"]) if row["active_version"] else None
        meta = self.knowledge_state.instance_meta(row["id"], spec, meta)
        return {
            "id": row["id"], "project_id": row["project_id"], "name": row["name"], "kind": row["kind"], "target": spec.target(),
            "case_sensitive_names": names_case_sensitive(row["kind"], meta),
            "status": row["status"], "active_version": row["active_version"], "queryable": knowledge["state"] in QUERYABLE_STATES,
            "never_built": self._never_built(row),
            "knowledge": knowledge, "table_count": knowledge["table_count"],
            "options": {
                "sample_row_threshold": 5_000_000,
                "sample_size": 10_000,
                **loads(row["options_json"], {}),
            }, "assist": load_assist(row["assist_json"], level="source"),
            "created_at": row["created_at"], "updated_at": row["updated_at"],
            "last_job": {**stored_failure(self.db, job), **resume_metadata(self.db, job), "queued_at": queue_started_at(self.db, job["id"], job["created_at"]), "stalled": bool(job["stalled"]), "server_now": now_iso(), "stages": executed_stages(self.db, job["id"])} if job else None,
            "runtime": self._runtime(row, spec),
            "link": self._link_view(row),
            "schedule": schedule_view(parse_schedule(loads(row["schedule_json"], None)), loads(row["schedule_note_json"], None)),
        }

    def _active_dimension(self) -> int | None:
        active = self.models.active_embedding()
        return active.dimension if active else None

    def _spec_from_row(self, row: Any) -> SourceSpec:
        conn = loads(self.secrets.decrypt(row["conn_enc"]), {})
        options = loads(row["options_json"], {})
        return SourceSpec(kind=row["kind"], connection=conn, allowlist=tuple(options.get("allowlist") or ()))

    def _row(self, source_id: str) -> Any:
        row = self.db.one("SELECT * FROM sources WHERE id = ?", (source_id,))
        if row is None:
            raise NotFound("数据源不存在")
        return row

    def list_sources(self, project_id: str | None = None) -> list[dict[str, Any]]:
        if project_id:
            rows = self.db.query("SELECT * FROM sources WHERE project_id = ? ORDER BY created_at", (project_id,))
        else:
            rows = self.db.query("SELECT * FROM sources ORDER BY created_at")
        dim = self._active_dimension()
        return [self._source_row(r, dim) for r in rows]

    def get_source(self, source_id: str) -> dict[str, Any]:
        return self._source_row(self._row(source_id), self._active_dimension())

    def source_detail(self, source_id: str) -> dict[str, Any]:
        """详情：加上活动版本的 meta.json 与全部版本记录。"""
        row = self._row(source_id)
        src = self._source_row(row, self._active_dimension())
        meta = self.knowledge_state.load_meta(source_id, src["active_version"]) if src["active_version"] else None
        spec = self._spec_from_row(row)
        if meta is not None:
            from ..sources.identifier_case import configured_meta
            meta = self.knowledge_state.instance_meta(source_id, spec, meta)
            meta = configured_meta(spec, meta)
        uploaded = not spec.kind_def.remote and self.uploads.owns(Path(str(spec.connection.get("path") or "")))
        try:
            profile = connection_profile(spec, default_timeout_s=self.settings.sql_timeout_s, uploaded=uploaded)
        except Exception:  # noqa: BLE001 —— 画像算不出来不能让详情页打不开
            profile = None
        if profile is not None and src["never_built"] and spec.kind_def.get_field("ca_pem") is not None:
            # CA 证书是公开连接配置；密码、令牌和 keytab 仍只返回存在性。
            profile["ca_pem"] = str(spec.connection.get("ca_pem") or "")
        return {**src, "meta": asdict(meta) if meta else None, "versions": self.versions(source_id), "connection": profile}

    def source_spec(self, source_id: str) -> SourceSpec:
        return self._spec_from_row(self._row(source_id))

    def source_instance_meta(self, source_id: str, spec: SourceSpec, meta, *, source=None):
        """Learn a missing MySQL rule before grants or configuration can drop it.

        A matching connection-bound observation needs no extra connection.
        An unbound published boolean uses the ordinary first-checkout observer;
        a query scope keeps that same handle, while catalog-only reads release it.
        """
        if spec.kind_def.sql.identifier_case != "mysql-server":
            return meta
        meta = self.knowledge_state.instance_meta(source_id, spec, meta)
        if meta is None or isinstance(getattr(meta, "case_sensitive_names", None), bool):
            return meta
        owned = source is None
        if owned:
            from ..runs.scope import ScopedSource
            source = ScopedSource(source_id, source_id, spec.kind, spec, None, meta,
                                  self.settings.sql_timeout_s, link=self.link_observer(source_id, "query"))
        try:
            source._open_handle()
            handle = source._handle
            info = handle.ensure_source_info()
            if str((info or {}).get("lower_case_table_names")) not in {"0", "1", "2"}:
                # SQLAlchemy also reads this server setting during initialization.
                info = {"lower_case_table_names": getattr(handle.engine.dialect, "_casing", None)}
            if not self.knowledge_state.remember_source_info(source_id, spec, info):
                raise Unprocessable("无法确认 MySQL 实例的 lower_case_table_names，请检查连接后重试",
                                    code="source_case_unavailable")
            return self.knowledge_state.instance_meta(source_id, spec, meta)
        finally:
            if owned:
                source.dispose()

    def _never_built(self, row: Any) -> bool:
        if row["active_version"] is not None:
            return False
        source_id = row["id"]
        successful_version = self.db.one(
            "SELECT version FROM knowledge_versions WHERE source_id = ? AND (built_at IS NOT NULL OR state = 'ready') LIMIT 1",
            (source_id,),
        )
        successful_job = self.db.one("SELECT id FROM jobs WHERE kind = 'source_build' AND target_id = ? AND status = 'done' LIMIT 1", (source_id,))
        return successful_version is None and successful_job is None

    def setup_connection(self, source_id: str, kind: str, connection: dict[str, Any]) -> dict[str, Any]:
        """重新接入只适用于从未成功构建的源；连接整体替换，显式留空的秘密沿用原值。"""
        row = self._row(source_id)
        if not self._never_built(row):
            raise Conflict("这个数据源曾经构建成功，不能重新填写接入配置；请使用修改连接或修改资料并重建", code="source_already_built")
        if self.db.one("SELECT id FROM jobs WHERE kind='source_build' AND target_id=? AND status IN ('queued','running','pausing','paused')", (source_id,)):
            raise Conflict("这个数据源已有接入任务在进行或已暂停，请先完成或取消任务再重新填写", code="source_building")
        if kind != row["kind"]:
            raise ValidationError("重新填写不能更改数据源类型；需要其他类型时请新建数据源")
        stored = self._spec_from_row(row).connection
        candidate = dict(connection)
        # 本类型留空即保留的键（秘密与证书），加上任何类型的秘密键：表单可能带着别的认证方式留下的空值
        secret_keys = {f.key for kd in kinds.REGISTRY.values() for f in kd.fields if f.secret}
        for key in sorted(_keep_blank_keys(kind) | secret_keys):
            if key in candidate and (candidate[key] is None or candidate[key] == ""):
                if key in stored:
                    candidate[key] = stored[key]
                else:
                    candidate.pop(key)
        return candidate

    def test_source_setup(self, source_id: str, kind: str, connection: dict[str, Any], options: dict[str, Any], *, probe_context=None, probe_receipt=None) -> dict[str, Any]:
        candidate = self.setup_connection(source_id, kind, connection)
        return self.test_connection(kind, candidate, options, probe_source_id=source_id, **({"probe_context": probe_context, "probe_receipt": probe_receipt} if probe_context else {}))

    def check_description_scope(self, source_id, kind, connection, allowlist, upload_ids, *, stop, timeout_s, probe_context=None, probe_receipt=None):
        """只读预检：保存源可沿用连接，编辑时仅显式留空的秘密沿用已保存值。"""
        from ..sources.scope_check import check_scope

        enumeration = None
        try:
            if source_id:
                stored = self.source_spec(source_id)
                if kind is not None and kind != stored.kind:
                    raise ValidationError("不能更改数据源类型")
                kind = stored.kind
                if connection is None:
                    connection = dict(stored.connection)
                else:
                    connection = dict(connection)
                    for key in _keep_blank_keys(kind):
                        if key in connection and connection[key] in (None, ""):
                            if key in stored.connection:
                                connection[key] = stored.connection[key]
                            else:
                                connection.pop(key)
            spec = self.build_spec(kind, connection or {}, self.normalize_options({"allowlist": allowlist}, kind))
            enumeration = self._probe_tables.begin(probe_context, spec, probe_receipt, source_id=source_id)
            files = [item for upload_id in dict.fromkeys(upload_ids) for item in self.uploads.description_originals(upload_id)]
            result = check_scope(spec, files, stop=stop, timeout_s=min(timeout_s, self.settings.sql_timeout_s),
                                 **({"table_enumeration": enumeration} if enumeration is not None else {}))
            return {**result, **self._probe_tables.finish(enumeration, success=result.get("status") == "ok" and not stop.is_set())}
        except Exception:
            # 不回显驱动错误或表单内容，避免秘密随预检失败返回浏览器。
            return {"status": "soft_failure", "reason": "暂时无法检查说明中的表名，请核对连接和上传资料后重试", "outside_scope": [], "not_in_database": [],
                    **self._probe_tables.finish(enumeration, success=False)}

    def replace_source_setup(self, source_id: str, spec: SourceSpec, options: dict[str, Any]) -> None:
        self.db.execute("UPDATE sources SET conn_enc = ?, options_json = ?, updated_at = ? WHERE id = ?",
                        (self.secrets.encrypt(dumps(spec.connection)), dumps(options), now_iso(), source_id))
        self._reset_runtime(source_id, spec)

    def build_spec(self, kind: str, connection: dict[str, Any], options: dict[str, Any]) -> SourceSpec:
        if kind not in kinds.REGISTRY:
            raise ValidationError(f"不支持的数据源类型：{kind}")
        conn = dict(connection or {})
        if not kinds.get(kind).remote:  # 本地文件库：上传的文件换成服务器路径
            upload_id = conn.pop("upload_id", None)
            if upload_id:
                conn["path"] = str(self.uploads.files(upload_id, "sqlite")[0])
            if not conn.get("path"):
                raise ValidationError("请先填写 SQLite 文件路径或上传文件")
            if not Path(conn["path"]).is_file():
                raise ValidationError("SQLite 文件不存在")
        spec = SourceSpec(kind=kind, connection=conn, allowlist=tuple(options.get("allowlist") or ()))
        try:
            spec.validate()
        except SourceSpecError as exc:
            raise ValidationError(str(exc)) from exc
        return spec

    def normalize_options(self, options: dict[str, Any] | None, kind: str | None = None) -> dict[str, Any]:
        """选项的保存形态；给了类型时表范围按类型规整（``normalize_allowlist``：ES 去掉 ``es.``）。会落盘的调用方都要给类型。"""
        options = dict(options or {})
        chat_model_id = options.get("chat_model_id")
        if chat_model_id is not None and (not isinstance(chat_model_id, str) or not chat_model_id.strip()):
            raise ValidationError("chat_model_id 必须是非空字符串或留空")
        raw_allowlist = options.get("allowlist")
        lines = raw_allowlist if isinstance(raw_allowlist, list) else str(raw_allowlist or "").splitlines()
        out: dict[str, Any] = {
            "allowlist": list(normalize_allowlist(kind, [str(a) for a in lines])),
            "sample_values": bool(options.get("sample_values", False)),
            # main 的描述选择器是可选步骤，按本次配置执行。
            "profile_columns": bool(options.get("profile_columns", False)),
            "profile_timeout_s": int(options.get("profile_timeout_s", 300)),
            # Legacy per-source settings remain readable but no longer impose
            # service caps. Administrators can cap an endpoint/model centrally.
            "profile_max_concurrency": None,
            "embedding_max_concurrency": None,
            "embedding_batch_size": options.get("embedding_batch_size"),
            "database_max_concurrency": options.get("database_max_concurrency"),
            "database_adaptive_concurrency": options.get("database_adaptive_concurrency", True),
            "load_throttle": options.get("load_throttle", True),
            "query_pacing_ratio": options.get("query_pacing_ratio", 0),
            "sample_row_threshold": options.get("sample_row_threshold", 5_000_000),
            "sample_size": options.get("sample_size", 10_000),
            "descriptions_upload_id": options.get("descriptions_upload_id") or None,
            "rules_upload_id": options.get("rules_upload_id") or None,
            "metadata_upload_id": options.get("metadata_upload_id") or None,
            "metadata": options.get("metadata"),
            "metadata_path": options.get("metadata_path") or None,
            "replace_rules": bool(options.get("replace_rules", False)),
            "chat_model_id": chat_model_id.strip() if isinstance(chat_model_id, str) else None,
        }
        if not 30 <= out["profile_timeout_s"] <= 1800:
            raise ValidationError("描述请求最长等待时间必须是 30 至 1800 秒之间的整数")
        database_concurrency = out["database_max_concurrency"]
        if isinstance(database_concurrency, str) and not database_concurrency.strip():
            database_concurrency = out["database_max_concurrency"] = None
        if database_concurrency is not None and (isinstance(database_concurrency, bool) or not isinstance(database_concurrency, int) or database_concurrency < 1):
            raise ValidationError("数据库查询并发上限必须留空或填写正整数")
        if not isinstance(out["database_adaptive_concurrency"], bool):
            raise ValidationError("数据库自动调整并发必须是布尔值")
        # 兼容旧请求的布尔字段；所有初始化与重建均使用自动并发。
        out["database_adaptive_concurrency"] = True
        if not isinstance(out["load_throttle"], bool):
            raise ValidationError("按源库负载自动放慢必须是布尔值")
        threshold = out["sample_row_threshold"]
        if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0:
            raise ValidationError("大表采样阈值必须是非负整数（0 = 不采样）")
        sample_size = out["sample_size"]
        if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size <= 0:
            raise ValidationError("样本行数必须是正整数")
        pacing_ratio = out["query_pacing_ratio"]
        if isinstance(pacing_ratio, bool) or not isinstance(pacing_ratio, (int, float)) or not 0 <= pacing_ratio <= 10 or not math.isfinite(pacing_ratio):
            raise ValidationError("查询间隔比例必须是 0 至 10 之间的有限数值")
        batch_size = out["embedding_batch_size"]
        if batch_size is not None and (isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1):
            raise ValidationError("向量每请求条数必须是正整数或自动")
        if out["metadata"] is not None and not isinstance(out["metadata"], dict):
            raise ValidationError("metadata 必须是 JSON 对象")
        if out["metadata_path"] is not None and not isinstance(out["metadata_path"], str):
            raise ValidationError("metadata_path 必须是服务器文件路径")
        for key, kind in (("descriptions_upload_id", "descriptions"), ("rules_upload_id", "rules"), ("metadata_upload_id", "metadata")):
            # 待转换的说明 / 规则也算存在：初始化任务会先把它转成标准格式
            if out[key] and self.uploads.pending_conversion(out[key]) is None:
                self.uploads.files(out[key], kind)
        return out

    def create_source(self, *, project_id: str, name: str | None, kind: str, connection: dict[str, Any], options: dict[str, Any] | None) -> dict[str, Any]:
        self.get_project(project_id)
        opts = self.normalize_options(options, kind)
        connection = _without_managed(kind, connection or {})
        # 表单刚测过同一份连接：并入那次判出的引擎管理键（ES 的风味），问答期就不必再探测
        connection.update(self._recent_updates.get(_managed_fingerprint(kind, connection), {}))
        spec = self.build_spec(kind, connection, opts)
        display = (name or "").strip() or spec.default_name()
        source_id = new_lower_id("s")
        now = now_iso()
        self.db.execute(
            "INSERT INTO sources(id, project_id, name, kind, conn_enc, options_json, status, active_version, table_count, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (source_id, project_id, display, kind, self.secrets.encrypt(dumps(spec.connection)), dumps(opts), "building", None, 0, now, now),
        )
        self._register_kerberos(source_id, spec)
        return self.get_source(source_id)

    def update_source_options(self, source_id: str, options: dict[str, Any]) -> None:
        current = self.get_source(source_id)
        merged = self.normalize_options({**current["options"], **options}, current["kind"])
        self.db.execute("UPDATE sources SET options_json = ?, updated_at = ? WHERE id = ?", (dumps(merged), now_iso(), source_id))

    def rename_source(self, source_id: str, name: str) -> dict[str, Any]:
        self._row(source_id)
        if not name.strip():
            raise ValidationError("显示名称不能为空")
        self.db.execute("UPDATE sources SET name = ?, updated_at = ? WHERE id = ?", (name.strip(), now_iso(), source_id))
        return self.get_source(source_id)

    # ---------- 自动重建计划 ----------
    def update_schedule(self, source_id: str, raw: dict[str, Any] | None) -> dict[str, Any]:
        """保存计划并清掉上一次自动触发的记录（旧记录对应的是旧计划）。"""
        self._row(source_id)
        schedule = parse_schedule(raw)
        self.db.execute("UPDATE sources SET schedule_json = ?, schedule_note_json = '', updated_at = ? WHERE id = ?", (dumps(schedule.to_dict()), now_iso(), source_id))
        return self.source_detail(source_id)

    def scheduled_sources(self) -> list[dict[str, Any]]:
        """开了自动重建的数据源：id、计划、上次触发记录、当前状态（检查协程用，不做完整投影）。"""
        out: list[dict[str, Any]] = []
        for row in self.db.query("SELECT id, name, status, active_version, schedule_json, schedule_note_json FROM sources WHERE schedule_json != ''"):
            schedule = parse_schedule(loads(row["schedule_json"], None))
            if schedule.enabled:
                out.append({"id": row["id"], "name": row["name"], "status": row["status"], "active_version": row["active_version"], "schedule": schedule, "note": loads(row["schedule_note_json"], None)})
        return out

    def set_schedule_note(self, source_id: str, note: dict[str, Any]) -> None:
        self.db.execute("UPDATE sources SET schedule_note_json = ? WHERE id = ?", (dumps(note), source_id))

    def set_source_status(self, source_id: str, status: str, *, active_version: int | None = None, table_count: int | None = None) -> None:
        sets = ["status = ?", "updated_at = ?"]
        params: list[Any] = [status, now_iso()]
        if active_version is not None:
            sets.extend(("active_version = ?", "embedding_rebuild_reason = NULL"))
            params.append(active_version)
        if table_count is not None:
            sets.append("table_count = ?")
            params.append(table_count)
        params.append(source_id)
        self.db.execute(f"UPDATE sources SET {', '.join(sets)} WHERE id = ?", tuple(params))

    def _source_upload_ids(self, row: Any) -> set[str]:
        """仅识别上传根目录内的上传件；不把服务器自有文件当上传件。"""
        import re

        options = loads(row["options_json"], {})
        ids = {str(value) for key, value in options.items() if key.endswith("_upload_id") and value}
        spec = self._spec_from_row(row)
        if not spec.kind_def.remote:
            path = Path(str(spec.connection.get("path") or ""))
            if self.uploads.owns(path):
                relative = path.resolve().relative_to(self.uploads.root.resolve())
                if len(relative.parts) > 1:
                    ids.add(relative.parts[0])
        return {value for value in ids if re.fullmatch(r"[0-9a-f]{32}", value)}

    def _deletion_uploads(self, source_id: str) -> dict[str, list[dict[str, str]]]:
        own = self._source_upload_ids(self._row(source_id))
        shared: set[str] = set()
        for row in self.db.query("SELECT * FROM sources WHERE id != ?", (source_id,)):
            shared.update(self._source_upload_ids(row))
        out: dict[str, list[dict[str, str]]] = {"deleted": [], "retained": []}
        for upload_id in sorted(own):
            # Include both original and converted files; internal conversion markers aren't uploads.
            names: set[str] = set()
            for directory in (self.uploads.directory(upload_id), self.uploads.source_directory(upload_id)):
                if directory.is_dir():
                    names.update(path.relative_to(directory).as_posix() for path in directory.rglob("*")
                                 if path.is_file() and path.name != "pending-conversion.json")
            for name in sorted(names):
                out["retained" if upload_id in shared else "deleted"].append({"id": upload_id, "name": name})
        return out

    def delete_summary(self, source_id: str, user_rules: Any) -> dict[str, Any]:
        """删除确认的引擎事实；用户规则跨版本按用户和标题去重，避免重建副本重复计数。"""
        from rubiksql_hb.tools.knowledge import USER_SCOPE_ALL_TAG, description_target, rule_owner

        row = self._row(source_id)
        versions = self.db.query("SELECT version FROM knowledge_versions WHERE source_id = ?", (source_id,))
        rules: dict[tuple[str, str], bool] = {}
        descriptions: set[tuple[str, str]] = set()
        users: set[str] = set()
        for version in versions:
            directory = version_dir(self.settings.knowledge_dir, source_id, version["version"])
            if not (directory / "meta.json").is_file():
                continue
            ws, _ = self.workspaces.open(source_id, version["version"], expected_dimension=None, lease=True)
            try:
                for item in user_rules._owned(ws, source_id, None):
                    owner = rule_owner(item.get("tags"))
                    users.add(owner)
                    key = (owner, item["title"])
                    if description_target(item.get("tags")):
                        descriptions.add(key)
                    else:
                        rules[key] = rules.get(key, False) or USER_SCOPE_ALL_TAG in (item.get("tags") or [])
            finally:
                self.workspaces.release(source_id, version["version"])
        return {
            "source_id": source_id, "knowledge_versions": len(versions), "never_built": self._never_built(row),
            "schedule_enabled": parse_schedule(loads(row["schedule_json"], None)).enabled,
            "experience_customized": load_assist(row["assist_json"], level="source") != assist_default(),
            "user_knowledge": {"users": len(users), "rules": len(rules), "modified_descriptions": len(descriptions),
                               "all_sources_rules": sum(rules.values())},
            "uploads": self._deletion_uploads(source_id),
        }

    def delete_source(self, source_id: str, *, in_use: bool, purge: bool = False, force: bool = False) -> dict[str, Any] | None:
        """删除数据源。

        ``purge`` is the additive admin path.  The default retains the legacy
        ``204`` behaviour and its existing build/dependency checks.
        """
        src = self.get_source(source_id)
        if purge:
            from ..jobs.dependencies import assert_source_deletable
            assert_source_deletable(self.db, source_id, has_knowledge=src["active_version"] is not None, purge=True)
        if in_use and not (purge and force):
            raise Conflict("有进行中的提问正在使用这个数据源，请稍后再试", code="source_in_use")
        if not purge and src["last_job"] and src["last_job"]["status"] in ("queued", "running", "pausing", "paused"):
            reason = "有暂停中的构建：请先继续或取消，再删除" if src["last_job"]["status"] == "paused" else "正在构建，请等待完成或取消"
            raise Conflict(reason, code="source_building")
        own_uploads = self._source_upload_ids(self._row(source_id))
        documents = getattr(self, "documents", None)
        if purge and documents is not None:
            documents.purge_source(source_id)
        shared_uploads: set[str] = set()
        for row in self.db.query("SELECT * FROM sources WHERE id != ?", (source_id,)):
            shared_uploads.update(self._source_upload_ids(row))
        if not purge:
            with self.db.tx() as cur:
                from ..jobs.dependencies import assert_source_deletable
                assert_source_deletable(self.db, source_id, has_knowledge=src["active_version"] is not None)
                cur.execute("DELETE FROM knowledge_versions WHERE source_id = ?", (source_id,))
                cur.execute("DELETE FROM sources WHERE id = ?", (source_id,))
        else:
            # Gather every dependent identity before deleting the parent.  The
            # live schema varies across upgraded installations, so each table
            # is guarded by PRAGMA metadata.
            tables = {r["name"] for r in self.db.query("SELECT name FROM sqlite_master WHERE type='table'")}
            columns = {table: {r["name"] for r in self.db.query(f"PRAGMA table_info({table})")} for table in tables}
            jobs = {r["id"] for r in self.db.query("SELECT id FROM jobs WHERE target_id=?", (source_id,))} if "jobs" in tables else set()
            admin_ids = {r["id"] for r in self.db.query("SELECT id FROM admin_diagnoses WHERE source_id=?", (source_id,))} if "source_id" in columns.get("admin_diagnoses", set()) else set()
            deleted_jobs = len(jobs)
            removed_files = 0
            deferred_deletes: list[str] = []
            with self.db.tx() as cur:
                owners = tuple(admin_ids | jobs)
                if owners:
                    marks = ",".join("?" * len(owners))
                    for table, col in (("request_baseline_history", "owner"), ("diagnosis_agent_items", "conversation_id")):
                        if col in columns.get(table, set()):
                            cur.execute(f"DELETE FROM {table} WHERE {col} IN ({marks})", owners)
                if admin_ids:
                    marks = ",".join("?" * len(admin_ids))
                    for table, col in (("admin_diagnosis_model_requests", "diagnosis_id"), ("admin_diagnosis_exchanges", "diagnosis_id")):
                        if table in tables and col in columns.get(table, set()):
                            cur.execute(f"DELETE FROM {table} WHERE {col} IN ({marks})", tuple(admin_ids))
                if jobs:
                    marks = ",".join("?" * len(jobs))
                    for table in ("job_events", "job_checkpoints"):
                        if table in tables and "job_id" in columns.get(table, set()):
                            cur.execute(f"DELETE FROM {table} WHERE job_id IN ({marks})", tuple(jobs))
                    cur.execute(f"DELETE FROM jobs WHERE id IN ({marks})", tuple(jobs))
                marks = "?"
                for table in ("knowledge_versions", "public_knowledge_entries", "public_knowledge_changes", "public_knowledge_receipts"):
                    if table in tables and "source_id" in columns.get(table, set()):
                        cur.execute(f"DELETE FROM {table} WHERE source_id={marks}", (source_id,))
                if "admin_diagnoses" in tables and "source_id" in columns.get("admin_diagnoses", set()):
                    cur.execute("DELETE FROM admin_diagnoses WHERE source_id=?", (source_id,))
                cur.execute("DELETE FROM sources WHERE id=?", (source_id,))
            self.workspaces.drop(source_id)
            self.knowledge_state.forget(source_id)
            path = self.settings.knowledge_dir / source_id
            if path.exists():
                try:
                    shutil.rmtree(path)
                    removed_files += 1
                except OSError:
                    deferred_deletes.append(str(path))
            CONNECTORS[src["kind"]].forget_source(source_id)
            with self._link_lock:
                self._link.pop(source_id, None)
                self._link_written_ok.pop(source_id, None)
            for upload_id in own_uploads - shared_uploads:
                self.uploads.discard(upload_id)
            return {"deleted_source_id": source_id, "purged_jobs": deleted_jobs,
                    "removed_files": removed_files, "deferred_deletes": deferred_deletes}
        self.workspaces.drop(source_id)
        self.knowledge_state.forget(source_id)
        shutil.rmtree(self.settings.knowledge_dir / source_id, ignore_errors=True)
        # 无条件清：连接里用没用过 Kerberos / 客户端证书 / 发现都无所谓，全部幂等
        CONNECTORS[src["kind"]].forget_source(source_id)
        with self._link_lock:
            self._link.pop(source_id, None)
            self._link_written_ok.pop(source_id, None)
        for upload_id in own_uploads - shared_uploads:
            self.uploads.discard(upload_id)

    def test_connection(self, kind: str, connection: dict[str, Any], options: dict[str, Any] | None, *, probe_context=None, probe_receipt=None, probe_source_id=None) -> dict[str, Any]:
        """表单里的连接测试：校验 + 体检；任何失败都以 ok=false 返回。阻塞调用，路由放线程池。"""
        connection = _without_managed(kind, connection or {})
        try:
            spec = self.build_spec(kind, connection, self.normalize_options(options, kind))
        except ValidationError as exc:
            from ..jobs.failures import classify
            observation = TestObservation(self.db, "connection", probe_source_id, source_id=probe_source_id)
            observation.secrets = _secret_values(kind, connection)
            return observation.finish({"ok": False, "elapsed_ms": 0, "tables_matched": 0, "steps": [], "error": exc.message, "stage": "config", "failure": classify(exc, phase="connect").as_dict()})
        enumeration = self._probe_tables.begin(probe_context, spec, probe_receipt, source_id=probe_source_id)
        result = self._probe(spec, source_key=None, **({"diagnosis_source_id": probe_source_id} if probe_source_id else {}), **({"table_enumeration": enumeration} if enumeration is not None else {}))
        if result.get("ok") and result.get("connection_updates"):
            if len(self._recent_updates) > 256:
                self._recent_updates.clear()
            self._recent_updates[_managed_fingerprint(kind, spec.connection)] = _managed_only(kind, result["connection_updates"])
        return {**result, **self._probe_tables.finish(enumeration, success=result["ok"])}

    def _probe(self, spec: SourceSpec, *, source_key: str | None, table_enumeration=None, diagnosis_source_id=None) -> dict[str, Any]:
        observation = TestObservation(self.db, "connection", diagnosis_source_id or source_key, source_id=diagnosis_source_id or source_key)
        observation.endpoint = connection_endpoint(spec)
        observation.secrets = _secret_values(spec.kind, spec.connection)
        return observation.finish(self._probe_impl(spec, source_key=source_key, table_enumeration=table_enumeration))

    def _probe_impl(self, spec: SourceSpec, *, source_key: str | None, table_enumeration=None) -> dict[str, Any]:
        """打开连接 + 内省，按步骤记录（表单测试与已保存源的体检共用）。``source_key`` 为数据源 id 时票据与发现记录落到该源名下。"""
        return probe_spec(spec, timeout_s=self.settings.sql_timeout_s, source_key=source_key, table_enumeration=table_enumeration)

    def source_table_names(self, source_id: str) -> dict[str, Any]:
        """活动版表名；旧 MySQL 缺实例事实时先用普通连接观测，再只读 meta。

        不打开知识工作区、不改发布文件；已发布或同连接缓存的实例事实直接复用。
        """
        src = self.get_source(source_id)
        version = src["active_version"]
        spec = self.source_spec(source_id)
        meta = self.knowledge_state.load_meta(source_id, version) if version else None
        if meta is None:
            raise Unprocessable("数据源尚未就绪", code="source_not_ready")
        meta = self.source_instance_meta(source_id, spec, meta)
        tables = self.knowledge_state.table_names(source_id, version, spec=spec)
        from ..sources.kinds import names_case_sensitive
        return {"version": version, "tables": tables, "case_sensitive_names": names_case_sensitive(src["kind"], meta)}

    @contextmanager
    def _source_tables_workspace(self, source_id: str, version: int | None):
        """活动版或明确指定的保留就绪版的表与字段；只读，不切换活动版本。"""
        if version is not None and (isinstance(version, bool) or not isinstance(version, int) or version < 1):
            raise ValidationError("知识库版本必须是正整数")
        src = self.get_source(source_id)
        if version is None:
            version = src["active_version"]
        else:
            record = self.db.one("SELECT state FROM knowledge_versions WHERE source_id = ? AND version = ?", (source_id, version))
            if record is None:
                raise NotFound(f"知识库版本不存在：{source_id} v{version}")
            if record["state"] == "retired":
                raise Gone(f"知识库版本已淘汰：v{version}", code="knowledge_version_retired")
            if record["state"] != "ready":
                raise Conflict(f"知识库版本尚不可查看：v{version}", code="knowledge_version_not_ready")
            # 缓存可能仍持有已被清理的工作区；明确历史读取先核对保留目录。
            if not (version_dir(self.settings.knowledge_dir, source_id, version) / "meta.json").is_file():
                raise NotFound(f"知识库版本目录不存在：{source_id} v{version}")
        if not version:
            raise Unprocessable("数据源尚未就绪", code="source_not_ready")
        ws, meta = self.workspaces.open(source_id, version, expected_dimension=None, lease=True)
        try:
            from ..sources.identifier_case import configured_view
            spec = self.source_spec(source_id)
            meta = self.source_instance_meta(source_id, spec, meta)
            ws, meta = configured_view(ws, meta, spec)
            yield src, version, ws, meta
        finally:
            self.workspaces.release(source_id, version)

    def source_tables(self, source_id: str, version: int | None = None, *, defer_fallback_descriptions: bool = False,
                      table: str | None = None, offset: int = 0, limit: int | None = None,
                      search: str = "", include_columns: bool = True,
                      column_offset: int = 0, column_limit: int | None = None) -> dict:
        with self._source_tables_workspace(source_id, version) as (src, actual_version, ws, meta):
            return self._source_tables_impl(source_id, src, actual_version, ws, meta,
                                            defer_fallback_descriptions=defer_fallback_descriptions,
                                            table=table, offset=offset, limit=limit, search=search,
                                            include_columns=include_columns, column_offset=column_offset,
                                            column_limit=column_limit)

    def _source_tables_impl(self, source_id: str, src: dict[str, Any], version: int, ws: Any, meta: Any, *,
                            defer_fallback_descriptions: bool = False, table: str | None = None,
                            offset: int = 0, limit: int | None = None, search: str = "",
                            include_columns: bool = True, column_offset: int = 0,
                            column_limit: int | None = None) -> dict:
        from rubiksql_hb.identifiers import RelationIdentifier
        from ..hb.projected_rows import source_rows
        paged = limit is not None or not include_columns
        if offset < 0 or (limit is not None and not 1 <= limit <= 100):
            raise ValidationError("分页参数无效")
        tables = source_rows(ws, ws.entities.Table, source_id, ["name", "desc", "n_rows", "pks", "knowledge_metadata"],
                             equal={"name": table} if table is not None else None,
                             order_by="name", offset=offset, limit=limit, search=search)
        names = {row["name"] for row in tables}
        # This directory serves the admin DTO and starter date overview. Full
        # values/diagnostics remain in get_col_info's explicit profile views.
        # Project before decoding: per-column comparison/sample arrays can repeat
        # the whole catalog, although neither directory consumer reads them.
        metrics_fields = dict.fromkeys(("distinct_count", "database_statistics", "min", "max",
                                        "min_truncated", "max_truncated", "row_count", "observed_at"))
        metrics_fields["sampling"] = dict.fromkeys(("sampled", "exact", "row_count", "row_count_is_estimate",
            "row_count_source", "method", "sample_rows", "sample_size", "skipped", "skip_reason", "label", "is_view"))
        columns = source_rows(ws, ws.entities.Column, source_id, ["table_name", "name", "datatype_orig", "datatype_anno", "desc", "is_pk", "fk_ref", "profile_metrics", "knowledge_metadata"],
                              members={"table_name": names}, json_fields={"profile_metrics": metrics_fields}, defer_profile_descriptions=defer_fallback_descriptions,
                              order_by="name", offset=column_offset, limit=column_limit) if include_columns and names else []
        synonyms = source_rows(ws, ws.entities.Synonym, source_id, ["table_name", "col_name", "synonym"],
                               members={"table_name": names, "col_name": {row["name"] for row in columns}}) if columns else []
        synonyms_by_column: dict[tuple[str, str], list] = {}
        for synonym in synonyms:
            synonyms_by_column.setdefault((synonym["table_name"], synonym["col_name"]), []).append(synonym["synonym"])
        by_table: dict[str, list] = {}
        for c in columns:
            deferred = c.pop("_description_deferred", False)
            item = {k: v for k, v in c.items() if k not in {"table_name", "datatype_orig"}}
            metadata = c.get("knowledge_metadata") or {}
            has_documentation = any(metadata.get(key) for key in (
                "description", "meaning", "semantic_type", "data_format", "expected_values", "value_descriptions",
                "evidence", "claims", "conflicts",
            ))
            description_source = ("fallback" if deferred else "none" if not str(c.get("desc") or "").strip() else
                                  "admin_manual" if metadata.get("description_source") == "admin_manual" else
                                  "fallback" if is_fallback_description(c) else
                                  "metadata" if metadata.get("description") or metadata.get("meaning") else
                                  "llm" if metadata.get("description_source") == "llm" else
                                  "metadata" if has_documentation else "database")
            item.update(datatype=c.get("datatype_orig"), desc_source=description_source, desc_deferred=deferred,
                        synonyms=synonyms_by_column.get((c["table_name"], c["name"]), []))
            by_table.setdefault(c["table_name"], []).append(item)
        result = []
        assist = src.get("assist") or {}
        table_examples = (assist.get("table_examples_by_version") or {}).get(str(version))
        if table_examples is None:
            table_examples = (assist.get("table_examples") or {}) if assist.get("table_examples_version") == version else {}
        from ..knowledge.table_readings import TableReadings
        with TableReadings(self.settings.knowledge_dir / source_id) as readings:
            read_times = readings.table_times(version)
        # Views always read anew and never enter the reusable store. Their
        # successfully observed column metrics still carry the reading date.
        for column in columns:
            metrics = column.get("profile_metrics") or {}
            if metrics.get("row_count") is not None and metrics.get("observed_at"):
                read_times.setdefault(column["table_name"], metrics["observed_at"])
        for record in sorted(tables, key=lambda t: t["name"]):
            relation = RelationIdentifier.from_stable_id(record["name"])
            examples = table_examples.get(record["name"], {})
            result.append({**record, "relation_id": record["name"], "schema_name": relation.schema or "", "name": relation.relation,
                           "examples": examples.get("items", []),
                           "statistics_read_at": read_times.get(record["name"]), "columns": by_table.get(record["name"], [])})
        from ..sources.kinds import names_case_sensitive
        response = {"version": meta.version, "tables": result,
                    "case_sensitive_names": names_case_sensitive(src.get("kind"), meta)}
        if paged:
            from .table_directory import directory_counts
            total, counts = directory_counts(ws, source_id, search=search, table_name=table)
            for item in result:
                item["column_count"], item["described_column_count"] = counts.get(item["relation_id"], (0, 0))
                item["columns_loaded"] = include_columns
            response.update(total=total, total_columns=sum(c[0] for c in counts.values()),
                            described_columns=sum(c[1] for c in counts.values()), offset=offset, limit=limit)
        return response

    def source_columns(self, source_id: str, table: str, version: int | None = None, *, offset: int = 0, limit: int = 100) -> dict:
        if not table or offset < 0 or not 1 <= limit <= 100:
            raise ValidationError("必须指定准确的表及有效分页参数")
        page = self.source_tables(source_id, version, table=table, limit=1,
                                  defer_fallback_descriptions=True, column_offset=offset, column_limit=limit)
        if not page["tables"]:
            raise NotFound("指定版本中没有这个表", code="description_target_missing")
        item = page["tables"][0]
        return {"version": page["version"], "table": table, "columns": item["columns"],
                "total": item["column_count"], "offset": offset, "limit": limit}

    def column_description(self, source_id: str, version: int, table: str, column: str) -> dict:
        """Read one complete stored description from the exact retained version."""
        if not table or not column:
            raise ValidationError("必须指定准确的表和字段")
        with self._source_tables_workspace(source_id, version) as (_, _, ws, meta):
            from ..hb.projected_rows import source_rows
            rows = source_rows(ws, ws.entities.Column, source_id, ["desc"], equal={"table_name": table, "name": column})
            if len(rows) != 1:
                raise NotFound("指定版本中没有这个字段", code="description_target_missing")
            return {"version": meta.version, "description": rows[0].get("desc") or ""}

    # ---------- 版本 ----------
    def next_version(self, source_id: str) -> int:
        row = self.db.one("SELECT COALESCE(MAX(version), 0) AS v FROM knowledge_versions WHERE source_id = ?", (source_id,))
        return int(row["v"]) + 1

    def record_version(self, source_id: str, version: int, state: str, **fields: Any) -> None:
        """写一条版本记录。没传的字段沿用已记录的值：淘汰旧版只改状态，构建时间、维度、触发方式都要留给「历史构建」看。"""
        existing = self.db.one("SELECT * FROM knowledge_versions WHERE source_id = ? AND version = ?", (source_id, version))
        merged = {**(dict(existing) if existing else {"table_count": 0, "triggered_by": "manual"}), **fields}
        self.db.execute(
            "INSERT OR REPLACE INTO knowledge_versions(source_id, version, built_at, embedding_model_id, dimension, table_count, state, error, triggered_by) VALUES (?,?,?,?,?,?,?,?,?)",
            (source_id, version, merged.get("built_at"), merged.get("embedding_model_id"), merged.get("dimension"), merged.get("table_count", 0), state, merged.get("error"), merged.get("triggered_by") or "manual"),
        )

    def versions(self, source_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self.db.query("SELECT * FROM knowledge_versions WHERE source_id = ? ORDER BY version", (source_id,))]


def _secret_values(kind: str, connection: dict[str, Any]) -> tuple[str, ...]:
    """脱敏用：注册表声明为秘密的全部字段值（含 URL 编码形式）；类型不认识时按全部类型的秘密键名取。"""
    from ..hb.database.config import secret_values

    kd = kinds.REGISTRY.get(kind)
    if kd is not None:
        return secret_values(kd, connection)
    keys = {f.key for k in kinds.REGISTRY.values() for f in k.fields if f.secret}
    return tuple(v for key, v in dict(connection or {}).items() if key in keys and isinstance(v, str) and v)


def _managed_keys(kind: str) -> frozenset[str]:
    kd = kinds.REGISTRY.get(kind)
    return frozenset(f.key for f in kd.fields if f.managed) if kd is not None else frozenset()


def _without_managed(kind: str, connection: dict[str, Any]) -> dict[str, Any]:
    managed = _managed_keys(kind)
    return {key: value for key, value in dict(connection).items() if key not in managed}


def _managed_only(kind: str, updates: dict[str, Any]) -> dict[str, Any]:
    managed = _managed_keys(kind)
    return {key: value for key, value in dict(updates).items() if key in managed}


def _managed_fingerprint(kind: str, connection: dict[str, Any]) -> str:
    import hashlib

    kd = kinds.REGISTRY.get(kind)
    try:
        # 测试时与建源时一份连接可能一个写 URL、一个已规整：按保存形态比
        normalized = kinds_engine.normalize(kd, connection) if kd is not None else dict(connection)
    except SourceSpecError:
        normalized = dict(connection)
    material = dumps({"kind": kind, "connection": _without_managed(kind, normalized)})
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def probe_spec(spec: SourceSpec, *, timeout_s: float, source_key: str | None, table_enumeration=None) -> dict[str, Any]:
    """打开连接 + 内省，按步骤记录（表单测试、已保存源的体检与 doctor 共用）。``source_key`` 为数据源 id 时票据与发现记录落到该源名下。"""
    from ..jobs.failures import classify
    from ..hb.database.elasticsearch.scope import IndexScopeError

    watch = Stopwatch()
    recorder = StepRecorder()
    handle = None
    failed_step: str | None = None
    error: str | None = None
    tables = 0
    table_names: list[str] = []
    classified = None
    kd = spec.kind_def
    probed = None
    es_indices = None
    skipped: list[tuple[str, str]] = []
    enumeration = {"table_enumeration": table_enumeration} if table_enumeration is not None else {}
    # 该类型能走 TLS 而这次没开：建连被对端直接断开时，分类会提示「服务端可能开着 HTTPS」
    plaintext = kd.tls_when is not None and not spec.tls()

    def inspect_scope(record):
        nonlocal tables, table_names, es_indices, skipped
        check_indices = getattr(CONNECTORS[spec.kind], "check_indices", None)
        if check_indices is not None:
            es_indices = check_indices(handle, spec)
            table_names = [f"{kd.caps.pseudo_schema}.{item.name}" for item in es_indices if item.reason is None]
            if not table_names:
                raise IndexScopeError(es_indices)
            skipped_indices = sum(item.reason is not None for item in es_indices)
            extra = f"，已跳过 {skipped_indices} 个索引" if skipped_indices else ""
        else:
            try:
                schema = introspect(handle, spec, include_counts=False, **enumeration)
            except AllTablesFailed as exc:
                skipped = exc.skipped
                raise
            table_names = schema.table_names()
            skipped = schema.skipped
            extra = f"，已跳过 {len(skipped)} 个对象" if skipped else ""
        tables = len(table_names)
        if tables == 0:
            raise ValueError("表范围没有匹配到任何表")
        record.detail = f"匹配 {tables} 张表{extra}"

    try:
        handle = open_database(spec.kind, spec.connection, sqlite_path=spec.connection.get("path"), timeout_s=timeout_s,
                               steps=recorder, source_key=source_key, source_allowlist=spec.allowlist)
        if kd.caps.real_steps:
            probed = handle.connector.probe(handle)
        else:
            # Acquire and return the pooled session before reading the catalog.
            # From this point on, an object failure belongs to scope.
            def connect():
                with handle.engine.connect():
                    pass

            watch_connect = Stopwatch()
            try:
                retry_source_read(connect, timeout_s)
            except Exception as exc:  # noqa: BLE001
                failure = classify(exc, phase="connect", plaintext=plaintext)
                message = public_error(exc, handle.secrets)
                explained = explain_failure(message)
                guessed = {"source_auth": "handshake", "source_database": "database", "source_tls": "tls"}.get(failure.code)
                guessed = guessed or (explained[0] if explained else _guess_step(message))
                recorder.fail(guessed, RuntimeError(message), ms=watch_connect.ms)
                raise StepFailure(guessed, exc) from exc
            tls_on = spec.tls()
            for key in ("resolve", "tcp", *(("tls",) if tls_on else ()), *(("ticket",) if kinds.uses_kerberos(spec.kind, spec.connection) else ()), "handshake", "session", "database"):
                if not any(r.key == key for r in recorder.records):
                    recorder.ok(key)
        with recorder.step("scope") as record:
            inspect_scope(record)
    except StepFailure as failure:
        classified = classify(failure, phase="introspect", plaintext=plaintext).as_dict()
        failed_step = failure.step
        error = classified["exception"]
    except Exception as exc:  # noqa: BLE001
        classified = classify(exc, phase="introspect", plaintext=plaintext).as_dict()
        message = classified["exception"] or public_error(exc)
        failed_step = _guess_step(message)
        recorder.fail(failed_step, exc)
        error = message
    finally:
        if handle is not None:
            handle.dispose()
    steps = recorder.finish(failed_step, kd.steps)
    if spec.tls() and spec.tls_verify() == "off":
        mark_warn(steps, "tls", TLS_OFF_WARNING)
    for step in steps:
        # 黑盒驱动的解析 / TLS / 认证几步是补上的占位，耗时都算在 scope（惰性建连 + 内省）里
        step["timing_recorded"] = kd.caps.real_steps and step["status"] != "skipped"
    if failed_step:
        secrets = getattr(handle, "secrets", ()) or _secret_values(spec.kind, spec.connection)
        if secrets:
            error = redact(error, secrets) if error is not None else None
            classified = {key: redact(value, secrets) if isinstance(value, str) else value
                          for key, value in classified.items()}
        for step in steps:
            if step["key"] == failed_step:
                # StepRecorder 的短摘要不作为完整诊断；所有失败分支都使用同一条脱敏异常链。
                step["detail"] = error
                step["hint"] = classified["hint"] if classified and failed_step == "scope" else step_hint(
                    failed_step, RuntimeError(error or ""), kind=spec.kind,
                    error_code=classified["code"] if classified is not None else None,
                )
    out: dict[str, Any] = {"ok": failed_step is None, "elapsed_ms": watch.ms, "tables_matched": tables, "tables": table_names, "steps": steps, "error": error, "stage": failed_step}
    if classified is not None:
        out["failure"] = classified
    if es_indices is not None:
        out["es_indices"] = [asdict(item) for item in es_indices]
    if skipped:
        out["skipped_objects"] = [{"name": name, "reason": reason} for name, reason in skipped]
    if recorder.discovered:
        out["discovered"] = recorder.discovered
    if probed is not None and probed.server:
        # 真分步测试的服务端回显（ES：版本、发行版、风味、探测证据）
        out["server"] = dict(probed.server)
    if probed is not None and probed.connection_updates:
        # 引擎管理的连接键（ES 判出的风味）：由调用方按注册表声明写回
        out["connection_updates"] = dict(probed.connection_updates)
    return out
