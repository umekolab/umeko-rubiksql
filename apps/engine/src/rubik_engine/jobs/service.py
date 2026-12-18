"""长任务：数据源接入（source_build）与检索模型切换重建（embedding_rebuild）。一个 worker 串行执行。

自动重建计划由 `_schedule_worker` 每 `SCHEDULE_TICK_S` 检查一次：到点就走同一个 `enqueue_source_build`，
不另起一套构建流程。
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import threading
import time
from contextlib import ExitStack, contextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from ..build_version import get_build_version
from ..catalog import CatalogService
from ..concurrency.pools import finish_pool_task, save_in_pool, submit_in_pool
from ..errors import Conflict, EngineError, NotFound, Unprocessable
from ..ids import new_id
from ..knowledge.activity import ActivityTracker, format_duration, heartbeat_message
from ..knowledge.builder import (
    PHASE_LABELS,
    PHASES,
    BuildCancelled,
    BuildInterrupted,
    Builder,
    BuildInput,
    BuildObserver,
    cleanup_versions,
    phase_percent,
)
from ..knowledge.convert import Progress as ConvertProgress
from ..knowledge.convert import ConversionDeferred, convert_upload
from ..knowledge.checkpoint import BuildCheckpoint, fingerprint
from ..knowledge.build_identity import source_configuration
from ..knowledge.table_readings import TableReadings
from ..knowledge.pause import BuildPauseControl
from ..knowledge.profile_requests import configuration_failure, congestion_failure, failure_reason, retry_delay
from ..knowledge.schedule import due_slot, local_now
from ..knowledge.user_rules import UserRules
from ..knowledge.versions import WorkspaceCache, version_dir
from ..llm.models import ModelService
from ..llm.request_facts import endpoint_identity, request_fact_scope
from ..knowledge.build_facts import span as fact_span
from ..settings import Settings
from ..storage import Database
from ..storage.db import now_iso
from ..storage.events import JOB_EVENTS, EventLog
from .failures import Failure, classify, recoverable, stored_failure, _HINTS, _MESSAGES
from .recovery import resume_metadata

RESTART_MESSAGE = "服务重启，任务中断，可以重新发起"
PAUSED_BUILD_MESSAGE = "这个数据源已有暂停的构建，请先继续或取消该任务"
#: 被服务重启打断的任务最多自动重发这么多次；再被打断就标失败，交给人处理（多半是任务本身把进程搞挂了）
MAX_AUTO_RESTARTS = 2
AUTO_RETRY_DELAYS_S = (5, 15, 45, 120)
BUILD_RETRY_CODE = "build_retry_scheduled"
SCHEDULE_TICK_S = 30
#: 心跳：多久没有任何事件就写一条「仍在做 X」；watchdog 的检查周期；同阶段 progress 事件的最小落库间隔
HEARTBEAT_AFTER_S = 15.0
WATCHDOG_TICK_S = 5.0
PROGRESS_EVENT_MIN_INTERVAL_S = 1.0
STALL_HINTS = {
    "convert": "对话模型把上传的资料逐段转换成标准格式，长文件要几分钟；在模型页测试默认对话模型是否正常。",
    "connect": "连接准备很慢通常是 DNS、Kerberos 或 ZooKeeper 发现在等待；可在「连接」区块测试连接。",
    "introspect": "远程库上的精确计数与取值探测可能很慢；可在源库侧查看该语句是否在执行。确认无进展可取消，缩小「允许查询的表」后重建。",
    "statistics": "字段统计会对每张表做精确聚合，大表可能很慢；可在源库侧查看该语句是否在执行。确认无进展可取消，缩小表范围后重建。",
    "profile": "对话模型响应慢；在模型页测试默认对话模型，或调低「描述请求并发上限」。",
    "embedding": "检索模型响应慢；在模型页测试连接，或调低「Embedding 请求并发上限」。",
    "write": "写入知识库工作区慢：检查引擎数据目录所在磁盘的速度与剩余空间。",
    "verify": "回读校验慢：检查引擎数据目录所在磁盘的速度与剩余空间。",
    "import_rules": "规则向量逐条生成；检索模型响应慢时会停在这里。",
    "publish": "落盘慢：检查引擎数据目录所在磁盘。",
    "rebuild": "整体重建按数据源顺序进行；卡住的通常是当前数据源的精确统计或模型请求。",
}
log = logging.getLogger(__name__)


def _open_previous_knowledge(workspaces, source_id, version, **options):
    try:
        return workspaces.open(source_id, version, expected_dimension=None, **options)
    except NotFound:
        return None
    except Conflict as exc:
        if exc.code != "knowledge_outdated":
            raise
        return None


class _JobRun:
    """一个执行中任务的进程内状态：活动登记、事件节流与停滞判定用；任务结束即丢弃。"""

    def __init__(self, job_id: str, kind: str, target_id: str) -> None:
        self.job_id = job_id
        self.storage_lock = threading.RLock()
        self.finished = False
        self.kind = kind
        self.target_id = target_id
        self.retry_profile = False
        self.tracker = ActivityTracker()
        self.started = time.monotonic()
        self.started_at = now_iso()
        self.phase = "connect"
        self.phase_started = time.monotonic()
        self.last_event = time.monotonic()
        #: 最近一次「真实活动」：progress / info / warn 事件或活动登记变化
        self.last_real = time.monotonic()
        self.last_progress_event: tuple[str, int, float] | None = None
        self.stalled_phase: str | None = None
        self.stage_timings: dict[str, dict[str, Any]] = {}
        self.elapsed_offset_ms = 0
        self.phase_offset_ms = 0
        self.progress_floor = 0

    def elapsed_ms(self) -> int:
        return self.elapsed_offset_ms + int((time.monotonic() - self.started) * 1000)

    def timings(self, *, finished: bool = False) -> dict[str, dict[str, Any]]:
        """Persist wall duration of each sequential stage, never sums of SQL durations."""
        result = {phase: dict(value) for phase, value in self.stage_timings.items()}
        if self.phase in result:
            result[self.phase].update(elapsed_ms=self.phase_offset_ms + int((time.monotonic() - self.phase_started) * 1000), finished=finished)
        return result


class _Observer(BuildObserver):
    def __init__(self, service: JobService, run: _JobRun, *, phase_prefix: str | None = None, source_id: str | None = None) -> None:
        self.service, self.run = service, run
        self.tracker = run.tracker
        self.phase_prefix = phase_prefix
        self.source_id = source_id

    def _phase(self, phase: str) -> str:
        return self.phase_prefix or phase

    def info(self, phase: str, message: str, **payload: Any) -> None:
        self.service._event(self.run, "info", self._phase(phase), message, payload)

    def warn(self, phase: str, message: str, **payload: Any) -> None:
        self.service._event(self.run, "warn", self._phase(phase), message, payload)
        log.warning("job=%s source=%s phase=%s %s", self.run.job_id, self.run.target_id, phase, message)

    def fact(self, phase: str, kind: str, data: dict[str, Any]) -> None:
        self.service._fact(self.run, phase, kind, {**data, "source_id": data.get("source_id") or self.source_id})

    async def wait_facts(self):
        await self.service._wait_fact_capacity(self.run)


class JobService:
    def __init__(self, db: Database, settings: Settings, models: ModelService, catalog: CatalogService, workspaces: WorkspaceCache, *, pause_grace_s: float = 60.0,
                 user_rules: UserRules | None = None, assist: Any | None = None,
                 clock: Callable[[], datetime] | None = None) -> None:
        self.db = db
        self.user_rules = user_rules or UserRules(catalog, workspaces, models)
        self.settings = settings
        self.models = models
        self.catalog = catalog
        self.workspaces = workspaces
        self.assist = assist
        self._clock = clock or (lambda: datetime.now(UTC))
        self.events = EventLog(db, JOB_EVENTS)
        self._queue: asyncio.Queue[str] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._worker: asyncio.Task | None = None
        self._scheduler: asyncio.Task | None = None
        self._cancel: set[str] = set()
        self.pause_grace_s = pause_grace_s
        self._pause: dict[str, BuildPauseControl] = {}
        self._lock = threading.Lock()
        self._runs: dict[str, _JobRun] = {}
        #: 排队任务最近一次写出的排队提示，没变就不重复写事件
        self._queue_notes: dict[str, str] = {}
        self._admission = threading.RLock()
        self._fact_deliveries: dict[str, Any] = {}
        self._retry_timers: dict[str, asyncio.TimerHandle] = {}
        from ..knowledge.public_knowledge import PublicKnowledge
        self.public_knowledge = PublicKnowledge(self)

    # ---------- 生命周期 ----------
    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        """Synchronous bootstrap; async application startup uses start_async."""
        self._bind_start(loop)
        self._recover_start()
        self._start_tasks(loop)

    async def start_async(self, loop: asyncio.AbstractEventLoop) -> None:
        self._bind_start(loop)
        await save_in_pool(self._recover_start)
        self._start_tasks(loop)

    def _bind_start(self, loop):
        self.events.bind_loop(loop)
        self._loop = loop
        self._queue = asyncio.Queue()

    def _recover_start(self):
        self.public_knowledge.recover_receipts()
        self.cleanup_retained()
        # A crash after accepting pause must never silently resume the job.
        for row in self.db.query("SELECT id FROM jobs WHERE status='pausing'"):
            self._mark_paused(row["id"])
        for row in self.db.query("SELECT source_id, version FROM knowledge_versions WHERE state = 'building'"):
            saved = self.db.one("SELECT 1 FROM job_checkpoints c JOIN jobs j ON j.id=c.job_id "
                "WHERE (j.status IN ('queued','running','pausing','paused') OR (j.status='failed' AND j.retained_until IS NOT NULL)) AND c.scope=? AND c.key='version' AND c.value=?",
                (row["source_id"], str(row["version"])))
            if saved:
                continue
            self.catalog.record_version(row["source_id"], row["version"], "failed", error=RESTART_MESSAGE)
            shutil.rmtree(version_dir(self.settings.knowledge_dir, row["source_id"], row["version"]), ignore_errors=True)
        for row in self.db.query("SELECT id, kind, target_id, restarts FROM jobs WHERE status = 'running'"):
            if row["restarts"] >= MAX_AUTO_RESTARTS and not self._has_checkpoint(row["id"]):
                self._finish(row["id"], "failed", failure=Failure(code="restart_exhausted", category="restart",
                    message=f"服务反复重启，这次构建已经自动重新开始 {row['restarts']} 次，仍然被打断。",
                    hint="确认服务稳定后再重新开始。", exception=f"{RESTART_MESSAGE}；已自动重新发起 {row['restarts']} 次仍被中断"))
                if row["kind"] == "source_build" and row["target_id"]:
                    self._settle_source(row["target_id"])
                continue
            self._requeue_interrupted(row["id"], row["restarts"] + 1)
        for row in self.db.query("SELECT id FROM jobs WHERE status = 'queued' ORDER BY created_at"):
            self._enqueue_job(row["id"])

    def _start_tasks(self, loop):
        self._worker = loop.create_task(self._run_worker())
        self._scheduler = loop.create_task(self._schedule_worker())

    def _requeue_interrupted(self, job_id: str, restarts: int) -> None:
        """有检查点则保留进度续跑；旧任务没有已保存输出时才按原逻辑重发。"""
        row = self.db.one("SELECT status FROM jobs WHERE id=?", (job_id,))
        if row is None or row["status"] == "paused":
            return
        if row["status"] == "pausing":
            self._mark_paused(job_id)
            return
        if self._has_checkpoint(job_id):
            row = self.db.one("SELECT phase, progress FROM jobs WHERE id=?", (job_id,))
            run = self._runs.get(job_id)
            payload = self._last_job_payload(job_id)
            if run:
                payload.update(elapsed_ms=run.elapsed_ms(), stage_timings=run.timings(), job_started_at=run.started_at)
            message = f"服务重启，已保留构建进度，将从未完成处继续（第 {restarts} 次恢复）"
            self.events.append(job_id, "info", {**payload, "code": "resuming", "restarts": restarts,
                "progress": row["progress"], "stage_progress": (payload.get("stage_timings") or {}).get(row["phase"], {}).get("progress")},
                phase=row["phase"], message=message, before_write=lambda cur: cur.execute(
                    "UPDATE jobs SET status='queued', message=?, error=NULL, error_code=NULL, hint=NULL, "
                    "finished_at=NULL, activity=NULL, stalled=0, restarts=? WHERE id=?", (message, restarts, job_id)))
            return
        message = f"服务重启，任务中断，已自动重新发起（第 {restarts} 次）"
        self.events.append(job_id, "info", {"code": "restarted", "restarts": restarts, "progress": 0}, phase="queued", message=message,
            before_write=lambda cur: cur.execute(
                "UPDATE jobs SET status='queued', phase='queued', progress=0, message=?, error=NULL, error_code=NULL, hint=NULL, "
                "started_at=NULL, finished_at=NULL, last_activity_at=NULL, activity=NULL, stalled=0, restarts=? WHERE id=?",
                (message, restarts, job_id)))
        log.warning("job=%s 被服务重启打断，已自动重新发起（第 %s 次）", job_id, restarts)

    def _has_checkpoint(self, job_id: str) -> bool:
        return self.db.one("SELECT 1 FROM job_checkpoints WHERE job_id=? LIMIT 1", (job_id,)) is not None

    def _last_job_payload(self, job_id: str) -> dict:
        # A warning can follow the latest progress event without carrying timings.
        row = self.db.one("SELECT payload_json FROM job_events WHERE job_id=? "
            "AND json_type(payload_json, '$.stage_timings')='object' ORDER BY seq DESC LIMIT 1", (job_id,))
        return json.loads(row["payload_json"] or "{}") if row else {}

    async def stop(self) -> None:
        for task, name in ((self._scheduler, "自动重建检查"), (self._worker, "后台任务 worker")):
            if task is None:
                continue
            task.cancel()
            with suppress(asyncio.CancelledError):
                try:
                    await task
                except Exception:  # noqa: BLE001 —— 关机路径不能抛，但异常要留痕
                    log.exception("%s异常退出", name)
        for timer in self._retry_timers.values():
            timer.cancel()
        self._retry_timers.clear()
        for delivery in list(self._fact_deliveries.values()):
            await delivery.drain()
        self._fact_deliveries.clear()

    async def _storage(self, function, *args, **kwargs):
        """Own the complete sync operation, including repeated shutdown cancellation."""
        # Model-fact callbacks are synchronous, so reuse the existing ordered
        # serializer. Flush their preceding records before the next job action.
        for delivery in list(self._fact_deliveries.values()):
            await delivery.flush_async()
        return await save_in_pool(function, *args, **kwargs)

    # ---------- 自动重建计划 ----------
    async def _schedule_worker(self) -> None:
        while True:
            await asyncio.sleep(SCHEDULE_TICK_S)
            try:
                await self._storage(self.tick_schedules)
            except Exception:  # noqa: BLE001 —— 一次检查失败不能让协程退出
                log.exception("自动重建检查失败")

    def tick_schedules(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """检查一遍所有开了自动重建的数据源：到点、这个点还没处理过 → 排一个重建任务；撞上别的任务就跳过并记下原因。

        返回本次处理的记录（测试与日志用）。错过的时间点不补跑，由 `due_slot` 的宽限期决定。
        """
        now = now or local_now()
        self.cleanup_retained()
        handled: list[dict[str, Any]] = []
        for src in self.catalog.scheduled_sources():
            slot = due_slot(src["schedule"], now)
            if slot is None:
                continue
            slot_iso = slot.isoformat(timespec="seconds")
            note = src["note"] or {}
            if note.get("slot") == slot_iso:
                continue
            record: dict[str, Any] = {"slot": slot_iso, "at": now.isoformat(timespec="seconds"), "result": "started", "message": "", "job_id": None}
            if self.db.one("SELECT id FROM jobs WHERE kind='source_build' AND target_id=? AND status IN ('pausing','paused')", (src["id"],)):
                record.update(result="skipped", message=PAUSED_BUILD_MESSAGE)
            elif not src["active_version"]:
                record.update(result="skipped", message="数据源还没有建成的知识库，等它建成后再按计划重建")
            elif self.db.one("SELECT id FROM jobs WHERE kind = 'embedding_rebuild' AND status IN ('queued','running','pausing','paused')"):
                record.update(result="skipped", message="正在切换检索模型，这次自动重建跳过")
            else:
                try:
                    # 正在重建 / 缺模型等情况由入队自己拒绝，原因原样记下
                    record["job_id"] = self.enqueue_source_build(src["id"], triggered_by="schedule")
                    record["message"] = "已按计划开始重建"
                except EngineError as exc:
                    record.update(result="skipped", message=exc.message)
            self.catalog.set_schedule_note(src["id"], record)
            log.info("自动重建 %s（%s）：%s %s", src["name"], slot_iso, record["result"], record["message"])
            handled.append({"source_id": src["id"], **record})
        return handled

    # ---------- 查询 ----------
    def get(self, job_id: str, *, tail: int = 10) -> dict[str, Any]:
        row = self.db.one("SELECT * FROM jobs WHERE id = ?", (job_id,))
        if row is None:
            raise NotFound("任务不存在")
        tail = max(0, min(int(tail), 200))
        events = self.db.query("SELECT seq, at, level, phase, message, payload_json FROM job_events WHERE job_id = ? ORDER BY seq DESC LIMIT ?", (job_id, tail))
        from ..storage.db import loads
        from .progress import executed_stages, queue_started_at
        run = self._runs.get(job_id) if row["status"] in ("running", "pausing") else None
        payload = self._last_job_payload(job_id)
        timings = run.timings() if run else payload.get("stage_timings", {})
        stages = executed_stages(self.db, job_id)
        for stage in stages:
            stage.update({key: value for key, value in timings.get(stage["phase"], {}).items()
                          if key in ("elapsed_ms", "started_at", "finished", "progress")})
        view = stored_failure(self.db, row)
        events_tail = [{"seq": t["seq"], "at": t["at"], "level": t["level"], "phase": t["phase"], "message": t["message"], "payload": loads(t["payload_json"], {})} for t in reversed(events)]
        if view.get("failure"):
            for event in events_tail:
                if event["phase"] in {"failed", "cancelled"}:
                    event["payload"] = {**event["payload"], **view["failure"], "error": view["failure"]["message"]}
                    event["message"] = view["failure"]["message"]
        return {
            **view, **self._resume_view(row), "server_now": now_iso(), "stalled": bool(row["stalled"]),
            "cancelling": job_id in self._cancel,
            "queued_at": queue_started_at(self.db, job_id, row["created_at"]),
            "elapsed_ms": run.elapsed_ms() if run else payload.get("elapsed_ms", 0),
            "stage_timings": timings,
            "stages": stages,
            "events_tail": events_tail,
        }

    def logs(self, job_id: str, *, after: int = 0, limit: int = 200, through: int | None = None) -> dict[str, Any]:
        """Page the complete persisted history until whole-job age expiry; through fixes its upper seq."""
        if self.db.one("SELECT id FROM jobs WHERE id = ?", (job_id,)) is None:
            raise NotFound("任务不存在")
        from ..storage.db import loads
        limit = max(1, min(int(limit), 200))
        bounds = self.db.one("SELECT COUNT(*) AS n, MIN(seq) AS first, MAX(seq) AS last FROM job_events WHERE job_id = ? AND (? IS NULL OR seq <= ?)", (job_id, through, through))
        last = bounds["last"]
        rows = self.db.query("SELECT seq, at, level, phase, message, payload_json FROM job_events WHERE job_id = ? AND seq > ? AND seq <= ? ORDER BY seq LIMIT ?", (job_id, max(0, after), last or 0, limit + 1))
        events = [{"seq": row["seq"], "at": row["at"], "level": row["level"], "phase": row["phase"], "message": row["message"], "payload": loads(row["payload_json"], {})} for row in rows[:limit]]
        return {"events": events, "retained_count": bounds["n"], "first_seq": bounds["first"], "last_seq": last,
                "event_keep": 0, "retention_days": int(self.settings.job_retention_days),
                "next_after": events[-1]["seq"] if len(rows) > limit else None}

    def list(self, limit: int = 20, *, kind: str | None = None) -> list[dict[str, Any]]:
        if kind:
            return [{**stored_failure(self.db, r), **self._resume_view(r), "cancelling": r["id"] in self._cancel} for r in self.db.query("SELECT * FROM jobs WHERE kind=? ORDER BY created_at DESC, rowid DESC LIMIT ?", (kind, limit))]
        return [{**stored_failure(self.db, r), **self._resume_view(r), "cancelling": r["id"] in self._cancel} for r in self.db.query("SELECT * FROM jobs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,))]

    def _resume_view(self, row) -> dict[str, Any]:
        return resume_metadata(self.db, row, now=self._clock())

    def diagnosis(self, job_id: str, *, view: str = "full") -> dict[str, Any]:
        from .diagnosis import build_diagnosis
        return build_diagnosis(self, job_id, view=view)

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._admission:
            return self._cancel_job(job_id)

    def _cancel_job(self, job_id: str) -> dict[str, Any]:
        row = self.db.one("SELECT status, target_id, kind FROM jobs WHERE id = ?", (job_id,))
        if row is None:
            raise NotFound("任务不存在")
        if row["status"] in ("queued", "paused") or (row["status"] == "failed" and self.get(job_id, tail=0)["resumable"]):
            self._finish(job_id, "cancelled")
            if row["kind"] == "source_build" and row["target_id"]:
                self._settle_source(row["target_id"])
            return {"status": "cancelled"}
        if row["status"] in ("running", "pausing"):
            with self._lock:
                self._cancel.add(job_id)
            # Running source statements are interrupted now, not after they finish.
            self._pause_control(job_id).cancel()
            run = self._runs.get(job_id)
            if run is not None and not run.tracker.cancelling:
                run.tracker.cancelling = True
                self._event(run, "info", run.phase, "已受理取消，等待当前操作结束后停止", {"code": "cancelling"})
            return {"status": "cancelling"}
        return {"status": row["status"]}

    def _pause_control(self, job_id: str) -> BuildPauseControl:
        with self._lock:
            return self._pause.setdefault(job_id, BuildPauseControl(self.pause_grace_s))

    def pause(self, job_id: str) -> dict[str, Any]:
        with self._admission:
            return self._pause_job(job_id)

    def _pause_job(self, job_id: str) -> dict[str, Any]:
        row = self.db.one("SELECT status,kind,phase,progress FROM jobs WHERE id=?", (job_id,))
        if row is None:
            raise NotFound("任务不存在")
        if row["kind"] == "public_knowledge":
            raise Conflict("公共说明更新不支持暂停，可以等待完成或取消本次修改", code="pause_unsupported")
        if row["status"] == "queued":
            self._mark_paused(job_id)
            return {"status": "paused"}
        if row["status"] == "running":
            message = "已受理暂停，等待当前操作结束"
            def update(cur):
                cur.execute("UPDATE jobs SET status='pausing', message=?, stalled=0, hint=NULL WHERE id=?", (message, job_id))
            run = self._runs.get(job_id)
            payload = {"code": "pausing", "status": "pausing", "progress": row["progress"]}
            if run:
                self._event(run, "info", run.phase, message, payload, before_write=update)
            else:
                self.events.append(job_id, "info", payload, phase=row["phase"], message=message, before_write=update)
            self._pause_control(job_id).request()
            return {"status": "pausing"}
        return {"status": row["status"]}

    def _mark_paused(self, job_id: str) -> None:
        row = self.db.one("SELECT phase, progress FROM jobs WHERE id=?", (job_id,))
        if row is None:
            return
        run = self._runs.get(job_id)
        payload = self._last_job_payload(job_id)
        if run:
            payload.update(elapsed_ms=run.elapsed_ms(), stage_timings=run.timings(), job_started_at=run.started_at)
        message = f"已暂停（已完成 {row['progress']}%）"
        self.events.append(job_id, "info", {**payload, "code": "paused", "status": "paused", "progress": row["progress"]},
                           phase=row["phase"], message=message, before_write=lambda cur: cur.execute(
                               "UPDATE jobs SET status='paused', message=?, finished_at=NULL, activity=NULL, stalled=0, hint=NULL WHERE id=?", (message, job_id)))

    def resume(self, job_id: str) -> dict[str, Any]:
        with self._admission:
            return self._resume(job_id)

    def _resume(self, job_id: str) -> dict[str, Any]:
        self.cleanup_retained()
        row = self.db.one("SELECT * FROM jobs WHERE id=?", (job_id,))
        if row is None:
            raise NotFound("任务不存在")
        failed = row["status"] == "failed" and self._resume_view(row)["resumable"]
        if row["status"] != "paused" and not failed:
            return {"status": row["status"]}
        if failed:
            if row["kind"] == "source_build":
                self._assert_source_build_available(row["target_id"])
                self._validate_source_build_models(self.catalog.get_source(row["target_id"])["options"])
            elif blocking := self._active_jobs_hint():
                raise Conflict(f"{blocking}，请先完成或取消后再继续", code="job_active")
        # Each source in an embedding rebuild is checked, including candidates
        # completed before the pause but not yet activated.
        for saved in self.db.query("SELECT scope FROM job_checkpoints WHERE job_id=? AND key='version'", (job_id,)):
            BuildCheckpoint(self.db, job_id, saved["scope"]).child("control").set("recheck_structure", True)
        with self._lock:
            self._pause.pop(job_id, None)
        message = "已继续，等待从保存的进度恢复"
        resume_phase = (row["resume_phase"] or row["phase"]) if failed else row["phase"]
        def update(cur):
            cur.execute("UPDATE jobs SET status='queued', phase=?, message=?, error=NULL, error_code=NULL, hint=NULL, finished_at=NULL, activity=NULL, stalled=0, retained_until=NULL, retained_bytes=0, resume_reason=NULL, resume_phase=NULL WHERE id=?", (resume_phase, message, job_id))
            if row["kind"] == "source_build":
                cur.execute("UPDATE sources SET status=?, updated_at=? WHERE id=?", ("building", now_iso(), row["target_id"]))
        self.events.append(job_id, "info", {**self._last_job_payload(job_id), "code": "resumed", "status": "queued", "progress": row["progress"],
                           "resumable": False, "retained_until": None, "retained_bytes": 0, "resume_reason": None,
                           "error": None, "hint": None},
                           phase=resume_phase, message=message, before_write=update)
        assert self._queue is not None, "JobService 未启动"
        self._enqueue_job(job_id)
        self._announce_queue()
        return {"status": "queued"}

    # ---------- 用例：数据源与检索模型的变更都以「入队一个任务」收尾 ----------
    def create_source(self, *, project_id: str, name: str | None, kind: str, connection: dict[str, Any], options: dict[str, Any] | None) -> dict[str, Any]:
        """新建数据源并立即接入；入队失败（缺检索模型、缺默认对话模型）就把刚建的记录删掉，不留下没有知识库的空壳。"""
        source = self.catalog.create_source(project_id=project_id, name=name, kind=kind, connection=connection, options=options)
        try:
            job_id = self.enqueue_source_build(source["id"])
        except Exception:
            self.catalog.delete_source(source["id"], in_use=False)
            raise
        return {"source": self.catalog.get_source(source["id"]), "job_id": job_id}

    def rebuild_source(self, source_id: str, options: dict[str, Any] | None, *, allowlist: list[str] | str | None = None,
                       reuse_database_readings: bool = True) -> str:
        """重建：表范围有变化先用原连接体检，通过后保存选项并入队。"""
        source = self.catalog.get_source(source_id)
        self._assert_source_build_available(source_id)
        patch = dict(options or {})
        if allowlist is not None:
            patch["allowlist"] = allowlist
        if "allowlist" in patch:
            current = self.catalog.normalize_options(source["options"], source["kind"])["allowlist"]
            candidate = self.catalog.normalize_options({**source["options"], **patch}, source["kind"])["allowlist"]
            if candidate != current:
                result = self.catalog.probe_allowlist(source_id, candidate)
                if not result["ok"]:
                    raise Unprocessable(result["error"] or "表范围检查失败", code="allowlist_probe_failed", detail=result)
            patch["allowlist"] = candidate
        if patch:
            self.catalog.update_source_options(source_id, patch)
        return self.enqueue_source_build(source_id, reuse_database_readings=reuse_database_readings)

    def setup_source(self, source_id: str, *, kind: str, connection: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
        """未构建成功的源重新接入：与创建共用校验、模型要求和构建队列，保留原 id。"""
        candidate = self.catalog.setup_connection(source_id, kind, connection)
        self._assert_source_build_available(source_id)
        opts = self.catalog.normalize_options(options, kind)
        spec = self.catalog.build_spec(kind, candidate, opts)
        self._validate_source_build_models(opts)
        self.catalog.replace_source_setup(source_id, spec, opts)
        job_id = self.enqueue_source_build(source_id)
        return {"source": self.catalog.get_source(source_id), "job_id": job_id}

    def activate_embedding(self, model_id: str, *, rebuild: bool) -> dict[str, Any]:
        """切换检索模型：没有任何知识库时直接标记生效；已有知识库必须带 rebuild=true，以一个整体重建任务收尾。"""
        target = self.models.get_embedding(model_id)
        blocking = self._active_jobs_hint()
        if blocking:
            raise Conflict(f"{blocking}，请先继续或取消任务再切换检索模型", code="job_active")
        has_knowledge = self.embedding_activation_preflight()["has_knowledge"]
        if has_knowledge and not rebuild:
            raise Conflict("已有知识库，应用检索模型需要重建全部知识库，请确认重建后再应用", code="rebuild_required")
        if not has_knowledge:
            self.models.mark_active_embedding(model_id)
            return {"job_id": None, "embedding": self.models.get_embedding(model_id).public()}
        job_id = self.enqueue_embedding_rebuild(target.id)
        return {"job_id": job_id, "embedding": target.public()}

    def embedding_activation_preflight(self) -> dict[str, Any]:
        """只读检查供表单在保存候选前调用，不替代应用时的检查。"""
        active = self.models.active_embedding()
        blocking = self._active_jobs_hint()
        knowledge_count = sum(s["active_version"] is not None for s in self.catalog.list_sources())
        has_knowledge = knowledge_count > 0
        return {"active_embedding_id": active.id if active else None, "has_active_embedding": active is not None,
                "knowledge_count": knowledge_count, "has_knowledge": has_knowledge, "requires_rebuild": has_knowledge, "can_activate": blocking is None,
                "blocking_message": f"{blocking}，请先继续或取消任务再切换检索模型" if blocking else None}

    # ---------- 创建 ----------
    def _assert_source_build_available(self, source_id: str) -> None:
        active = self.db.one("SELECT id, status FROM jobs WHERE kind IN ('source_build','public_knowledge') AND target_id = ? AND status IN ('queued','running','pausing','paused')", (source_id,))
        if active:
            message = PAUSED_BUILD_MESSAGE if active["status"] in ("pausing", "paused") else "这个数据源已有接入任务在进行"
            raise Conflict(message, code="job_active")
        if self.db.one("SELECT id FROM jobs WHERE kind='embedding_rebuild' AND status IN ('queued','running','pausing','paused')"):
            raise Conflict("检索模型整体重建正在进行或已暂停，请先继续或取消该任务", code="job_active")

    def enqueue_source_build(self, source_id: str, *, triggered_by: str = "manual", reuse_database_readings: bool = True) -> str:
        with self._admission:
            self._assert_source_build_available(source_id)
            source = self.catalog.get_source(source_id)
            self._validate_source_build_models(source["options"])
            self._clear_retained_for_source(source_id, "已从头开始新的构建")
            job_id = self._insert("source_build", source_id, triggered_by)
        with TableReadings(self.settings.knowledge_dir / source_id) as readings:
            readings.set_job_intent(job_id, reuse_database_readings and triggered_by == "manual", triggered_by)
        self.catalog.set_source_status(source_id, "building")
        return job_id

    def _validate_source_build_models(self, options: dict[str, Any]) -> None:
        if self.models.active_embedding() is None:
            raise Unprocessable("尚未配置检索模型，请先在「模型 → 检索模型」里添加并应用", code="embedding_missing")
        if options.get("profile_columns", False):
            model_id = options.get("chat_model_id")
            try:
                model = self.models.get_chat(model_id) if model_id else (None if self.settings.strict_source_chat_model else self.models.default_chat())
            except Exception:
                model = None
            if model is None:
                raise Unprocessable("已启用描述整理，请配置数据源对话模型后初始化", code="chat_model_missing")

    def enqueue_embedding_rebuild(self, embedding_id: str) -> str:
        with self._admission:
            blocking = self._active_jobs_hint()
            if blocking:
                raise Conflict(f"{blocking}，请先继续或取消任务再切换检索模型", code="job_active")
            return self._insert("embedding_rebuild", embedding_id, "embedding")

    def _active_jobs_hint(self) -> str | None:
        """挡住切换检索模型的任务说清楚是哪个：暂停后忘了处理的任务会一直挡着，管理员得知道去哪个数据源继续或取消。"""
        rows = self.db.query("SELECT kind, target_id, status FROM jobs WHERE kind IN ('source_build','embedding_rebuild','public_knowledge') AND status IN ('queued','running','pausing','paused','cancelling') ORDER BY created_at")
        if not rows:
            return None
        state = {"queued": "在排队", "running": "正在进行", "pausing": "正在暂停", "paused": "已暂停", "cancelling": "正在取消"}
        parts = []
        for row in rows[:3]:
            if row["kind"] in ("source_build", "public_knowledge"):
                try:
                    name = self.catalog.get_source(row["target_id"])["name"]
                except NotFound:
                    name = row["target_id"]
                parts.append(f"数据源「{name}」的构建任务{state[row['status']]}")
            else:
                parts.append(f"检索模型整体重建{state[row['status']]}")
        return "、".join(parts) + (f" 等 {len(rows)} 个任务" if len(rows) > 3 else "")

    def _insert(self, kind: str, target_id: str, triggered_by: str) -> str:
        job_id = new_id()
        self.events.append(job_id, "info", {}, phase="queued", message="已提交，等待开始", before_write=lambda cur: cur.execute(
            "INSERT INTO jobs(id, kind, target_id, status, phase, progress, message, created_at, triggered_by, engine_version) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (job_id, kind, target_id, "queued", "queued", 0, "已提交，等待开始", now_iso(), triggered_by, get_build_version())))
        assert self._queue is not None, "JobService 未启动"
        self._enqueue_job(job_id)
        self._announce_queue()
        return job_id

    def _enqueue_job(self, job_id):
        assert self._queue is not None, "JobService 未启动"
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        loop = self._loop or getattr(self._queue, "_loop", None)
        if loop is not None and current is not loop:
            loop.call_soon_threadsafe(self._queue.put_nowait, job_id)
        else:
            self._queue.put_nowait(job_id)

    def _job_label(self, row: dict[str, Any]) -> str:
        if row["kind"] == "public_knowledge":
            return "公共说明更新"
        if row["kind"] == "embedding_rebuild":
            return "检索模型整体重建"
        try:
            return f"数据源「{self.catalog.get_source(row['target_id'])['name']}」的接入"
        except Exception:  # noqa: BLE001 —— 数据源已删除等：提示不能拖垮入队
            return "另一个数据源的接入"

    def _announce_queue(self) -> None:
        """构建任务一次只执行一个：给每个排队任务写明前面还有几个、正在执行的是哪个，不让它只显示「等待开始」。"""
        from .progress import queue_started_at

        try:
            active = self.db.one("SELECT kind, target_id FROM jobs WHERE status IN ('running','pausing') LIMIT 1")
            if active is None:
                return  # 工作线程马上取下一个；它开始执行时再写
            label = self._job_label(active)
            queued = sorted(self.db.query("SELECT id, created_at FROM jobs WHERE status='queued' "
                                          "AND message NOT LIKE '构建遇到临时故障，将在%'"),
                            key=lambda r: queue_started_at(self.db, r["id"], r["created_at"]))
            for ahead, row in enumerate(queued, start=1):
                message = f"排队中：前面还有 {ahead} 个任务，正在执行{label}"
                if self._queue_notes.get(row["id"]) == message:
                    continue
                self.events.append(row["id"], "info", {"code": "queue_position", "ahead": ahead, "running": label}, phase="queued", message=message,
                    before_write=lambda cur: cur.execute("UPDATE jobs SET message=? WHERE id=? AND status='queued'", (message, row["id"])))
                self._queue_notes[row["id"]] = message
        except Exception:  # noqa: BLE001 —— 排队提示不能拖垮入队和工作线程
            log.exception("排队提示写入失败")

    # ---------- 执行 ----------
    def _last_build_retry(self, job_id):
        row = self.db.one("SELECT payload_json FROM job_events WHERE job_id=? "
                          "AND json_extract(payload_json, '$.code')=? ORDER BY seq DESC LIMIT 1",
                          (job_id, BUILD_RETRY_CODE))
        return json.loads(row["payload_json"]) if row else {}

    def _wake_build_after(self, job_id, delay):
        if job_id not in self._retry_timers:
            def wake():
                self._retry_timers.pop(job_id, None)
                self._enqueue_job(job_id)
            self._retry_timers[job_id] = asyncio.get_running_loop().call_later(delay, wake)

    def _queue_build_retry(self, run, failure, attempt, delay):
        with self._admission:
            status = self.db.one("SELECT status FROM jobs WHERE id=?", (run.job_id,))["status"]
            if run.job_id in self._cancel:
                self._finish(run.job_id, "cancelled")
                if run.kind == "source_build":
                    self._settle_source(run.target_id)
                return False
            if status == "pausing":
                self._mark_paused(run.job_id)
                return False
            if status != "running":
                return False
            with run.storage_lock:
                self._save_build_retry(run, failure, attempt, delay)
                run.finished = True
            return True

    def _save_build_retry(self, run, failure, attempt, delay):
        message = f"构建遇到临时故障，将在 {delay:g} 秒后从已保存的进度继续（第 {attempt} 次自动恢复）。{failure.message}"
        self.events.append(run.job_id, "warn", {
            **self._last_job_payload(run.job_id), "code": BUILD_RETRY_CODE,
            "status": "queued", "attempt": attempt, "delay_s": delay,
            "retry_at": (self._clock() + timedelta(seconds=delay)).isoformat(),
            "failure_code": failure.code, "detail": failure.exception, "progress": run.progress_floor,
            "elapsed_ms": run.elapsed_ms(), "stage_timings": run.timings(), "job_started_at": run.started_at,
        }, phase=run.phase, message=message, before_write=lambda cur: cur.execute(
            "UPDATE jobs SET status='queued', message=?, activity=NULL, stalled=0, hint=NULL "
            "WHERE id=? AND status='running'", (message, run.job_id)))

    @staticmethod
    def _build_retry_wait(row, failure, exc, attempt):
        if row["kind"] not in {"source_build", "embedding_rebuild"} or attempt >= len(AUTO_RETRY_DELAYS_S):
            return None
        model_delay = None
        if failure.code in {"embedding_failed", "profile_failed", "chat_failed"} and not configuration_failure(exc):
            model_delay = retry_delay(exc, attempt + 1)
            if model_delay is None and congestion_failure(exc):
                model_delay = 0
        source_transient = recoverable(failure) and failure.code in {
            "source_unreachable", "source_timeout", "source_connect_timeout",
        }
        if failure.code == "source_discover":
            source_transient = congestion_failure(exc)
        if model_delay is not None or source_transient:
            return max(AUTO_RETRY_DELAYS_S[attempt], model_delay or 0)
        return None

    async def _run_worker(self) -> None:
        assert self._queue is not None
        while True:
            job_id = await self._queue.get()
            row = (await self._storage(self.db.one, "SELECT * FROM jobs WHERE id = ?", (job_id,)))
            if row is None or row["status"] != "queued":
                continue
            retry = await self._storage(self._last_build_retry, job_id)
            if retry:
                remaining = (datetime.fromisoformat(retry["retry_at"]) - self._clock()).total_seconds()
                if remaining > 0:
                    self._wake_build_after(job_id, remaining)
                    continue
            started_at = now_iso()
            resuming = await self._storage(self._has_checkpoint, job_id)
            # Retained history must be read before changing queued -> running.
            # Both reads wait off-loop; cancelled recovery remains queued.
            payload = await self._publication_worker(self._last_job_payload, job_id) if resuming else {}
            changed = await self._storage(self.db.execute, "UPDATE jobs SET status='running', started_at=?, phase=?, last_activity_at=?, stalled=0, engine_version=? WHERE id=? AND status='queued'",
                (row["started_at"] or started_at, row["phase"] if resuming else "connect", started_at, get_build_version(), job_id))
            if not changed:
                continue
            run = _JobRun(job_id, row["kind"], row["target_id"])
            run.retry_profile = retry.get("failure_code") != "profile_failed" and retry.get("attempt", 0) < len(AUTO_RETRY_DELAYS_S)
            if resuming:
                run.started_at = row["started_at"] or started_at
                run.phase = row["phase"]
                run.progress_floor = row["progress"]
                run.elapsed_offset_ms = payload.get("elapsed_ms", 0)
                run.stage_timings = payload.get("stage_timings") or {}
                run.phase_offset_ms = run.stage_timings.get(run.phase, {}).get("elapsed_ms", 0)
            self._runs[job_id] = run
            self._queue_notes.pop(job_id, None)
            (await self._storage(self._announce_queue))
            watchdog = asyncio.create_task(self._watchdog(run))
            log.info("job=%s kind=%s target=%s 开始执行", job_id, row["kind"], row["target_id"])
            try:
                if row["kind"] == "source_build":
                    with request_fact_scope(self._fact_callback(run, lambda: run.phase)):
                        await self._build_source(job_id, run)
                elif row["kind"] == "public_knowledge":
                    stopping = threading.Event()
                    def check_public():
                        if stopping.is_set():
                            raise BuildInterrupted()
                        if job_id in self._cancel:
                            raise BuildCancelled()
                    preparing = submit_in_pool(
                        "builds", self.public_knowledge.execute, job_id, check_public,
                        lambda phase, pct, msg: self._progress(job_id, phase, pct, msg, stage_progress=pct))
                    try:
                        await asyncio.shield(preparing)
                    except asyncio.CancelledError:
                        # Do not close workspace/database resources under the publishing thread.
                        stopping.set()
                        with suppress(Exception):
                            await finish_pool_task(preparing)
                        raise
                    await self._publication_worker(self._finish, job_id, "done")
                else:
                    with request_fact_scope(self._fact_callback(run, lambda: run.phase)):
                        await self._rebuild_embedding(job_id, run)
                log.info("job=%s 完成，用时 %s", job_id, format_duration(run.elapsed_ms() / 1000))
            except BuildCancelled:
                await self._publication_worker(self._finish, job_id, "cancelled")
                log.info("job=%s 已取消（%s）", job_id, run.phase)
                if row["kind"] == "source_build":
                    (await self._storage(self._settle_source, row["target_id"]))
            except BaseException as exc:  # noqa: BLE001 —— 关停保留续跑状态，其余异常写终态
                public_change = (await self._storage(self.db.one, "SELECT state FROM public_knowledge_changes WHERE job_id=?", (job_id,))) if row["kind"] == "public_knowledge" else None
                if public_change and public_change[0] == "applied":
                    await self._publication_worker(self._finish, job_id, "done")
                    if isinstance(exc, asyncio.CancelledError):
                        raise
                    continue
                status = (await self._storage(self.db.one, "SELECT status FROM jobs WHERE id=?", (job_id,)))["status"]
                if isinstance(exc, (asyncio.CancelledError, BuildInterrupted)) and status == "pausing" and job_id not in self._cancel:
                    await self._publication_worker(self._mark_paused, job_id)
                    if isinstance(exc, asyncio.CancelledError):
                        raise
                    continue
                if isinstance(exc, (asyncio.CancelledError, BuildInterrupted)) and (await self._storage(self._has_checkpoint, job_id)) and job_id not in self._cancel:
                    await self._publication_worker(self._requeue_interrupted, job_id, row["restarts"] + 1)
                    if isinstance(exc, asyncio.CancelledError):
                        raise
                    continue
                if job_id in self._cancel:
                    # 已受理取消：当前语句被中断或超时抛出的异常就是取消的结果，不算失败
                    await self._publication_worker(self._finish, job_id, "cancelled")
                    log.info("job=%s 已取消（%s，当前操作以 %s 结束）", job_id, run.phase, type(exc).__name__)
                    if row["kind"] == "source_build":
                        (await self._storage(self._settle_source, row["target_id"]))
                    if isinstance(exc, asyncio.CancelledError):
                        raise
                    continue
                failure = classify(exc, phase=run.phase, activity=run.tracker.snapshot().text)
                if isinstance(exc, asyncio.CancelledError):
                    failure = Failure(code="restart", category="restart", message=_MESSAGES["restart"], hint=_HINTS["restart"], exception=failure.exception or RESTART_MESSAGE)
                attempt = retry.get("attempt", 0)
                delay = self._build_retry_wait(row, failure, exc, attempt)
                if delay is not None:
                    if await self._publication_worker(self._queue_build_retry, run, failure, attempt + 1, delay):
                        self._enqueue_job(job_id)
                    continue
                await self._publication_worker(lambda: self._finish(job_id, "failed", failure=failure))
                log.exception("job=%s source=%s phase=%s 失败 code=%s：%s", job_id, row["target_id"], run.phase, failure.code, failure.message)
                if row["kind"] == "source_build":
                    (await self._storage(self._settle_source, row["target_id"]))
                if isinstance(exc, asyncio.CancelledError):
                    raise
            finally:
                await finish_pool_task(asyncio.create_task(self._cleanup_run(job_id, watchdog)))

    async def _cleanup_run(self, job_id, watchdog):
        # Intentional watchdog cancellation belongs to this shielded cleanup
        # task. It must never swallow a new cancellation of the job worker.
        watchdog.cancel()
        try:
            with suppress(asyncio.CancelledError):
                await watchdog
            await self._drain_fact_delivery(job_id)
        finally:
            await finish_pool_task(submit_in_pool("saves", self._forget_run, job_id))

    def _forget_run(self, job_id):
        # The same lock also guards publication transactions: never take it on
        # the event loop, even for this otherwise memory-only cleanup.
        with self._lock:
            self._runs.pop(job_id, None)
            self._cancel.discard(job_id)
            self._pause.pop(job_id, None)

    # ---------- 事件：进度节流、一次性事实、心跳、停滞 ----------
    async def _drain_fact_delivery(self, job_id):
        delivery = self._fact_deliveries.pop(job_id, None)
        if delivery is not None:
            await delivery.drain()

    def _fact(self, run: _JobRun, phase: str, kind: str, data: dict[str, Any]) -> None:
        """Append observations without changing activity, stage timing or stall state."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            self._save_fact(run, phase, kind, data)
            return
        from ..runs.event_delivery import BufferedEventEmitter, event_buffer_bytes
        delivery = self._fact_deliveries.get(run.job_id)
        if delivery is None:
            delivery = self._fact_deliveries[run.job_id] = BufferedEventEmitter(
                self.events, run.job_id, offload=True, buffer_bytes=event_buffer_bytes(self.settings))
        delivery.defer(self._save_fact, run, phase, kind, dict(data))

    def _fact_callback(self, run, phase, *, source_id=None):
        def emit(kind, data):
            self._fact(run, phase() if callable(phase) else phase, kind,
                       {**data, **({"source_id": source_id} if source_id is not None else {})})
        emit.wait_capacity = lambda: self._wait_fact_capacity(run)
        return emit

    async def _wait_fact_capacity(self, run):
        delivery = self._fact_deliveries.get(run.job_id)
        if delivery is not None:
            await delivery.wait_capacity()

    def _save_fact(self, run, phase, kind, data):
        try:
            self.events.append(run.job_id, "fact", {**data, "code": kind,
                "source_id": data.get("source_id") or (run.target_id if run.kind == "source_build" else None)},
                phase=phase, message="构建诊断事实")
        except Exception:
            log.warning("job=%s 诊断事实未保存", run.job_id)

    def _event(self, run: _JobRun, level: str, phase: str, message: str, payload: dict[str, Any], *, before_write=None) -> None:
        with run.storage_lock:
            if not run.finished:
                return self._event_saved(run, level, phase, message, payload, before_write=before_write)

    def _event_saved(self, run: _JobRun, level: str, phase: str, message: str, payload: dict[str, Any], *, before_write=None) -> None:
        """落一条事件；除心跳外都算真实活动（更新 last_activity_at、清停滞标记）。"""
        now = time.monotonic()
        run.last_event = now
        activity_update = None
        if level != "heartbeat":
            run.last_real = now
            if run.stalled_phase is not None:
                run.stalled_phase = None
                activity_update = ("UPDATE jobs SET stalled=0, last_activity_at=?, activity=? WHERE id=?", (now_iso(), message, run.job_id))
            else:
                activity_update = ("UPDATE jobs SET last_activity_at=?, activity=? WHERE id=?", (now_iso(), message, run.job_id))
        def update(cur):
            if before_write is not None:
                before_write(cur)
            if activity_update is not None:
                cur.execute(*activity_update)
        self.events.append(run.job_id, level, {**payload, "elapsed_ms": run.elapsed_ms(), "job_started_at": run.started_at, "stage_timings": run.timings()}, phase=phase, message=message, before_write=update)

    def _progress(self, job_id: str, phase: str, percent: int, message: str, *, stage_progress: int | None = None) -> None:
        run = self._runs.get(job_id)
        if run is None:
            # 不在执行中（如启动恢复）：沿用最简单的写法
            self.events.append(job_id, "progress", {"progress": percent, "stage_progress": stage_progress}, phase=phase, message=message,
                before_write=lambda cur: cur.execute("UPDATE jobs SET phase=?, progress=?, message=? WHERE id=?", (phase, percent, message, job_id)))
            return
        with run.storage_lock:
            if not run.finished:
                self._progress_saved(run, phase, percent, message, stage_progress=stage_progress)

    def _progress_saved(self, run: _JobRun, phase: str, percent: int, message: str, *, stage_progress: int | None = None) -> None:
        # Keep the floor/phase snapshot and its commit in the same per-run order.
        job_id = run.job_id
        now = time.monotonic()
        percent = max(percent, run.progress_floor)
        run.progress_floor = percent
        if phase != run.phase or phase not in run.stage_timings:
            log.info("job=%s phase=%s 开始（前一阶段 %s 用时 %s）", job_id, phase, run.phase, format_duration(now - run.phase_started))
            if run.phase in run.stage_timings:
                run.stage_timings[run.phase].update(elapsed_ms=run.phase_offset_ms + int((now - run.phase_started) * 1000), finished=True)
            run.phase, run.phase_started = phase, now
            run.phase_offset_ms = 0
            run.stage_timings[phase] = {"started_at": now_iso(), "elapsed_ms": 0, "finished": False, "progress": stage_progress}
        if stage_progress is not None:
            stage_progress = max(stage_progress, run.stage_timings[phase].get("progress") or 0)
            run.stage_timings[phase]["progress"] = stage_progress
        run.last_real = now
        run.tracker.enter(message)
        state_update = ("UPDATE jobs SET phase=?, progress=?, message=?, last_activity_at=?, activity=?, stalled=0 WHERE id=?", (phase, percent, message, now_iso(), message, job_id))
        if run.stalled_phase is not None:
            run.stalled_phase = None
        # 节流：同阶段、距上一条不足 1 秒、阶段内百分比变化不足 1 个点的丢弃；阶段的 0% 与 100% 永远保留
        last = run.last_progress_event
        boundary = stage_progress in (None, 0, 100)
        if last is not None and not boundary and last[0] == phase and now - last[2] < PROGRESS_EVENT_MIN_INTERVAL_S and abs((stage_progress or 0) - last[1]) < 1:
            self.db.execute(*state_update)
            return
        run.last_progress_event = (phase, stage_progress or 0, now)
        run.last_event = now
        self.events.append(job_id, "progress", {"progress": percent, "stage_progress": stage_progress, "elapsed_ms": run.elapsed_ms(), "job_started_at": run.started_at, "stage_timings": run.timings()}, phase=phase, message=message,
            before_write=lambda cur: cur.execute(*state_update))

    async def _watchdog(self, run: _JobRun) -> None:
        """每 5 秒看一眼：15 秒没有事件就写心跳；超过停滞阈值没有真实活动就告警一次（每阶段）。"""
        while True:
            await asyncio.sleep(WATCHDOG_TICK_S)
            try:
                (await self._storage(self._watch_once, run))
            except Exception:  # noqa: BLE001 —— 观测不能拖垮任务
                log.exception("job=%s watchdog 异常", run.job_id)

    def _watch_once(self, run: _JobRun) -> None:
        with run.storage_lock:
            if not run.finished:
                return self._watch_once_saved(run)

    def _watch_once_saved(self, run: _JobRun) -> None:
        now = time.monotonic()
        snap = run.tracker.snapshot()
        # 活动登记（SQL 钩子等）没有落事件，但也是真实活动
        if snap.changed_at is not None:
            since_change = time.time() - snap.changed_at
            run.last_real = max(run.last_real, now - since_change)
        label = PHASE_LABELS.get(run.phase, run.phase)
        if now - run.last_event >= HEARTBEAT_AFTER_S:
            activity = snap.text or label
            message = heartbeat_message(run.phase, label, snap, run.phase_offset_ms / 1000 + now - run.phase_started)
            # 活动登记（如 SQL 钩子）没有落事件，但它的变化时间就是最后活动时间；随心跳一起告诉订阅者
            last_activity = datetime.fromtimestamp(snap.changed_at, UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z") if snap.changed_at else None
            payload = {"activity": snap.text, "activity_ms": int(snap.seconds * 1000), "stage_elapsed_ms": run.phase_offset_ms + int((now - run.phase_started) * 1000), "statements": snap.statements, "statement_detail": snap.statement_detail, "last_activity_at": last_activity}
            if last_activity and last_activity > (self.db.one("SELECT last_activity_at FROM jobs WHERE id = ?", (run.job_id,)) or {"last_activity_at": ""})["last_activity_at"] or "":
                state_update = ("UPDATE jobs SET activity=?, last_activity_at=? WHERE id=?", (activity, last_activity, run.job_id))
            else:
                state_update = ("UPDATE jobs SET activity=? WHERE id=?", (activity, run.job_id))
            self._event(run, "heartbeat", run.phase, message, payload, before_write=lambda cur: cur.execute(*state_update))
        if snap.known_wait:
            # A source-load gate is an intentional wait, including the full
            # critical hibernation. Heartbeats still show its measured reason.
            run.stalled_phase = None
            self.db.execute("UPDATE jobs SET stalled=0, hint=NULL WHERE id=?", (run.job_id,))
            return
        idle = now - run.last_real
        if idle < self.settings.build_stall_warn_s and run.stalled_phase is not None:
            # 活动登记（SQL 钩子）恢复了变化：停滞解除，不等下一条进度事件
            run.stalled_phase = None
            self._event(run, "info", run.phase, f"恢复进展：{snap.text or label}", {"code": "stall_recovered", "statement_detail": snap.statement_detail},
                before_write=lambda cur: cur.execute("UPDATE jobs SET stalled=0 WHERE id=?", (run.job_id,)))
        if idle >= self.settings.build_stall_warn_s and run.stalled_phase != run.phase:
            run.stalled_phase = run.phase
            hint = STALL_HINTS.get(run.phase, "确认无进展可取消后重试。")
            message = f"已 {format_duration(idle)} 没有新进展，仍在{label}" + (f"：{snap.text}" if snap.text else "")
            self.events.append(run.job_id, "warn", {"code": "stall", "hint": hint, "idle_ms": int(idle * 1000), "activity": snap.text, "statement_detail": snap.statement_detail, "elapsed_ms": run.elapsed_ms()}, phase=run.phase, message=message,
                before_write=lambda cur: cur.execute("UPDATE jobs SET stalled=1, hint=? WHERE id=?", (hint, run.job_id)))
            run.last_event = now
            log.warning("job=%s source=%s phase=%s 停滞 %s：%s", run.job_id, run.target_id, run.phase, format_duration(idle), snap.text)

    def _finish(self, job_id: str, status: str, *, error: str | None = None, failure: Failure | None = None, warnings: list[str] | None = None) -> None:
        run = self._runs.get(job_id)
        if run is None:
            return self._finish_saved(job_id, status, error=error, failure=failure, warnings=warnings)
        with run.storage_lock:
            result = self._finish_saved(job_id, status, error=error, failure=failure, warnings=warnings)
            run.finished = True
            return result

    def _finish_saved(self, job_id: str, status: str, *, error: str | None = None, failure: Failure | None = None, warnings: list[str] | None = None) -> None:
        row = self.db.one("SELECT * FROM jobs WHERE id = ?", (job_id,))
        progress = 100 if status == "done" else (row["progress"] if row else 0)
        phase = {"done": "completed", "failed": "failed", "cancelled": "cancelled"}[status]
        if status == "failed" and failure is None:
            code = "restart" if error == RESTART_MESSAGE else "internal"
            failure = Failure(code=code, category=code, message=_MESSAGES[code], hint=_HINTS[code], exception=error)
        if status == "cancelled" and failure is None:
            failure = Failure(code="cancelled", category="cancelled", message="已取消", hint=None)
        error = failure.message if failure else None
        retain = bool(status == "failed" and failure and recoverable(failure) and row
                      and row["kind"] in ("source_build", "embedding_rebuild") and self._has_checkpoint(job_id))
        if retain:
            if row["kind"] == "source_build":
                self._clear_retained_for_source(row["target_id"], "已保留同一数据源较新的失败任务", except_job=job_id)
            for source in self.db.query("SELECT scope FROM job_checkpoints WHERE job_id=? AND key='version'", (job_id,)):
                if row["kind"] != "source_build":
                    self._clear_retained_for_source(source["scope"], "已保留同一数据源较新的失败任务", except_job=job_id)
        retained_until = (self._clock() + timedelta(days=7)).isoformat(timespec="milliseconds").replace("+00:00", "Z") if retain else None
        retained_bytes = self._retained_size(job_id) if retain else 0
        resume_phase = row["phase"] if retain else None
        message = {"done": "初始化完成", "failed": error or "失败", "cancelled": "已取消"}[status]
        if status == "done" and row["kind"] == "embedding_rebuild":
            message = "检索模型切换完成"
        if status == "done" and warnings:
            if row["kind"] == "embedding_rebuild":
                message += "\n" + "\n".join(warnings)
            else:
                from ..knowledge.build_notes import completion_summary
                message = completion_summary(warnings)
        if status == "done":
            summaries = self.db.query("SELECT value FROM job_checkpoints WHERE job_id=? AND key='reading_summary' ORDER BY scope", (job_id,))
            notes = list(dict.fromkeys(json.loads(row["value"]) for row in summaries if json.loads(row["value"])))
            if notes:
                message += "\n" + "\n".join(notes)
        run = self._runs.get(job_id)
        payload: dict[str, Any] = {}
        if failure is not None:
            payload = {"error": failure.message, **failure.as_dict()}
        if run is not None:
            payload["elapsed_ms"] = run.elapsed_ms()
            payload["stage_timings"] = run.timings(finished=True)
            payload["job_started_at"] = run.started_at
        payload["job_finished_at"] = now_iso()
        payload.update(resumable=retain, retained_until=retained_until, retained_bytes=retained_bytes,
                       resume_reason=failure.message if retain else None)
        event_message = message
        if failure is not None and failure.exception and failure.exception != message:
            event_message += f"（{failure.exception}）"
        self.events.append(job_id, "error" if status == "failed" else "info", payload, phase=phase, message=event_message, before_write=lambda cur: cur.execute(
            "UPDATE jobs SET status=?, phase=?, progress=?, message=?, error=?, error_code=?, hint=?, finished_at=?, last_activity_at=?, activity=NULL, stalled=0, retained_until=?, retained_bytes=?, resume_reason=?, resume_phase=? WHERE id=?",
            (status, phase, progress, message, error, failure.code if failure else None, failure.hint if failure else None, now_iso(), now_iso(), retained_until, retained_bytes, failure.message if retain else None, resume_phase, job_id)))
        if status != "done" and not retain:
            self._cleanup_candidates(job_id, error or message)
        if status == "done":
            if row["kind"] == "source_build":
                self._clear_retained_for_source(row["target_id"], "该数据源后续构建已成功", except_job=job_id)
            for source in self.db.query("SELECT scope FROM job_checkpoints WHERE job_id=? AND key='version'", (job_id,)):
                if row["kind"] != "source_build":
                    self._clear_retained_for_source(source["scope"], "该数据源后续构建已成功", except_job=job_id)
        if not retain:
            self.db.execute("DELETE FROM job_checkpoints WHERE job_id=?", (job_id,))

    def _retained_size(self, job_id: str) -> int:
        """File lengths plus serialized SQLite data, an estimate rather than allocated pages."""
        size = self.db.one("SELECT COALESCE(SUM(length(CAST(value AS BLOB))),0) AS size FROM job_checkpoints WHERE job_id=?", (job_id,))["size"]
        for row in self.db.query("SELECT scope,value FROM job_checkpoints WHERE job_id=? AND key='version'", (job_id,)):
            version = json.loads(row["value"])
            root = version_dir(self.settings.knowledge_dir, row["scope"], version)
            if root.exists():
                size += sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
            with TableReadings(self.settings.knowledge_dir / row["scope"]) as readings:
                size += readings.candidate_bytes(version)
        return size

    def _discard_retained(self, job_id: str, reason: str) -> None:
        self._cleanup_candidates(job_id, reason)
        self.db.execute("DELETE FROM job_checkpoints WHERE job_id=?", (job_id,))
        self.db.execute("UPDATE jobs SET retained_until=NULL, retained_bytes=0, resume_reason=NULL, resume_phase=NULL WHERE id=?", (job_id,))

    def _clear_retained_for_source(self, source_id: str, reason: str, *, except_job: str = "") -> None:
        for row in self.db.query("SELECT DISTINCT j.id FROM jobs j LEFT JOIN job_checkpoints c ON c.job_id=j.id AND c.key='version' "
                                 "WHERE j.status='failed' AND j.retained_until IS NOT NULL AND (c.scope=? OR (j.kind='source_build' AND j.target_id=?)) AND j.id<>?", (source_id, source_id, except_job)):
            self._discard_retained(row["id"], reason)

    def cleanup_retained(self, now: datetime | None = None) -> int:
        with self._admission:
            return self._cleanup_retained(now)

    def _cleanup_retained(self, now: datetime | None = None) -> int:
        now = now or self._clock()
        expired = [row["id"] for row in self.db.query("SELECT id,retained_until FROM jobs WHERE status='failed' AND retained_until IS NOT NULL")
                   if datetime.fromisoformat(row["retained_until"].replace("Z", "+00:00")) <= now]
        for job_id in expired:
            self._discard_retained(job_id, "失败构建保留的进度已满7天")
        return len(expired)

    def _cleanup_candidates(self, job_id: str, message: str) -> None:
        """Cancel/failure also handles candidates preserved by a prior pause."""
        for row in self.db.query("SELECT scope, value FROM job_checkpoints WHERE job_id=? AND key='version'", (job_id,)):
            version = json.loads(row["value"])
            candidate = self.db.one("SELECT state FROM knowledge_versions WHERE source_id=? AND version=?", (row["scope"], version))
            if candidate is None or candidate["state"] == "ready":
                continue
            self.workspaces.drop(row["scope"], version)
            shutil.rmtree(version_dir(self.settings.knowledge_dir, row["scope"], version), ignore_errors=True)
            with TableReadings(self.settings.knowledge_dir / row["scope"]) as readings:
                readings.discard_candidate(version)
            self.catalog.record_version(row["scope"], version, "failed", error=message[:500])

    def cleanup(self, now: datetime | None = None) -> int:
        """已结束且超过保留期的任务连同事件一起删除（外键级联）。启动后每小时由 main 的维护协程调用。"""
        now = now or self._clock()
        self.cleanup_retained(now)
        cutoff = (now - timedelta(days=self.settings.job_retention_days)).isoformat()
        with self.db.tx() as cur:
            old = [r[0] for r in cur.execute("SELECT id FROM jobs WHERE status IN ('done','failed','cancelled') AND retained_until IS NULL AND created_at < ?", (cutoff,)).fetchall()]
            for job_id in old:
                cur.execute("DELETE FROM job_events WHERE job_id = ?", (job_id,))
                cur.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
        return len(old)

    def _settle_source(self, source_id: str) -> None:
        """接入未成功：有活动版本就回到 ready（旧库仍可查），否则 failed。"""
        row = self.db.one("SELECT active_version FROM sources WHERE id = ?", (source_id,))
        if row is not None:
            self.catalog.set_source_status(source_id, "ready" if row["active_version"] else "failed")

    def _build_input(self, source_id: str, version: int, *, embedding_id: str | None = None, profile: bool = True, options: dict | None = None) -> BuildInput:
        src = self.catalog.get_source(source_id)
        # Checkpoints may contain an old snapshot.  Credentials and model
        # bindings are always taken from the live source row after restart.
        live_options = src["options"]
        options = {**(options or {}), **live_options}
        active = self.models.get_embedding(embedding_id) if embedding_id else self.models.active_embedding()
        if active is None:
            raise Unprocessable("尚未配置检索模型", code="embedding_missing")
        embed_client = self.models.embedding_client(active.id, isolated=True)
        if embed_client.batch_limit is not None:
            # 选中的调用格式一次只能发一条：从一开始就按单条发，不靠整批被拒后逐步减半
            options = {**options, "embedding_batch_size": embed_client.batch_limit}
        profile_client = None
        model_id = live_options.get("chat_model_id")
        try:
            default = self.models.get_chat(model_id) if model_id else (None if self.settings.strict_source_chat_model else self.models.default_chat())
        except Exception:
            default = None
        chat_client = self.models.chat_client(default.id) if default is not None else None
        if profile and options.get("profile_columns", False):
            if default is None:
                raise Unprocessable("已启用描述整理，请配置默认对话模型，或关闭描述整理后初始化", code="chat_model_missing")
            profile_client = chat_client
        previous_rules: list[dict[str, Any]] = []
        embedding_snapshot = None
        if src["active_version"]:
            with self.user_rules.lock(source_id):
                previous = _open_previous_knowledge(self.workspaces, source_id, src["active_version"], lease=True)
                if previous is not None:
                    try:
                        if embedding_id is not None and previous[1] is not None:
                            embedding_snapshot = lambda: self._embedding_snapshot(source_id, src["active_version"])
                        else:
                            ws, _ = previous
                            previous_rules = ws.rows(ws.entities.Rule, {"db_id": {"$eq": source_id}}, select=["title", "desc", "tags", "triggers", "scope", "example"])
                    finally:
                        self.workspaces.release(source_id, src["active_version"])
        spec = self.catalog.source_spec(source_id)
        return BuildInput(
            source_id=source_id, kind=src["kind"], spec=spec, options=options, identity_options=src["options"], knowledge_root=self.settings.knowledge_dir, version=version,
            embedding_model_id=active.id, embedding_model_name=active.model, dimension=active.dimension, embed=embed_client.embed, embed_many=embed_client.embed_batch,
            profile_client=profile_client, profile_timeout_s=float(options.get("profile_timeout_s", 300)), sql_timeout_s=self.settings.sql_timeout_s,
            descriptions_dir=self.catalog.uploads.path(options.get("descriptions_upload_id"), "descriptions"),
            rules_path=self.catalog.uploads.path(options.get("rules_upload_id"), "rules"),
            previous_rules=previous_rules, generate_descriptions=profile, chat_client=chat_client,
            link=self.catalog.link_observer(source_id, "build"),
            metadata=options.get("metadata"),
            metadata_path=self.catalog.uploads.path(options.get("metadata_upload_id"), "metadata") or (Path(options["metadata_path"]).expanduser() if options.get("metadata_path") else None),
            previous_version=src["active_version"], readings_max_age_days=self.settings.table_readings_max_age_days,
            embedding_snapshot=embedding_snapshot, embed_snapshot=embed_client.embed_many if embedding_snapshot else None,
            reading_context=fingerprint([source_id, source_configuration(spec, {})]),
            public_descriptions=self.public_knowledge.entries(source_id) if self.public_knowledge.revision(source_id) else None,
            public_revision=self.public_knowledge.revision(source_id),
            public_signatures=self.public_knowledge.signatures(source_id),
            public_rules=self.public_knowledge.rule_entries(source_id),
            diagnosis_config={"database_kind": src["kind"], "options": {key: options.get(key) for key in (
                "allowlist", "sample_row_threshold", "sample_size", "sample_values", "profile_columns", "profile_max_concurrency",
                "profile_timeout_s", "embedding_batch_size", "embedding_max_concurrency", "database_max_concurrency",
                "database_adaptive_concurrency", "load_throttle", "query_pacing_ratio", "descriptions_upload_id", "rules_upload_id", "metadata_upload_id")},
                "embedding": {"id": active.id, "model": active.model, "endpoint": endpoint_identity(active.base_url),
                    "dimension": active.dimension, "format": active.wire.label() if active.wire else None, "updated_at": active.updated_at},
                "model": {"id": default.id, "model": default.model, "endpoint": endpoint_identity(default.base_url),
                    "updated_at": default.updated_at} if default else None, "sql_timeout_s": self.settings.sql_timeout_s},
        )

    def _activate_version(self, source_id: str, version: int, previous: int | None, meta: Any) -> None:
        """新版本就绪：记 ready、切指针、淘汰缓存、只保留新版本与上一活动版本两个目录。

        切指针前把旧版本里用户规则的最新状态同步到新版本（构建期间新存、改、删的规则），同步与切指针都在
        这个数据源的规则锁里：期间保存规则的请求等切完再写，写进新版本。
        """
        with self.user_rules.lock(source_id):
            self._prepare_version(source_id, version, previous, meta)
            self.catalog.set_source_status(source_id, "ready", active_version=version, table_count=len(meta.tables))
        self._after_activate_version(source_id, version, previous)

    @contextmanager
    def _embedding_snapshot(self, source_id, version):
        ws, meta = self.workspaces.open(source_id, version, expected_dimension=None, lease=True)
        try:
            yield ws, meta, self.user_rules.lock(source_id)
        finally:
            self.workspaces.release(source_id, version)

    def _prepare_version(self, source_id: str, version: int, previous: int | None, meta: Any) -> None:
        """发布前准备候选；调用方持有规则锁，尚不改变活动指针。"""
        old = _open_previous_knowledge(self.workspaces, source_id, previous, lease=True) if previous else None
        if old:
            with ExitStack() as leases:
                old_ws, old_meta = old
                leases.callback(self.workspaces.release, source_id, previous)
                new_ws, new_meta = self.workspaces.open(source_id, version, expected_dimension=None, lease=True)
                leases.callback(self.workspaces.release, source_id, version)
                same_model = old_meta.embedding_model_id == new_meta.embedding_model_id
                target = {} if same_model else {"target_embedding_id": new_meta.embedding_model_id}
                synced = self.user_rules.carry(source_id, old_ws, new_ws, same_model=same_model, **target)
                if synced:
                    log.info("数据源 %s 发布 v%s 前同步了 %d 条用户规则的变化", source_id, version, synced)
        self.catalog.record_version(source_id, version, "ready", built_at=meta.built_at, embedding_model_id=meta.embedding_model_id, dimension=meta.dimension, table_count=len(meta.tables))

    def _after_activate_version(self, source_id: str, version: int, previous: int | None) -> None:
        """活动指针已经提交；缓存与旧目录维护不参与整体重建的发布事务。"""
        # _prepare_version 已按查询路径打开新版本；保留它，只退役该源旧版本。
        self.workspaces.drop(source_id, except_version=version)
        keep = {version} | ({previous} if previous else set()) | self.workspaces.in_use_versions(source_id)
        cleanup_versions(self.settings.knowledge_dir, source_id, keep)
        for row in self.catalog.versions(source_id):
            if row["version"] not in keep and row["state"] != "retired":
                self.catalog.record_version(source_id, row["version"], "retired")
        # 新版本已打开时只预热列索引；首次构建则在此打开一次。
        self.workspaces.warm([(source_id, version)], reason="发布新版本")

    async def _convert_uploads(self, job_id: str, run: _JobRun, options: dict[str, Any]) -> tuple[bool, list[str]]:
        """构建前把还不是标准格式的说明 / 规则上传件交给默认对话模型转换（只搬格式）。

        返回 (是否转换过, 转换提示)。转换成功的上传件就变成普通的标准上传件，重建时不再转。
        """
        uploads = self.catalog.uploads
        conversion = BuildCheckpoint(self.db, job_id, run.target_id).child("conversion")
        warnings = [note for kind in ("descriptions", "rules") for note in (await self._storage(conversion.get, "warnings:" + kind, []))]
        pending = [(kind, options.get(key), marker) for kind, key in (("descriptions", "descriptions_upload_id"), ("rules", "rules_upload_id"))
                   if (marker := (await self._storage(uploads.pending_conversion, options.get(key)))) is not None]
        if not pending:
            return False, warnings
        live_options = (await self._storage(self.catalog.get_source, run.target_id))["options"]
        options = {**options, **live_options}
        model_id = live_options.get("chat_model_id")
        try:
            default = (await self._storage(self.models.get_chat, model_id)) if model_id else (None if self.settings.strict_source_chat_model else (await self._storage(self.models.default_chat)))
        except Exception:
            default = None
        if default is None:
            raise Unprocessable("上传的资料不是标准格式，需要默认对话模型转换；请先在模型页配置默认对话模型，或整理成标准格式后重新上传", code="chat_model_missing")
        client = (await self._storage(self.models.chat_client, default.id))
        phases = ["convert", *[p for p in PHASES if p != "convert"]]
        for index, (kind, upload_id, marker) in enumerate(pending):
            label = "说明" if kind == "descriptions" else "规则"
            sources = (await self._storage(uploads.conversion_sources, upload_id))
            names = "、".join(name for name, _ in sources[:3]) + ("…" if len(sources) > 3 else "")
            progress = ConvertProgress()

            def report(fraction: float, message: str, *, _index: int = index) -> None:
                overall = (_index + max(0.0, min(1.0, fraction))) / len(pending)
                self._progress(job_id, "convert", phase_percent(phases, "convert", overall), message, stage_progress=int(100 * overall))

            (await self._storage(report, 0, f"正在把{label}文件 {names} 转换成标准格式（不是标准格式：{marker.get('reason', '')[:120]}）"))
            run.tracker.enter(f"模型正在转换{label}文件 {names}")
            checkpoint = BuildCheckpoint(self.db, job_id, run.target_id).child(f"convert/{kind}")
            task = asyncio.create_task(convert_upload(kind, sources, client, progress, checkpoint=checkpoint, pause=await self._storage(self._pause_control, job_id)))
            last: tuple[int, int] | None = None
            try:
                while not task.done():
                    await asyncio.wait({task}, timeout=1.0)
                    if job_id in self._cancel:
                        raise BuildCancelled()
                    snap = progress.snapshot()
                    # 每秒看一眼，但只有进度真的变了才写事件：模型思考的几十秒里不往日志刷同一句话
                    if snap["total"] and (snap["done"], snap["percent"]) != last:
                        last = (snap["done"], snap["percent"])
                        (await self._storage(report, snap["percent"] / 100, f"正在转换{label}文件 {names}：第 {min(snap['done'] + 1, snap['total'])}/{snap['total']} 段，{snap['percent']}%"))
            except BaseException:
                task.cancel()
                with suppress(BaseException):
                    await task
                raise
            try:
                converted = task.result()
            except (BuildInterrupted, ConversionDeferred, EngineError):
                raise
            except Exception as exc:
                raise Unprocessable(f"调用模型转换{label}文件失败：{failure_reason(exc)}") from exc
            written = (await self._storage(uploads.complete_conversion, upload_id, converted.files, cacheable=not converted.warnings))
            notes = [f"{label}转换：{note}" for note in converted.warnings]
            (await self._storage(conversion.set, "warnings:" + kind, notes))
            warnings.extend(notes)
            (await self._storage(self._event, run, "info", "convert", f"{label}文件已转换成标准格式：{'、'.join(item['name'] for item in written)}" + (f"；{len(converted.warnings)} 条提示" if converted.warnings else ""),
                        {"upload_id": upload_id, "files": written, "warnings": converted.warnings}))
            (await self._storage(report, 1, f"{label}文件已转换成标准格式"))
        (await self._storage(self._progress, job_id, "convert", phase_percent(phases, "convert", 1), "资料已全部转换成标准格式，开始构建知识库", stage_progress=100))
        return True, warnings

    async def _build_source(self, job_id: str, run: _JobRun) -> None:
        source_id = run.target_id
        checkpoint = BuildCheckpoint(self.db, job_id, source_id)
        options = (await self._storage(checkpoint.compute, "options", lambda: self.catalog.get_source(source_id)["options"]))
        was_converted = (await self._storage(checkpoint.compute, "converted", lambda: any(self.catalog.uploads.pending_conversion(options.get(key))
            for key in ("descriptions_upload_id", "rules_upload_id"))))
        _, convert_warnings = await self._convert_uploads(job_id, run, options)
        run.tracker.enter("正在读取上一版本的规则与说明")
        version = (await self._storage(checkpoint.compute, "version", lambda: self.catalog.next_version(source_id)))
        preparing = submit_in_pool("builds", self._build_input, source_id, version, options=options)
        try:
            inp = await asyncio.shield(preparing)
        except asyncio.CancelledError:
            # 等旧知识库读取结束，关停流程才能释放它使用的工作区和数据库。
            with suppress(Exception):
                await finish_pool_task(preparing)
            raise
        inp.checkpoint = checkpoint
        inp.recheck_structure = await self._storage(checkpoint.child("control").get, "recheck_structure", False)
        inp.defer_transient_profile = run.retry_profile
        inp.converted = was_converted
        job = (await self._storage(self.db.one, "SELECT triggered_by FROM jobs WHERE id = ?", (job_id,)))
        automatic = bool(job and job["triggered_by"] != "manual")
        def reading_intent():
            with TableReadings(self.settings.knowledge_dir / source_id) as readings:
                return readings.job_intent(job_id)
        intent = await self._storage(reading_intent)
        frozen = (await self._storage(checkpoint.compute, "reading_intent", lambda: intent or {"reuse": not automatic, "reason": "manual"}))
        inp.reuse_database_readings = bool(frozen["reuse"]) and not automatic
        inp.automatic_rebuild = automatic
        (await self._storage(self._fact, run, "queued", "fact.build_config", {"config": inp.diagnosis_config,
            "mode": "automatic" if automatic else "manual", "source_id": source_id,
            "reuse_database_readings": inp.reuse_database_readings}))
        (await self._storage(self.catalog.record_version, source_id, version, "building", embedding_model_id=inp.embedding_model_id, dimension=inp.dimension, triggered_by=job["triggered_by"] if job else "manual"))
        builder = await self._storage(Builder, inp, lambda ph, pct, msg: self._progress(job_id, ph, pct, msg, stage_progress=builder.stage_progress), lambda: job_id in self._cancel, observer=_Observer(self, run), pause=await self._storage(self._pause_control, job_id), retain_workspace=True, retain_source_connection=True)
        # Announce the whole plan up front so the page lists every step before it starts.
        (await self._storage(self._event, run, "info", "queued", f"本次接入共 {len(builder.phases)} 个步骤，完成后生成第 {version} 版知识库", {"planned": builder.phases, "version": version}))
        try:
            try:
                meta = await builder.run()
            except (asyncio.CancelledError, BuildInterrupted):
                raise
            except BaseException as exc:
                (await self._storage(self.catalog.record_version, source_id, version, "failed", error=str(exc)[:500]))
                raise
            # 构建期判出的引擎管理键（ES 的风味、版本）写回连接，问答期据此选方言
            updates = getattr(builder, "connection_updates", None) or {}
            if updates:
                await self._storage(self.catalog.write_managed, source_id, updates)
            def publish():
                retained = builder.take_workspace()
                if retained is not None:
                    self.workspaces.adopt(source_id, version, retained, meta)
                previous = self.catalog.get_source(source_id)["active_version"]
                with fact_span(_Observer(self, run), "publish", "source_publish", "other", source_id=source_id):
                    self._activate_version(source_id, version, previous, meta)
                self._promote_readings(source_id, version)

            await self._publication_worker(publish)
            # Local-only builds deliberately do not initialize AssistService.
            # This keeps a missing transient chat credential from turning a
            # successful SQLite/embedding build into ``chat_model_missing``.
            if builder.inp.chat_client is not None and not (
                self.settings.strict_source_chat_model and not builder.inp.options.get("chat_model_id")
            ):
                await self._generate_starters(run, builder)
            await self._storage(self._progress, job_id, "publish", 100, "新版本知识库已启用，接入完成", stage_progress=100)
            await self._publication_worker(lambda: self._finish(job_id, "done", warnings=convert_warnings + builder.warnings))
        finally:
            await self._publication_worker(builder.close_source)

    async def _publication_worker(self, function, *args):
        """Drain synchronous publication/cleanup before shared resources close."""
        publishing = submit_in_pool("builds", function, *args)
        try:
            return await asyncio.shield(publishing)
        except asyncio.CancelledError:
            # A cancelled await must not leave a publishing thread using the
            # workspace or database after the enclosing job starts cleanup.
            with suppress(Exception):
                await finish_pool_task(publishing)
            raise

    async def _generate_starters(self, run: _JobRun, builder: Builder) -> None:
        """Queue optional questions after publication; a ready build never awaits them."""
        source_id = builder.inp.source_id
        observer = _Observer(self, run, source_id=source_id)
        try:
            if self.assist is None:
                from ..assist import AssistService
                self.assist = AssistService(self.db, self.models, self.workspaces, self.catalog)
                self.assist.start(backfill=False)
            @contextmanager
            def observation():
                # Keep the original build's diagnostic history, while background
                # work no longer changes its activity, duration or terminal state.
                with request_fact_scope(self._fact_callback(run, "post_publish", source_id=source_id)):
                    with fact_span(observer, "post_publish", "post_publish_generation", "model", source_id=source_id, published=True, background=True):
                        yield

            def record_completed():
                current = self.assist.source_assist(source_id)
                generation = current.get("generation") or {}
                error = current.get("starter", {}).get("error")
                self._fact(run, "post_publish", "fact.post_publish_status", {
                    "source_id": source_id, "published": True, **generation, "error": error})
                if error:
                    self._fact(run, "post_publish", "fact.post_publish_error", {
                        "source_id": source_id, "error": error, "published": True})

            async def completed():
                # Assist calls this only after observation exits, including its
                # final span/physical request facts. The job may already be gone.
                # Drain these before writing the terminal fact in the save pool;
                # that synchronous write cannot recreate a loop serializer.
                await self._drain_fact_delivery(run.job_id)
                await save_in_pool(record_completed)

            refresh = getattr(self.assist, "request_refresh_async", None)
            if refresh is not None:
                await refresh(source_id, changed_tables=builder.starter_changed_tables, observation=observation, completed=completed)
            else:
                await save_in_pool(self.assist.request_refresh, source_id, changed_tables=builder.starter_changed_tables,
                                    observation=observation, completed=completed)
            (await save_in_pool(self._event, run, "info", "publish", "知识库已启用，推荐问题将在后台生成", {"source_id": source_id, "background": True}))
        except Exception as exc:
            # Even a storage/model integration failure must not reverse publication.
            log.warning("数据源 %s 推荐问题未生成（%s）", source_id, type(exc).__name__)
            (await save_in_pool(self._fact, run, "post_publish", "fact.post_publish_error", {"source_id": source_id, "error": type(exc).__name__, "published": True}))
            with suppress(Exception):
                from ..assist.config import load_assist
                from ..storage.db import dumps
                row = (await save_in_pool(self.db.one, "SELECT assist_json FROM sources WHERE id = ?", (source_id,)))
                value = load_assist(row["assist_json"], level="source")
                value["starter"]["error"] = {"message": "推荐问题暂未生成，知识库仍可正常使用。", "detail": failure_reason(exc)}
                value["generation"] = {"status": "failed", "version": builder.inp.version, "finished_at": now_iso()}
                (await save_in_pool(self.db.execute, "UPDATE sources SET assist_json = ? WHERE id = ?", (dumps(value), source_id)))

    async def _rebuild_embedding(self, job_id: str, run: _JobRun) -> None:
        """用已发布文本准备候选，集中提交新模型、成功版本和待重建原因。"""
        embedding_id = run.target_id
        target = (await self._storage(self.models.get_embedding, embedding_id))
        root_checkpoint = BuildCheckpoint(self.db, job_id, "rebuild")
        sources = (await self._storage(root_checkpoint.compute, "sources", lambda: [
            {key: source[key] for key in ("id", "name", "active_version")}
            for source in self.catalog.list_sources()]))
        built: list[tuple[str, int, int | None, Any]] = []
        builders: dict[str, Builder] = {}
        reused: set[str] = set()
        skipped: dict[str, str] = {}
        try:
            for index, src in enumerate(sources):
                if src["active_version"] is None:
                    skipped[src["id"]] = "没有已发布的知识可供重新生成向量，请在数据源页重建。"
                    continue
                checkpoint = BuildCheckpoint(self.db, job_id, src["id"])
                version = (await self._storage(checkpoint.compute, "version", lambda: self.catalog.next_version(src["id"])))
                (await self._storage(self._progress, job_id, "rebuild", int(100 * index / max(len(sources), 1)), f"正在重建 {src['name']} 的知识库（{index + 1}/{len(sources)}）"))
                options = (await self._storage(checkpoint.compute, "options", lambda: self.catalog.get_source(src["id"])["options"]))
                preparing = submit_in_pool("builds", self._build_input, src["id"], version,
                                           embedding_id=embedding_id, profile=False, options=options)
                try:
                    inp = await asyncio.shield(preparing)
                except asyncio.CancelledError:
                    # 整体重建关停同样要等旧库读取结束，再关闭构建器与共享资源。
                    with suppress(Exception):
                        await finish_pool_task(preparing)
                    raise
                offline = getattr(inp, "embedding_snapshot", None) is not None
                inp.reuse_database_readings = False
                inp.automatic_rebuild = True
                inp.checkpoint = checkpoint
                inp.recheck_structure = await self._storage(checkpoint.child("control").get, "recheck_structure", False)
                (await self._storage(self._fact, run, "rebuild", "fact.build_config", {"config": inp.diagnosis_config,
                    "mode": "embedding_rebuild", "source_id": src["id"], "reuse_database_readings": False,
                    "reuse_published_knowledge": offline}))
                (await self._storage(self.catalog.record_version, src["id"], version, "building", embedding_model_id=embedding_id, dimension=target.dimension, triggered_by="embedding"))

                def progress(ph: str, pct: int, msg: str, _i: int = index, _name: str = src["name"]) -> None:
                    self._progress(job_id, "rebuild", int(100 * (_i + pct / 100) / max(len(sources), 1)), f"{_name}：{msg}", stage_progress=pct)

                builder = await self._storage(Builder, inp, progress, lambda: job_id in self._cancel, observer=_Observer(self, run, phase_prefix="rebuild", source_id=src["id"]), pause=await self._storage(self._pause_control, job_id), retain_workspace=True, retain_source_connection=True)
                builders[src["id"]] = builder
                try:
                    meta = await builder.run()
                except Exception as exc:
                    failure = classify(exc, phase="connect") if not offline else None
                    if failure is None or failure.category not in {"source_connect", "source_query"}:
                        raise
                    reason = f"没有可离线使用的知识，无法从数据库重建。{failure.message}"
                    skipped[src["id"]] = reason
                    await self._publication_worker(self._discard_switch_version, src["id"], version, reason)
                    continue
                built.append((src["id"], version, src["active_version"], meta))
                if offline:
                    reused.add(src["id"])
                retained = builder.take_workspace()
                if retained is not None:
                    await self._publication_worker(self.workspaces.adopt, src["id"], version, retained, meta)
            if skipped and not built:
                reasons = "\n".join(f"{src['name']}：{skipped[src['id']]}" for src in sources)
                raise Unprocessable(f"没有数据源能切换检索模型。\n{reasons}")
            # 同一事务提交模型与所有数据源指针。候选准备失败或最后一刻取消时，旧模型和旧知识库都不变。
            def publish_all():
                with ExitStack() as locks:
                    for sid, _version, _previous, _meta in built:
                        locks.enter_context(fact_span(_Observer(self, run, source_id=sid), "publish", "source_publish", "other",
                                                      source_id=sid, shared_publication=True))
                        locks.enter_context(self.user_rules.lock(sid))
                    for sid, version, previous, meta in built:
                        self._prepare_version(sid, version, previous, meta)
                    with self._lock:
                        if job_id in self._cancel:
                            raise BuildCancelled()
                        with self.db.tx() as cur:
                            cur.execute("UPDATE embedding_models SET is_active = 0")
                            cur.execute("UPDATE embedding_models SET is_active = 1, updated_at = ? WHERE id = ?", (now_iso(), embedding_id))
                            if cur.rowcount != 1:
                                raise NotFound("检索模型不存在")
                            for sid, version, _previous, meta in built:
                                cur.execute("UPDATE sources SET status='ready', active_version=?, table_count=?, updated_at=?, embedding_rebuild_reason=NULL WHERE id=?",
                                            (version, len(meta.tables), now_iso(), sid))
                                if cur.rowcount != 1:
                                    raise NotFound("数据源不存在")
                            for sid, reason in skipped.items():
                                cur.execute("UPDATE sources SET embedding_rebuild_reason=? WHERE id=?", (reason, sid))

            await self._publication_worker(publish_all)
            for sid, version, previous, _meta in built:
                def maintain():
                    if sid in reused:
                        self._carry_readings(sid, previous, version)
                    else:
                        self._promote_readings(sid, version)
                    try:
                        self._after_activate_version(sid, version, previous)
                    except Exception:  # noqa: BLE001 —— 指针已经整体提交，维护失败不能把成功发布报告成失败
                        log.exception("数据源 %s 发布 v%s 后维护缓存或旧版本失败", sid, version)

                await self._publication_worker(maintain)
                if sid not in reused:
                    await self._generate_starters(run, builders[sid])
            notes = [f"{src['name']}：需要重建。{skipped[src['id']]}" if src['id'] in skipped else
                     f"{src['name']}：使用已保存的知识重算向量，未连接数据库。"
                     for src in sources if src['id'] in skipped or src['id'] in reused]
            await self._publication_worker(lambda: self._finish(job_id, "done", warnings=notes))
        except (asyncio.CancelledError, BuildInterrupted):
            raise
        except BaseException as exc:
            if recoverable(classify(exc, phase=run.phase)):
                raise
            def rollback():
                for sid, version, _prev, _ in built:
                    self.workspaces.drop(sid, version)
                    shutil.rmtree(version_dir(self.settings.knowledge_dir, sid, version), ignore_errors=True)
                    self.catalog.record_version(sid, version, "failed", error="整体重建未完成，已回滚")

            await self._publication_worker(rollback)
            raise
        finally:
            def close_sources():
                for builder in builders.values():
                    builder.close_source()

            await self._publication_worker(close_sources)

    def _promote_readings(self, source_id: str, version: int) -> None:
        # The catalog already points at this version; cache maintenance cannot undo activation.
        try:
            with TableReadings(self.settings.knowledge_dir / source_id) as readings:
                readings.promote(version)
        except Exception:
            log.warning("数据源 %s 的统计复用记录未保存，下次将重新读取", source_id)

    def _discard_switch_version(self, source_id, version, reason):
        self.workspaces.drop(source_id, version)
        shutil.rmtree(version_dir(self.settings.knowledge_dir, source_id, version), ignore_errors=True)
        with TableReadings(self.settings.knowledge_dir / source_id) as readings:
            readings.discard_candidate(version)
        self.catalog.record_version(source_id, version, "failed", error=reason)

    def _carry_readings(self, source_id, previous, version):
        try:
            with TableReadings(self.settings.knowledge_dir / source_id) as readings:
                readings.carry_forward(previous, version)
        except Exception:
            log.warning("数据源 %s 的统计复用记录未保存，下次将重新读取", source_id)
