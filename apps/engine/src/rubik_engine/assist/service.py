"""问答辅助：新会话推荐问题与回答后追问的存取与模型生成。配置形状、默认值与归一在 `config`。"""

from __future__ import annotations

from ..hb.aux_model_pages import complete_value, retain_inline, stream_with_result_pages

import asyncio
import inspect
import json
import logging
import re
from contextlib import nullcontext, suppress
from copy import deepcopy
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ..catalog import CatalogService
from ..errors import NotFound, Unprocessable
from ..concurrency.pools import finish_pool_task, run_in_pool, save_in_pool, submit_in_pool
from ..knowledge.versions import WorkspaceCache
from ..llm.models import ModelService
from ..llm.adaptive import request_with_timeout
from ..llm.waits import model_stall_s, request_class
from ..llm.fallback import failure_reason
from ..llm.request_facts import request_fact_scope
from ..llm.validation_feedback import format_issues, format_validation_error
from ..sources.redact import public_error, redact
from ..storage import Database
from ..storage.db import dumps, now_iso
from ..utils.jsonish import strip_fence
from ..utils.timing import Stopwatch
from .config import MAX_QUESTION_CHARS, MAX_QUESTIONS, load_assist, normalize_assist
from .starter import AUTO_ERROR, StarterGenerator
from .refresh import RefreshLimiter

_LOG = logging.getLogger(__name__)

GENERATE_COUNT = 8
# Historical argument retained for callers; complete source text now uses shared pages.
SUMMARY_MAX_CHARS = 12000

SYSTEM_PROMPT = (
    "你是 RubikSQL 的数据分析助手。下面是一个业务数据库知识库的摘要：表、字段说明、业务规则与示例问题。"
    "请替业务人员想出他们最可能提出的问题，作为新会话里的推荐问题。"
)

USER_PROMPT = """要求：
1. 给出 {count} 个问题，每个问题都能只用下面列出的表回答；不要提列表里没有的数据。
2. 用业务人员的口吻，不出现 SQL、表名、字段名等技术词；每条不超过 40 字。
3. 覆盖不同角度：趋势变化、排名、占比、对比、异常；不要重复同一类问题。
4. 语言与表和字段说明所用的语言一致。
{cross_note}
只输出一个 JSON 数组，每个元素是一条问题字符串，不要任何其他文字。

{summary}"""


def parse_questions(text: str, *, reasons: list[str] | None = None) -> list[str]:
    """模型输出 → 问题清单：先当 JSON 数组解析，失败再按行切分（去编号与项目符号）。"""
    body = (text or "").strip()
    body = strip_fence(body)
    candidates: list[str] = []
    match = re.search(r"\[[\s\S]*\]", body)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                candidates = [str(x.get("question") if isinstance(x, dict) else x) for x in parsed]
        except json.JSONDecodeError as exc:
            if reasons is not None:
                reasons.append(format_validation_error(exc))
            candidates = []
    if not candidates:
        for line in body.splitlines():
            line = re.sub(r"^\s*(?:[-*•]|\d+[.、)]|\(\d+\))\s*", "", line).strip().strip("\"'，,")
            if line and not line.startswith("[") and not line.startswith("]"):
                candidates.append(line)
    out: list[str] = []
    for q in candidates:
        q = re.sub(r"\s+", " ", q).strip()
        if q and q not in out and len(q) <= MAX_QUESTION_CHARS:
            out.append(q)
    return out[:MAX_QUESTIONS]


class AssistService:
    def __init__(self, db: Database, models: ModelService, workspaces: WorkspaceCache, catalog: CatalogService) -> None:
        self.db = db
        self.models = models
        self.workspaces = workspaces
        self.catalog = catalog
        self._worker = None
        self._queue = asyncio.Queue()
        self._pending = {}
        self._generation_task = None
        self._refreshing = None
        self._cancelled_sources: set[str] = set()
        self._locks = {}
        self._limiter = None
        self._discovery_done = asyncio.Event()

    def start(self, *, backfill=True) -> None:
        """Schedule discovery and one refresh worker; startup never waits for generation."""
        if self._worker is None or self._worker.done():
            self._discovery_done.clear()
            # A worker outlives the build/request that first queued it. Each
            # publication supplies its own observation scope below.
            with request_fact_scope(None):
                self._worker = asyncio.create_task(self._run_refreshes(backfill), name="assist-refresh")

    async def stop(self) -> None:
        worker = self._worker
        if worker is None:
            return
        # Capture ownership before yielding: the worker or another stop can
        # clear these fields while the actual close waits for its save worker.
        closing = asyncio.create_task(self._stop_worker(worker, self._limiter))
        await finish_pool_task(closing)

    async def _stop_worker(self, worker, limiter) -> None:
        try:
            if limiter is not None:
                await save_in_pool(limiter.close)
        finally:
            worker.cancel()
            try:
                await finish_pool_task(worker)
            except asyncio.CancelledError:
                pass
            finally:
                if self._worker is worker:
                    self._worker = None
                    self._pending.clear()
                    while not self._queue.empty():
                        self._queue.get_nowait()
                        self._queue.task_done()

    async def wait_idle(self) -> None:
        await self._discovery_done.wait()
        await self._queue.join()

    def cancel_source(self, source_id: str) -> bool:
        """Cancel queued or active refresh work for one source.

        RefreshLimiter interrupts an in-flight source statement.  The worker
        remains shared with other sessions, so cancellation is represented by
        a source id and observed at each async boundary.
        """
        self._cancelled_sources.add(source_id)
        removed = self._pending.pop(source_id, None) is not None
        if self._refreshing and self._refreshing[0] == source_id:
            # Closing the SQL limiter alone leaves model requests in flight.
            # Cancel only the current generation. The queue worker stays alive.
            if self._limiter is not None:
                self._limiter.stopped.set()
                self._limiter._interrupt()
            if self._generation_task is not None:
                self._generation_task.cancel()
            removed = True
        return removed

    async def wait_source_cancelled(self, source_id: str, timeout: float = 15.0) -> bool:
        """Wait until a source is no longer queued or being refreshed."""
        deadline = asyncio.get_running_loop().time() + max(0.0, timeout)
        while True:
            active = bool(self._refreshing and self._refreshing[0] == source_id)
            if source_id not in self._pending and not active:
                return True
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return False
            await asyncio.sleep(min(.05, remaining))

    def _write_generation(self, source_id, version, status, **fields):
        current = self.source_assist(source_id)
        current["generation"] = {"status": status, "version": version, **fields}
        attempted = current.setdefault("generation_attempted_versions", [])
        if version not in attempted:
            attempted.append(version)
        self.db.execute("UPDATE sources SET assist_json = ? WHERE id = ?", (dumps(current), source_id))
        return current

    def request_refresh(self, source_id: str, *, changed_tables=None, observation=None, completed=None) -> dict[str, Any]:
        source = self.catalog.get_source(source_id)
        if not source.get("queryable") or not source.get("active_version"):
            raise Unprocessable("数据源的知识库尚未就绪，建成后再生成", code="source_not_ready")
        version = source["active_version"]
        if self._pending.get(source_id, {}).get("version") == version or self._refreshing == (source_id, version):
            return self.source_assist(source_id)
        current = self._write_generation(source_id, version, "queued")
        if source_id not in self._pending:
            self._queue.put_nowait(source_id)
        self._pending[source_id] = {"version": version, "queued_at": now_iso(),
                                    "changed_tables": changed_tables, "observation": observation, "completed": completed}
        self.start(backfill=False)
        return current

    async def request_refresh_async(self, source_id: str, *, changed_tables=None, observation=None, completed=None) -> dict[str, Any]:
        source = await save_in_pool(self.catalog.get_source, source_id)
        if not source.get("queryable") or not source.get("active_version"):
            raise Unprocessable("数据源的知识库尚未就绪，建成后再生成", code="source_not_ready")
        version = source["active_version"]
        if self._pending.get(source_id, {}).get("version") == version or self._refreshing == (source_id, version):
            return await save_in_pool(self.source_assist, source_id)
        current = await save_in_pool(self._write_generation, source_id, version, "queued")
        if source_id not in self._pending:
            self._queue.put_nowait(source_id)
        self._pending[source_id] = {"version": version, "queued_at": now_iso(),
                                    "changed_tables": changed_tables, "observation": observation, "completed": completed}
        self.start(backfill=False)
        return current

    async def _discover_backfill(self):
        for source in await finish_pool_task(submit_in_pool("starter", self.catalog.list_sources)):
            version = source.get("active_version")
            if not source.get("queryable") or not version:
                continue
            current = (await save_in_pool(lambda: self.source_assist(source["id"])))
            generation = current.get("generation") or {}
            if generation.get("status") in ("queued", "running") and source["id"] not in self._pending:
                (await save_in_pool(lambda: self._write_generation(source["id"], generation.get("version", version), "failed", finished_at=now_iso())))
            # Any automatic result (including a failure) counts as an attempt.
            cache = current["starter"].get("auto") or {}
            attempted = current.get("generation_attempted_versions", [])
            if (version in attempted or generation.get("version") == version or cache.get("version") == version):
                continue
            await self.request_refresh_async(source["id"])

    async def _run_refreshes(self, backfill):
        try:
            if backfill and not self.catalog.settings.disable_assist_backfill:
                await self._discover_backfill()
        finally:
            self._discovery_done.set()
        while True:
            source_id = await self._queue.get()
            request = self._pending.pop(source_id, None)
            if request is None or source_id in self._cancelled_sources:
                self._cancelled_sources.discard(source_id)
                self._queue.task_done()
                continue
            version = request["version"]
            self._refreshing = (source_id, version)
            limiter = None
            try:
                async with self._locks.setdefault(source_id, asyncio.Lock()):
                    source = (await save_in_pool(lambda: self.catalog.get_source(source_id)))
                    if source.get("active_version") != version:
                        continue
                    current = (await save_in_pool(lambda: self.source_assist(source_id)))
                    cache = current["starter"].get("auto") or {}
                    # A successful build may have generated while this request waited.
                    # A failed cache must never suppress a manual retry, including
                    # when both timestamps fall in the same millisecond.
                    if (not cache.get("error") and cache.get("version") == version
                            and (cache.get("generated_at") or "") >= request["queued_at"]):
                        (await save_in_pool(lambda: self._write_generation(source_id, version, "done", finished_at=now_iso())))
                        continue
                    started = now_iso()
                    (await save_in_pool(lambda: self._write_generation(source_id, version, "running", started_at=started)))
                    creating = submit_in_pool("saves", lambda: RefreshLimiter(source, self.catalog.source_spec(source_id)))
                    try:
                        limiter = self._limiter = await finish_pool_task(creating)
                    except asyncio.CancelledError:
                        # Construction starts a load monitor. Cancellation must
                        # retain its result for the same finally that closes it.
                        limiter = creating.result()
                        raise
                    observation = request.get("observation")
                    with observation() if observation else nullcontext():
                        if source_id in self._cancelled_sources:
                            continue
                        self._generation_task = asyncio.create_task(
                            self._auto_generate(source_id, request.get("changed_tables"), limiter=limiter)
                        )
                        try:
                            await self._generation_task
                        except asyncio.CancelledError:
                            if asyncio.current_task().cancelling() or source_id not in self._cancelled_sources:
                                raise
                            continue
                        finally:
                            self._generation_task = None
                        if (await save_in_pool(lambda: self.catalog.get_source(source_id).get("active_version"))) == version:
                            current = (await save_in_pool(lambda: self.source_assist(source_id)))
                            failed = bool((current["starter"].get("auto") or {}).get("error"))
                            (await save_in_pool(lambda: self._write_generation(source_id, version, "failed" if failed else "done", started_at=started, finished_at=now_iso())))
            except asyncio.CancelledError:
                with suppress(NotFound):
                    if (await save_in_pool(lambda: self.catalog.get_source(source_id).get("active_version"))) == version:
                        (await save_in_pool(lambda: self._write_generation(source_id, version, "failed", finished_at=now_iso())))
                raise
            except Exception as exc:
                try:
                    current_source = (await save_in_pool(lambda: self.catalog.get_source(source_id)))
                except NotFound:
                    current_source = None  # A deleted source no longer owns generation state.
                if current_source is not None and current_source.get("active_version") == version:
                    current = (await save_in_pool(lambda: self.source_assist(source_id)))
                    current["starter"]["error"] = {"message": AUTO_ERROR["message"], "detail": redact(public_error(exc))}
                    (await save_in_pool(lambda: self.db.execute("UPDATE sources SET assist_json = ? WHERE id = ?", (dumps(current), source_id))))
                    (await save_in_pool(lambda: self._write_generation(source_id, version, "failed", finished_at=now_iso())))
            finally:
                try:
                    if request.get("completed"):
                        completed = request["completed"]
                        if inspect.iscoroutinefunction(completed):
                            await finish_pool_task(asyncio.create_task(completed()))
                        else:
                            await save_in_pool(completed)
                except Exception as exc:
                    # Report callback failure without abandoning queue accounting
                    # or preventing the worker from processing its next source.
                    _LOG.warning("推荐问题完成回调失败，数据源 %s（%s）", source_id, type(exc).__name__)
                finally:
                    try:
                        if limiter is not None:
                            await save_in_pool(limiter.close)
                    finally:
                        if self._limiter is limiter:
                            self._limiter = None
                        self._refreshing = None
                        self._cancelled_sources.discard(source_id)
                        self._queue.task_done()

    # ---------- 存取 ----------
    def project_assist(self, project_id: str) -> dict[str, Any]:
        row = self.db.one("SELECT assist_json FROM projects WHERE id = ?", (project_id,))
        if row is None:
            raise NotFound("项目不存在")
        return load_assist(row["assist_json"], level="project")

    def source_assist(self, source_id: str) -> dict[str, Any]:
        row = self.db.one("SELECT assist_json FROM sources WHERE id = ?", (source_id,))
        if row is None:
            raise NotFound("数据源不存在")
        return load_assist(row["assist_json"], level="source")

    def update_project(self, project_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        merged = normalize_assist(self.project_assist(project_id), patch, level="project")
        self.db.execute("UPDATE projects SET assist_json = ? WHERE id = ?", (dumps(merged), project_id))
        return merged

    def update_source(self, source_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        merged = normalize_assist(self.source_assist(source_id), patch, level="source")
        self.db.execute("UPDATE sources SET assist_json = ?, updated_at = ? WHERE id = ?", (dumps(merged), now_iso(), source_id))
        return merged

    # ---------- 生成 ----------
    def _source_summary(self, source: dict[str, Any], budget: int) -> str:
        """Retain source tables, columns, rules and examples; wire pages bound text."""
        tables = self.catalog.source_tables(source["id"])
        ws, meta = self.workspaces.open(source["id"], source["active_version"], expected_dimension=None, lease=True)
        from ..sources.identifier_case import configured_view
        ws, _ = configured_view(ws, meta, self.catalog.source_spec(source["id"]))
        where = {"db_id": {"$eq": source["id"]}}
        rules = ws.rows(ws.entities.Rule, where, select=["title", "desc"])
        examples = ws.rows(ws.entities.Example, where, select=["question"])
        def render(complete):
            lines: list[str] = [f"## 数据源「{source['name']}」（{source['kind']}，{len(tables['tables'])} 张表）"]
            for t in tables["tables"]:
                rows = f"，约 {t['n_rows']} 行" if t.get("n_rows") is not None else ""
                desc = f"：{t['desc']}" if t.get("desc") else ""
                lines.append(f"- 表 {t['name']}{desc}{rows}")
                cols = t.get("columns") or []
                for c in cols if complete else cols[:30]:
                    cdesc = f" {c['desc']}" if c.get("desc") else ""
                    lines.append(f"  - {c['name']}（{c.get('datatype') or ''}）{cdesc}")
                if not complete and len(cols) > 30:
                    lines.append(f"  - …还有 {len(cols) - 30} 个字段")
            if rules:
                lines.append("业务规则：")
                lines.extend(f"- {r['title']}：{(r.get('desc') or '') if complete else (r.get('desc') or '')[:200]}"
                             for r in (rules if complete else rules[:30]))
            if examples:
                lines.append("已有的示例问题：")
                lines.extend(f"- {e['question']}" for e in (examples if complete else examples[:20]) if e.get("question"))
            text = "\n".join(lines)
            return text if complete or len(text) <= budget else text[:budget] + "\n…（摘要已截断）"
        try:
            return retain_inline(render(False), render(True))
        finally:
            self.workspaces.release(source["id"], source["active_version"])

    def _summary(self, sources: list[dict[str, Any]]) -> str:
        budget = max(2000, SUMMARY_MAX_CHARS // max(1, len(sources)))
        summaries = [self._source_summary(s, budget) for s in sources]
        return retain_inline("\n\n".join(summaries), "\n\n".join(complete_value(s) for s in summaries))

    def source_chat(self, source):
        model_id = (source.get("options") or {}).get("chat_model_id")
        if model_id:
            return self.models.get_chat(model_id)
        if self.catalog.settings.strict_source_chat_model:
            raise Unprocessable("数据源尚未绑定对话模型", code="chat_model_missing")
        return self.models.default_chat()

    async def _ask(self, summary: str, *, cross_note: str, source_id: str | None = None) -> tuple[list[str], str, int]:
        source = await save_in_pool(self.catalog.get_source, source_id) if source_id else {}
        model = await save_in_pool(self.source_chat, source)
        if model is None:
            raise Unprocessable("尚未配置对话模型，请先在「模型」里添加", code="chat_model_missing")
        client = (await save_in_pool(lambda: self.models.chat_client(model.id)))
        prompt = retain_inline(USER_PROMPT.format(count=GENERATE_COUNT, cross_note=cross_note, summary=summary),
                               USER_PROMPT.format(count=GENERATE_COUNT, cross_note=cross_note, summary=complete_value(summary)))
        watch = Stopwatch()
        text = ""
        async def collect():
            nonlocal text
            async for chunk in stream_with_result_pages(client, [{"role": "user", "content": prompt}], tools=None, system=SYSTEM_PROMPT):
                text += chunk.text
        with request_class("background"):
            await request_with_timeout(collect(), model_stall_s())
        reasons: list[str] = []
        questions = parse_questions(text, reasons=reasons)
        if not questions:
            reason = "\n".join(reasons) or format_issues([{"loc": ("questions",), "type": "value_error",
                "msg": f"没有符合现有要求的问题：问题不能为空、不能重复且不能超过 {MAX_QUESTION_CHARS} 字", "input": text}])
            raise Unprocessable("模型没有给出可用的问题，请再试一次", code="assist_empty", detail={"reason": reason})
        return questions, model.model, watch.ms

    def _queryable_sources(self, project_id: str) -> list[dict[str, Any]]:
        return [s for s in self.catalog.list_sources(project_id) if s["queryable"] and s["active_version"]]

    async def generate_for_project(self, project_id: str) -> dict[str, Any]:
        (await save_in_pool(lambda: self.catalog.get_project(project_id)))
        sources = (await save_in_pool(lambda: self._queryable_sources(project_id)))
        if not sources:
            raise Unprocessable("项目内没有可查询的数据源，知识库建成后再生成", code="no_sources")
        return (await save_in_pool(lambda: self._project_auto(sources)))

    async def generate_for_source(self, source_id: str) -> dict[str, Any]:
        source = (await save_in_pool(lambda: self.catalog.get_source(source_id)))
        if not (source["queryable"] and source["active_version"]):
            raise Unprocessable("数据源的知识库尚未就绪，建成后再生成", code="source_not_ready")
        return await StarterGenerator(self).generate(source)

    def _project_auto(self, sources: list[dict[str, Any]]) -> dict[str, Any]:
        """Round robin verified per-source auto caches; project aggregation makes no model call."""
        caches = []
        for source in sources:
            starter = self.source_assist(source["id"])["starter"]
            cache = starter.get("auto") or (starter if starter.get("origin") == "auto" else {})
            caches.append((source["id"], cache))
        items, seen = [], set()
        depth = max((len(c.get("items", [])) for _, c in caches), default=0)
        for n in range(depth):
            for source_id, cache in caches:
                if n >= len(cache.get("items", [])):
                    continue
                item = cache["items"][n]
                if item["question"] in seen:
                    continue
                items.append({**deepcopy(item), "source_id": source_id})
                seen.add(item["question"])
                if len(items) == MAX_QUESTIONS:
                    break
            if len(items) == MAX_QUESTIONS:
                break
        starts = [c["overview"]["date_start"] for _, c in caches if c.get("overview", {}).get("date_start")]
        ends = [c["overview"]["date_end"] for _, c in caches if c.get("overview", {}).get("date_end")]
        groups = [c["overview"]["table_group"] for _, c in caches if c.get("overview", {}).get("table_group")]
        columns = [{**col, "source_id": sid} for sid, c in caches for col in c.get("overview", {}).get("event_date_columns", [])]
        models = list(dict.fromkeys(c.get("generated_model") or c.get("model") for _, c in caches if c.get("generated_model") or c.get("model")))
        return {"questions": [i["question"] for i in items], "items": items, "model": ", ".join(models) or None,
                "generated_model": ", ".join(models) or None, "generated_at": now_iso(), "elapsed_ms": 0,
                "overview": {"table_group": "；".join(groups), "event_date_columns": columns,
                             "date_start": min(starts) if starts else None, "date_end": max(ends) if ends else None,
                             "table_count": sum(c.get("overview", {}).get("table_count", 0) for _, c in caches)}}

    @staticmethod
    def _apply_auto(assist, result):
        cached = {k: deepcopy(v) for k, v in result.items() if k not in ("table_examples", "table_examples_version", "elapsed_ms", "model")}
        starter = assist["starter"]
        starter.pop("error", None)
        starter.pop("note", None)
        starter["auto"] = cached
        # Legacy nonempty lists are administrator lists; rebuilding must retain them.
        origin = starter.get("origin") or ("admin" if starter["questions"] else "auto")
        starter["origin"] = origin
        if origin == "auto":
            mode = starter["mode"]
            starter.update(cached, mode=mode, origin="auto")
        elif cached.get("error"):
            starter["error"] = deepcopy(cached["error"])
        if cached.get("note"):
            starter["note"] = cached["note"]
        return assist

    async def auto_generate(self, source_id: str, changed_tables=None, *, limiter=None) -> dict[str, Any]:
        """Called after publication. Failures remain visible and never roll back a ready version."""
        async with self._locks.setdefault(source_id, asyncio.Lock()):
            result = await self._auto_generate(source_id, changed_tables, limiter=limiter)
            source = (await save_in_pool(lambda: self.catalog.get_source(source_id)))
            cache = result["starter"].get("auto") or {}
            if cache.get("version") == source.get("active_version"):
                result = (await save_in_pool(lambda: self._write_generation(source_id, source["active_version"], "failed" if cache.get("error") else "done", finished_at=now_iso())))
            return result

    def _save_table_examples_batch(self, source, completed):
        """Persist each completed group so a later failed request cannot discard it."""
        source_id, version = source["id"], source["active_version"]
        if self.catalog.get_source(source_id).get("active_version") != version:
            return
        current = self.source_assist(source_id)
        versions = current.setdefault("table_examples_by_version", {})
        previous_version = current.get("table_examples_version")
        if previous_version is not None and previous_version != version:
            versions.setdefault(str(previous_version), deepcopy(current.get("table_examples", {})))
        cache = current.setdefault("table_examples", {})
        cache.update(deepcopy(completed))
        current["table_examples_version"] = version
        versions[str(version)] = deepcopy(cache)
        self.db.execute("UPDATE sources SET assist_json = ? WHERE id = ?", (dumps(current), source_id))

    async def _auto_generate(self, source_id: str, changed_tables=None, *, limiter=None) -> dict[str, Any]:
        source = (await save_in_pool(lambda: self.catalog.get_source(source_id)))
        current = (await save_in_pool(lambda: self.source_assist(source_id)))
        try:
            result = await StarterGenerator(self).generate(source, previous=current.get("table_examples", {}),
                changed_tables=None if changed_tables is None else set(changed_tables), limiter=limiter, allow_empty=True)
            # Re-read only the mutable admin configuration after awaited work so a concurrent
            # administrator save wins; source knowledge is tied to the published version above.
            current = (await save_in_pool(lambda: self.source_assist(source_id)))
            if (await save_in_pool(lambda: self.catalog.get_source(source_id)))["active_version"] != source["active_version"]:
                return current
            current = self._apply_auto(current, result)
            versions = current.setdefault("table_examples_by_version", {})
            if current.get("table_examples_version") is not None:
                versions.setdefault(str(current["table_examples_version"]), deepcopy(current.get("table_examples", {})))
            current["table_examples"] = result["table_examples"]
            current["table_examples_version"] = result["table_examples_version"]
            versions[str(result["table_examples_version"])] = deepcopy(result["table_examples"])
        except Exception as exc:
            current = (await save_in_pool(lambda: self.source_assist(source_id)))
            if (await save_in_pool(lambda: self.catalog.get_source(source_id)))["active_version"] != source["active_version"]:
                return current
            reason = failure_reason(exc)
            error = {"message": AUTO_ERROR["message"], "detail": redact(public_error(exc) if reason == "模型请求失败" else reason)}
            failed = {"questions": [], "items": [], "overview": {}, "version": source["active_version"],
                      "generated_at": now_iso(), "generated_model": None, "error": error}
            current = self._apply_auto(current, failed)
            current["starter"]["error"] = error
            # Do not expose driver/connection/model exception details in public assist JSON.
        (await save_in_pool(lambda: self.db.execute("UPDATE sources SET assist_json = ? WHERE id = ?", (dumps(current), source_id))))
        project_id = source.get("project_id")
        if project_id:
            project = (await save_in_pool(lambda: self.project_assist(project_id)))
            aggregated = (await save_in_pool(lambda: self._project_auto(self._queryable_sources(project_id))))
            project = self._apply_auto(project, aggregated)
            (await save_in_pool(lambda: self.db.execute("UPDATE projects SET assist_json = ? WHERE id = ?", (dumps(project), project_id))))
        return current

    def reset_to_auto_source(self, source_id: str) -> dict[str, Any]:
        assist = self.source_assist(source_id)
        assist["starter"]["origin"] = "auto"
        self._apply_auto(assist, assist["starter"].get("auto") or {"questions": [], "items": [], "overview": {}})
        self.db.execute("UPDATE sources SET assist_json = ?, updated_at = ? WHERE id = ?", (dumps(assist), now_iso(), source_id))
        return assist

    def reset_to_auto_project(self, project_id: str) -> dict[str, Any]:
        self.catalog.get_project(project_id)
        assist = self.project_assist(project_id)
        assist["starter"]["origin"] = "auto"
        self._apply_auto(assist, self._project_auto(self._queryable_sources(project_id)))
        self.db.execute("UPDATE projects SET assist_json = ? WHERE id = ?", (dumps(assist), project_id))
        return assist
