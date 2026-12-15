"""Dashboard-local native agent runs and replayable SQL/Python result lineage.

Each block owns its scope, tool runner and result namespace. Shared Python access
receipts retain the ordinary question prompts, tool schemas and answer policy.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import tempfile
from contextlib import aclosing, asynccontextmanager
from contextvars import ContextVar
from decimal import Decimal, InvalidOperation
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from ..errors import Unavailable
from ..utils.error_reason import split_error_reason
from ..concurrency.pools import finish_pool_task, run_in_pool, save_in_pool, submit_in_pool
from ..hb.query_embedding import question_embedding
from ..llm.request_facts import request_fact_scope
from ..llm.validation_feedback import format_issues, format_validation_error
from ..runs.loop import MODEL_RETRIES, LoopInput, run_loop, system_prompt
from ..runs.policy import parse_policies
from ..runs.input_access import InputAccessPythonWorkspace as DashboardPythonWorkspace, InputAccessToolRunner, _tracked_code
from ..runs.tools import ToolOutcome, ToolRunner
from ..utils.jsonish import strip_fence
from .models import BlockData, BlockOutput, BlockPlan, DashboardBlock, DashboardPlan, DataNote, Encoding, Interval, KnowledgeReceipt, Query, TrendOutput, TrendSeries, ValueHandling, referenced_fields
from .data_rules import normalize_data, validate_display_grain, validate_intervals, validate_numeric_relations, validate_trend
from .period_validation import validate_series_periods
from .precision_validation import validate_sql_precision
from .captions import unsupported_numbers
from . import template_reader
from .bindings import column_profiles, validate_chart_binding
from ..hb.chat_wire import ChatRequestError
from ..llm.public_errors import model_error_message
from .output import DashboardOutputClient
from .diagnostics import start_diagnostics
from .knowledge_errors import rule_failure_reason, unavailable_rules
from rubiksql_hb.rule_failures import capture_rule_failures
from .planning_density import queried_period_facts
from .planning_inputs import source_catalog
from . import progress as dashboard_progress
from .submissions import append_submission
from .recovery import BlockModelBudget, model_budget_stop, retry_backoff
from ..runs.sql_review import looks_like_timeout
from rubiksql_hb.tools.sql import is_timeout_error

log = logging.getLogger(__name__)


class _DensityReview(ValueError):
    """One factual review which permits the model to retain its chosen grain."""


class DashboardClient:
    """Replace only this dashboard invocation's base system instruction.

    For a dashboard made from a template, also offer the template reader and
    attach the template's preview image after a read, unless the model rejects it.
    """

    def __init__(self, client, observe=None, *, template=None, image: str | None = None, no_image_models: set | None = None,
                 model_id: str | None = None):
        self.observe = observe or (lambda _event, _payload: None)
        self.client = DashboardOutputClient(client, observe=self.observe)
        self.template = template
        self.image = image
        self.no_image_models = no_image_models if no_image_models is not None else set()
        self.model_id = model_id
        self.last_failure: str | None = None
        self.stop_code: str | None = None

    def __getattr__(self, name):
        return getattr(self.client, name)

    async def stream(self, messages, *, tools, system, **kwargs):
        from .instructions import BLOCK_SYSTEM, template_block_note

        normal = system_prompt(False)
        context = system[len(normal):] if system and system.startswith(normal) else system or ""
        def physical(event, record):
            if event == "fact.model_request" and record.get("ended_at"):
                fields = ("id", "logical_id", "gateway_request_id", "sent_at", "ended_at", "requested_model",
                          "model", "model_reported", "input_tokens", "output_tokens", "elapsed_seconds",
                          "completed", "http_status", "physical_attempt", "retry_of", "timeout_kind")
                self.observe("dashboard.model", {key: record[key] for key in fields if key in record})

        base = BLOCK_SYSTEM
        tools = [tool for tool in tools if (tool.get("function") or {}).get("name") != "ask_user"]
        if self.template is not None:
            base += template_block_note(self.template)
            tools = [*tools, template_reader.TOOL]
        with request_fact_scope(physical):
            while True:
                dashboard_progress.stage("model")
                image = self.image if self.model_id not in self.no_image_models else None
                sent = template_reader.with_preview_images(messages, image, self.template.name) if image else messages
                received = False
                writing = _ToolWriting()
                try:
                    stream = self.client.stream(sent, tools=tools, system=base + "\n\n" + context, **kwargs)
                    async with aclosing(stream) as chunks:
                        async for chunk in chunks:
                            received = True
                            if getattr(chunk, "think", "") or getattr(chunk, "text", "") or getattr(chunk, "tool_calls", []):
                                dashboard_progress.model_content()
                            if getattr(chunk, "tool_calls", None):
                                writing.observe(chunk.tool_calls)
                            yield chunk
                    self.last_failure = None
                    return
                except (ChatRequestError, TimeoutError) as exc:
                    if code := model_budget_stop(exc):
                        self.stop_code = code
                        # An explicit exhausted budget is terminal, even for HTTP 429.
                        exc.fallback_exhausted = True
                    # Only a request that carried the preview is retried, once, without it.
                    if received or sent is messages or not template_reader.rejects_image(exc):
                        self.last_failure = ("模型服务响应超时" if isinstance(exc, TimeoutError)
                                             else model_error_message(exc, retry_action=""))
                        raise
                    self.no_image_models.add(self.model_id)


class _ToolWriting:
    """Name of the tool call the model is writing now, from the streamed call fragments.

    Only the tool name (and, for finish, whether the reading has started) is
    published; the arguments themselves stay in the engine.
    """

    def __init__(self):
        self.names: dict[int, str] = {}
        self.insight = False
        self.tail = ""

    def observe(self, calls) -> None:
        latest = None
        for position, call in enumerate(calls):
            if not isinstance(call, dict):
                continue
            index = call.get("index", position)
            function = call.get("function") if isinstance(call.get("function"), dict) else {}
            self.names[index] = self.names.get(index, "") + str(function.get("name") or "")
            latest = self.names[index]
            if latest == "finish" and not self.insight:
                # Keys of the finish JSON arrive in order; "insight" marks the reading text.
                self.tail = (self.tail + str(function.get("arguments") or ""))[-64:]
                self.insight = "insight" in self.tail
        if latest:
            dashboard_progress.steps_record("stream_tool", latest, self.insight)


class DashboardToolRunner(InputAccessToolRunner):
    def __init__(self, *args, expected_source_ids: list[str] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.python_lineage: dict[str, dict] = {}
        self.expected_source_ids = list(dict.fromkeys(expected_source_ids or []))
        self.dashboard_output: BlockOutput | None = None
        self.dashboard_result: DashboardBlock | None = None
        self.dashboard_valid_draft: DashboardBlock | None = None
        self.dashboard_caption_advised = False
        self.dashboard_data_advised = False
        self.dashboard_recovery_facts: dict | None = None
        self.dashboard_validate_result = None
        self.dashboard_last_failure: str | None = None
        self.dashboard_finish_failures = 0
        self.dashboard_finish_history = {}
        self.knowledge_receipts: list[KnowledgeReceipt] = []
        self.template = None
        self.template_image = False
        self.dashboard_block_id = None
        self.dashboard_observe = lambda _event, _payload: None
        self.dashboard_sql_attempt = 0
        self.dashboard_finish_attempt = 0
        self.dashboard_call_receipt = ContextVar(f"dashboard_call_{id(self)}", default=None)

    async def capture_sql_submission(self, name, params, *, reused):
        self.dashboard_sql_attempt += 1
        call_id = f"{self.result_pages.run_id}/sql-{self.dashboard_sql_attempt}"
        record = {"kind": "sql", "block_id": self.dashboard_block_id, "call_id": call_id,
                  "attempt": self.dashboard_sql_attempt, "source_id": params["db_id"],
                  "tool": name, "sql": params.get("sql"), "timeout_s": params.get("timeout_s"), "reused": reused}
        pending = self.dashboard_call_receipt.get()
        if pending is not None:
            pending.update(record)
        await save_in_pool(append_submission, self.result_pages.directory, self.result_pages.run_id, record)
        # A public count receipt shares the exact submission point and identity,
        # but never exposes the SQL retained in the private diagnostic file.
        self.dashboard_observe("dashboard.query", {key: record[key] for key in
            ("block_id", "call_id", "source_id", "reused")} | {"run_id": self.result_pages.run_id})

    async def capture_finish_submission(self, arguments):
        self.dashboard_finish_attempt += 1
        raw = arguments.get("answer_markdown")
        try:
            parsed = json.loads(strip_fence(raw)) if isinstance(raw, str) else None
        except (TypeError, ValueError):
            parsed = None
        parsed = parsed if isinstance(parsed, dict) else {}
        frame = self.frames.get(parsed.get("frame_id")) if isinstance(parsed.get("frame_id"), str) else None
        record = {"kind": "finish", "block_id": self.dashboard_block_id,
                  "attempt": self.dashboard_finish_attempt,
                  "call_id": f"{self.result_pages.run_id}/finish-{self.dashboard_finish_attempt}",
                  "source_ids": [frame.source_id] if frame is not None and frame.kind == "sql" else self.expected_source_ids,
                  "frame_id": parsed.get("frame_id"), "encoding": parsed.get("encoding"),
                  "answer_markdown": raw, "arguments": arguments}
        pending = self.dashboard_call_receipt.get()
        if pending is not None:
            pending.update(record)
        await save_in_pool(append_submission, self.result_pages.directory, self.result_pages.run_id, record)

    #: Answered here from bundled template files; not source knowledge or SQL.
    local_tool_names = frozenset({template_reader.TOOL_NAME})

    async def call(self, name: str, arguments: dict):
        receipt = {}
        token = self.dashboard_call_receipt.set(receipt)
        dashboard_progress.steps_record("tool_started", name)
        try:
            outcome = await self._dashboard_call(name, arguments)
        except BaseException as exc:
            if receipt:
                await save_in_pool(append_submission, self.result_pages.directory, self.result_pages.run_id,
                    {**receipt, "kind": receipt["kind"] + ".outcome", "ok": False, "error": type(exc).__name__})
            raise
        else:
            if outcome.extra.get("sql_timeout"):
                self.dashboard_sql_timeouts = getattr(self, "dashboard_sql_timeouts", 0) + 1
            frame = self.frames.get(outcome.frame_id) if getattr(outcome, "frame_id", None) else None
            timed_out = (name in {"run_sql", "run_sql_base", "submit_final_sql", "save_sql_as_table"} and not outcome.ok
                         and bool(outcome.extra.get("sql_timeout")
                                  or looks_like_timeout(f"{outcome.summary or ''} {outcome.text or ''}")
                                  or is_timeout_error(outcome.result)))
            dashboard_progress.steps_record("tool_finished", name, arguments if isinstance(arguments, dict) else {}, outcome,
                                            frame, self.dashboard_result if name == "finish" else None, timed_out)
            if receipt:
                await save_in_pool(append_submission, self.result_pages.directory, self.result_pages.run_id,
                    {**receipt, "kind": receipt["kind"] + ".outcome", "ok": outcome.ok,
                     "error": outcome.error, "summary": outcome.summary})
            return outcome
        finally:
            self.dashboard_call_receipt.reset(token)

    async def _dashboard_call(self, name: str, arguments: dict):
        if name == "finish":
            # Retain even malformed or rejected display submissions, before
            # wait_for_answer and all native/domain validators.
            await self.capture_finish_submission(arguments)
        dashboard_progress.stage("sql" if name in {"run_sql", "run_sql_base", "submit_final_sql", "explain_sql"}
                                 else "python" if name == "run_python" else "tool")
        if name == "get_rules":
            with capture_rule_failures() as failures:
                outcome = await super().call(name, arguments)
            if failures:
                category, reason = rule_failure_reason(failures[0])
                outcome.extra["rule_failure"] = {"category": category, "reason": reason}
            return outcome
        if name == "ask_user":
            return ToolOutcome(text=json.dumps({"error": "dashboard_ask_unavailable",
                "message": "块生成不提供向用户追问。按需求摘要已确认的口径执行；未解决的定义属于需求规划，不能在生成中开启追问。"}, ensure_ascii=False),
                summary="块生成阶段不提供追问", ok=False, error="dashboard_ask_unavailable")
        if name == template_reader.TOOL_NAME:
            if self.template is None:
                return ToolOutcome(text=json.dumps({"error": "unknown tool"}, ensure_ascii=False), summary="未知工具", ok=False, error="unknown_tool")
            log.info("看板区块查看模板 %s（附图=%s）", self.template.id, self.template_image)
            return ToolOutcome(text=template_reader.template_text(self.template, image=self.template_image), summary="查看看板模板示例")
        outcome = await super().call(name, arguments)
        if outcome.ok and name in {"run_sql", "run_sql_base", "submit_final_sql", "run_python"} and outcome.frame_id:
            frame = self.frames.get(outcome.frame_id)
            if frame is not None and name in {"run_sql_base", "submit_final_sql"}:
                coverage = queried_period_facts(frame.sql, frame.columns, frame.rows)
                if coverage:
                    outcome.text += "\n" + json.dumps({"observed_period_coverage": coverage}, ensure_ascii=False)
            if name != "run_python" and frame is not None and not outcome.diagnosis_reused:
                query = (frame.source_id, frame.sql)
                if query not in getattr(self, "_dashboard_finished_queries", set()):
                    self._dashboard_finished_queries = getattr(self, "_dashboard_finished_queries", set()) | {query}
                    self.dashboard_finish_history.clear()
        if name == "finish" and outcome.ok and self.dashboard_output is not None and self.dashboard_validate_result:
            try:
                self.dashboard_result = await self.dashboard_validate_result(self.dashboard_output)
            except ValueError as exc:
                self.dashboard_result = None
                message = format_validation_error(exc, submitted=self.dashboard_output.model_dump())
                outcome = ToolOutcome(text=json.dumps({"error": "dashboard_invalid_result", "message": message,
                     "action": "在本轮修正查询、聚合粒度、真实列编码或value_handling，再调用finish。不要改写或捏造结果。"}, ensure_ascii=False),
                     summary="看板实际结果不符合声明，请修正后再次finish", ok=False, error="dashboard_invalid_result",
                     extra={"dashboard_density_review": True} if isinstance(exc, _DensityReview) else {})
            else:
                # A numeric finding is advice about a valid model draft, never
                # a reason to rewrite it or spend its structural retry budget.
                self.dashboard_valid_draft = self.dashboard_result
                if self.dashboard_recovery_facts is not None:
                    self.dashboard_recovery_facts["_valid_caption_draft"] = self.dashboard_result
                missing = await _caption_diagnostic(self, self.dashboard_result)
                if missing and not self.dashboard_caption_advised:
                    self.dashboard_caption_advised = True
                else:
                    missing = []
                advice = self.dashboard_result.advisories if not self.dashboard_data_advised else []
                if advice:
                    self.dashboard_data_advised = True
                if missing or advice:
                    outcome = ToolOutcome(text=json.dumps({"advisory": "dashboard_caption_numbers",
                        "unsupported_numbers": missing,
                        "message": "这些数字在本块结果中找不到：" + "、".join(missing) if missing else "请查看数据说明",
                        "data_advisories": advice,
                        "action": "可以保留原句和原声明，也可以核对后修改查询、编码或说明，再调用 finish。"}, ensure_ascii=False),
                        summary="看板数据与解读核对建议，可保留或修改后提交", ok=False,
                        error="dashboard_caption_advice", extra={"dashboard_caption_advice": True})
        return outcome

    def loop_tool_error(self, name: str, outcome: ToolOutcome) -> dict | None:
        """Bound rejected finishes, including errors created by the native loop.

        Ordinary SQL/tools do not reset this block's budget. The loop records
        the entire tool round before returning the terminal error, preserving
        its usage, transcript and tool results without SQL-success salvage.
        """
        if name != "finish":
            return None
        if outcome.extra.get("dashboard_caption_advice"):
            return None
        if outcome.ok:
            self.dashboard_last_failure = None
            return None
        try:
            detail = json.loads(outcome.text)
        except (TypeError, ValueError):
            detail = None
        message = (detail.get("message") or detail.get("error")) if isinstance(detail, dict) else outcome.text
        self.dashboard_last_failure = str(message or outcome.summary or outcome.error)
        if outcome.extra.get("dashboard_density_review"):
            return None
        history = getattr(self, "dashboard_finish_history", {})
        key = (outcome.error, self.dashboard_last_failure)
        self.dashboard_finish_failures = history[key] = history.get(key, 0) + 1
        self.dashboard_finish_history = history
        if self.dashboard_finish_failures >= MODEL_RETRIES + 1:
            self.dashboard_result = getattr(self, "dashboard_valid_draft", None)
            return {"code": "dashboard_invalid_result",
                "message": f"本块已有 {self.dashboard_finish_failures} 次提交未通过校验，已停止本块。\n" + self.dashboard_last_failure}
        return None

    def tool_finish(self, answer_markdown: str, followups: list[str] | None = None, chart: dict | None = None,
                    rule_proposal: dict | None = None, description_proposal: dict | None = None,
                    main_frame_id: str | None = None) -> ToolOutcome:
        """Return dashboard contract errors to this same native tool loop.

        Validation precedes the native terminal decision. Successful validation
        still delegates to the unchanged submission/Python-success checks.
        """
        self.dashboard_output = None
        if not isinstance(answer_markdown, str):
            message = format_issues([{"loc": ("answer_markdown",), "type": "string_type", "input": answer_markdown}])
            return ToolOutcome(text=json.dumps({"error": "dashboard_invalid_output", "message": message}, ensure_ascii=False),
                               summary="看板 JSON 参数类型无效", ok=False, error="dashboard_invalid_output")
        try:
            output = BlockOutput.model_validate_json(strip_fence(answer_markdown))
        except ValidationError as exc:
            errors = [{"field": ".".join(map(str, item["loc"])) or "$", "message": item["msg"]}
                      for item in exc.errors(include_input=False, include_url=False)]
            return ToolOutcome(
                text=json.dumps({"error": "dashboard_invalid_output", "fields": errors,
                                 "message": format_validation_error(exc, submitted=answer_markdown),
                                 "action": "修正这些字段后，在本轮重新调用 finish；不要手写数据或更换已执行结果。"}, ensure_ascii=False),
                summary="看板结果字段不符合契约，请修正后再次 finish", ok=False, error="dashboard_invalid_output")
        except (TypeError, ValueError) as exc:
            return ToolOutcome(text=json.dumps({"error": "dashboard_invalid_output", "message": format_validation_error(exc, submitted=answer_markdown)}, ensure_ascii=False),
                               summary="看板 JSON 无效", ok=False, error="dashboard_invalid_output")
        frame = self.frames.get(output.frame_id)
        if frame is None:
            message = format_issues([{"loc": ("frame_id",), "type": "value_error",
                                     "msg": "frame_id 必须是本轮真实工具结果帧", "input": output.frame_id}])
            return ToolOutcome(text=json.dumps({"error": "dashboard_invalid_frame", "message": message}, ensure_ascii=False),
                               summary="看板结果帧不存在", ok=False, error="dashboard_invalid_frame")
        submitted = (self.last_submission or {}).get("main_frame_id")
        selected = main_frame_id or submitted
        if selected and selected != output.frame_id:
            message = format_issues([{"loc": ("frame_id",), "type": "value_error",
                "msg": "必须与提交的最终结果帧相同；先提交所需结果再 finish。", "input": output.frame_id}])
            return ToolOutcome(text=json.dumps({"error": "dashboard_frame_mismatch", "message": message}, ensure_ascii=False),
                               summary="看板 JSON 与已提交结果帧不一致", ok=False, error="dashboard_frame_mismatch")
        native = super().tool_finish(answer_markdown, followups, chart, rule_proposal, description_proposal, main_frame_id)
        if not native.ok:
            return native
        try:
            dependencies = _sql_dependencies(self, frame)
            actual_sources = {item.source_id for item in dependencies}
            expected_sources = set(self.expected_source_ids)
            if expected_sources and not actual_sources <= expected_sources:
                raise ValueError("最终结果引用了当前区块范围之外的数据源")
            if len(expected_sources) > 1 and (frame.kind != "python" or actual_sources != expected_sources):
                raise ValueError("跨源区块必须由 Python 真实读取所有指定源的 SQL 结果；单个源的 SQL 不能作为跨源最终结果")
        except ValueError as exc:
            return ToolOutcome(text=json.dumps({"error": "dashboard_invalid_lineage", "message": format_validation_error(exc, submitted={"frame_id": output.frame_id}),
                                               "expected_source_ids": self.expected_source_ids,
                                               "action": "分别查询所需数据源，在一次 run_python 中通过 inputs[id] 读取真实 SQL 输入并合并；完成后在本轮再次 finish。"}, ensure_ascii=False),
                               summary="看板结果缺少真实 SQL/Python 输入血缘", ok=False, error="dashboard_invalid_lineage")
        self.dashboard_output = output
        return native

    async def tool_run_python(self, code: str, input_ids: list[str]):
        workspace = self.python_workspace
        aliases = getattr(workspace, "aliases", {})
        outcome = await super().tool_run_python(code, input_ids)
        report = outcome.extra.get("python_run", {})
        read_ids = report.get("accessed_input_ids", [])
        if outcome.ok:
            for output in report.get("outputs", []):
                self.python_lineage[output["frame_id"]] = {
                    "code": code, "input_ids": list(input_ids), "read_ids": read_ids,
                    "aliases": dict(aliases), "output_name": output["name"],
                }
        return outcome


@asynccontextmanager
async def _runner(svc, request: dict, source_ids: list[str], run_id: str, *, python: bool = True, publish_failure: bool = True):
    requested = list(dict.fromkeys(request["source_ids"]))
    if not source_ids or any(source not in requested for source in source_ids):
        raise ValueError("区块数据源超出当前授权范围")
    active, embed = await save_in_pool(svc.models.require_active_embedding_client)
    opening = submit_in_pool("tools", svc.runs._open_scope, source_ids, active.dimension, parse_policies(request.get("table_policy")))
    try:
        scope = await asyncio.shield(opening)
    except asyncio.CancelledError:
        if not getattr(opening, "_rubik_pool_admitted", False):
            opening.cancel()
        else:
            scope = await finish_pool_task(opening)
            await save_in_pool(scope.dispose)
        raise
    runner = None
    failed = False
    try:
        runner = DashboardToolRunner(
            scope, question_embedding(embed, svc.settings.query_embed_timeout_s),
            expected_source_ids=source_ids,
            model_rows=svc.settings.model_rows, frame_max_rows=svc.settings.frame_max_rows,
            frame_max_bytes=svc.settings.frame_max_bytes, owner=request.get("owner_key") or "", proposals=False,
            catalog_column_characters=svc.settings.catalog_column_characters,
            tool_result_directory=svc.settings.data_dir / "dashboard-tool-results", tool_result_run_id=run_id,
            python_workspace=DashboardPythonWorkspace(svc.settings.python_workspace_config) if python else None,
        )
        yield scope, runner
    except BaseException as exc:
        failed = True
        # Publish the failure before the existing finally drains owned workers.
        if publish_failure and isinstance(exc, Exception):
            dashboard_progress.failure(exc)
        raise
    finally:
        dashboard_progress.stage("finishing")
        try:
            if runner is not None:
                if failed:
                    runner.threads.cancel_queued()
                async def close_runner():
                    try:
                        # Retrieval/type-review workers may still hold this
                        # scope after caller cancellation. Drain them before
                        # completing SQL or closing any of their resources.
                        await runner.threads.drain()
                        await runner.complete_sql_results()
                        await runner.wait_frame_saves()
                    finally:
                        try:
                            await runner.threads.drain()
                        finally:
                            await save_in_pool(runner.close)
                await finish_pool_task(asyncio.create_task(close_runner()))
        finally:
            await save_in_pool(scope.dispose)


async def _retrieve_rules(scope, runner, question: str):
    """Retrieve using the native defaults and insert full stored fields, not a preview."""
    bodies, receipts = [], []
    for source in scope.sources:
        for attempt in range(1, MODEL_RETRIES + 2):
            outcome = await runner.call("get_rules", {"db_id": source.id, "question": question})
            rows = outcome.result
            errors = [str(row["error"]) for row in rows if isinstance(row, dict) and row.get("error")] if isinstance(rows, list) else []
            if outcome.ok and isinstance(rows, list) and not errors:
                break
            reason = "。".join(errors) or (outcome.summary if not outcome.ok else "规则检索未返回记录列表")
            category, message = unavailable_rules(source.name, failure=outcome.extra.get("rule_failure"),
                                                  invalid_result=outcome.ok and not isinstance(rows, list))
            log.warning("Dashboard get_rules failed for source %s: %s", source.id, reason)
            if outcome.error in {"permission_denied", "forbidden", "unauthorized", "authentication_failed"}:
                raise Unavailable(message, code="dashboard_knowledge_unavailable",
                    detail={"source_id": source.id, "operation": "get_rules", "reason": reason, "category": category})
            if attempt <= MODEL_RETRIES:
                await asyncio.sleep(retry_backoff(attempt))
        else:
            notice = f"本次未使用数据源「{source.name}」的检索业务规则。自动重试后仍无法读取。{message}"
            bodies.append({"source_id": source.id, "rules_unavailable": notice,
                           "action": "判断缺少规则是否影响口径。可依据已有资料继续并说明依据，或将待确认口径交给用户。"})
            receipts.append(KnowledgeReceipt(source_id=source.id, in_context=False, notice=notice))
            continue
        # Native outcome.text may be paged. Structured rows retain the stored
        # desc/example, so a single-call planner receives the complete fields.
        bodies.append({"source_id": source.id, "rules": rows})
        rules = [row for row in rows if isinstance(row, dict) and row.get("virtual_id")]
        receipts.append(KnowledgeReceipt(source_id=source.id,
                         virtual_ids=[str(row["virtual_id"]) for row in rules],
                         titles=[str(row.get("title") or "") for row in rules], in_context=True))
    return bodies, receipts


async def planning_context(svc, request: dict) -> dict:
    """Use normal permitted source/rule context without a query or chat call."""
    from ..runs.context import build_context

    run_id = "dashboard-plan-context-" + uuid4().hex
    async with _runner(svc, request, request["source_ids"], run_id, python=False) as (scope, runner):
        rules, receipts = await _retrieve_rules(scope, runner, request["question"])
        knowledge = await build_context(scope, request["question"], runner, runner.served_rules, bound=False)
        sources = [{"id": source.id, "name": source.name, "kind": source.kind,
                    "knowledge_version": source.meta.version,
                    "tables": await save_in_pool(source_catalog, source)} for source in scope.sources]
        return {"sources": sources, "knowledge": knowledge, "retrieved_rules": rules,
                "_knowledge_receipts": [receipt.model_dump() for receipt in receipts]}


class DashboardBlockError(ValueError):
    """Carry an internal failure code separately from the public reason."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _error(block: BlockPlan | DashboardBlock, error: Exception, run_id: str) -> DashboardBlock:
    value = block.model_dump()
    message = str(getattr(error, "message", None) or error)
    code = getattr(error, "code", None)
    if isinstance(error, TimeoutError):
        code, message = "timeout", str(error) or "本块处理超时，请点击「重试本块」。"
    elif isinstance(error, ChatRequestError):
        code, message = "model_error", model_error_message(error, retry_action="请点击「重试本块」")
    code, message = split_error_reason(message, code)
    value.update(status="error", error=message, error_code=code or "dashboard_block_error", run_id=run_id,
                 insight="", insight_checked=False)
    return DashboardBlock.model_validate(value)


def _loop_failure(result, validation_feedback: str | None = None) -> ValueError:
    if result.clarification:
        clarification = result.clarification
        question = str(clarification.get("question") or "请补充本区块的统计口径")
        options = [str(option["title"]) for option in clarification.get("options", [])
                   if isinstance(option, dict) and option.get("title")]
        choices = "；可选口径：" + "、".join(options) if options else ""
        return DashboardBlockError("clarification_required", "本区块需要补充说明：" + question + choices)
    failure = result.error or {}
    if isinstance(failure, dict):
        code = str(failure.get("code") or result.status)
        message = str(failure.get("detail") or failure.get("message") or "区块分析未完成")
        if code == "no_submission":
            message = "模型没有提交本块的最终结果，请点击「重试本块」。"
        elif code == "max_steps":
            message = "模型用完了本块允许的分析步数，还没有完成结果，请点击「重试本块」。"
        message = message.replace("请点「重新提问」", "请点击「重试本块」")
        if validation_feedback and validation_feedback not in message:
            message += "\n最后一次提交未通过校验：" + validation_feedback
        return DashboardBlockError(code, message)
    return DashboardBlockError(str(result.status), "区块分析未完成：" + str(failure or result.status))


def _sql_dependencies(runner: DashboardToolRunner, frame) -> list:
    if frame.kind == "sql":
        return [frame]
    if frame.kind != "python" or not frame.python_success or frame.python_scope != runner.result_pages._scope():
        raise ValueError("区块最终结果不是当前范围内成功的 SQL 或 Python 结果")
    lineage = runner.python_lineage.get(frame.frame_id)
    if not lineage:
        raise ValueError("Python 结果没有真实输入读取记录")
    if not frame.input_ids or set(frame.input_ids) - set(lineage["read_ids"]):
        raise ValueError("Python 登记了输入但代码没有读取所有输入")
    dependencies = []
    for result_id in frame.input_ids:
        dependency = next((item for item in runner.frames.values() if item.result_id == result_id), None)
        if dependency is None or dependency.kind != "sql":
            raise ValueError("看板合并必须直接读取本次 SQL 结果，不能使用手填数据或嵌套 Python 输入")
        dependencies.append(dependency)
    return dependencies


def _numeric(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        result = Decimal(str(value))
        return result if result.is_finite() else None
    except InvalidOperation:
        return None


def _data_note(data: BlockData, frame, dependencies, supplied: dict | None = None) -> DataNote:
    supplied = supplied if isinstance(supplied, dict) else {}
    actual = {_numeric(value) for row in data.rows for value in row}
    actual.discard(None)
    totals = supplied.get("totals") or {}
    total = supplied.get("total_rows")
    # LIMIT/OFFSET are part of the requested query, including inside subqueries.
    # Only saved-result/source evidence can establish that its result is partial.
    # Preview caps do not lose rows from the complete saved result read by _data.
    partial = any(item.possibly_truncated or not item.row_count_exact
                  or (item.completeness is not None and not item.completeness.get("complete"))
                  for item in [frame, *dependencies])
    kind = supplied.get("kind") or ("truncated" if partial else "complete")
    model_text = supplied.get("text") or ""
    text = [model_text or {
        "summarized": "已展示模型声明的汇总或排序结果。",
        "truncated": "本次结果标为截断。",
        "complete": "已读取该查询保存的全部结果。" if not partial else "",
    }[kind]]
    if partial:
        text.append("结果保存不完整或数据源报告截断。")
    unverified = []
    supported_total = (total == frame.row_count if kind == "complete" and not partial
                       else total in actual and total >= len(data.rows) if total is not None else False)
    if total is not None and not supported_total:
        unverified.append(f"模型声明的总行数 {total} 未核实。")
    missing = [key for key, value in totals.items() if _numeric(value) not in actual]
    if missing:
        unverified.append("模型声明的这些合计未核实：" + "、".join(missing) + "。")
    text.extend(unverified)
    if frame.source_result_notice:
        text.append(frame.source_result_notice)
    return DataNote(kind=kind, text="".join(text), displayed_rows=len(data.rows),
                    total_rows=total if total is not None else frame.row_count if not partial and kind == "complete" else None,
                    totals=totals, source_incomplete=partial, unverified=unverified, model_text=model_text)


async def _data(runner, frame, max_bytes: int, dependencies, supplied_note=None) -> tuple[BlockData, DataNote]:
    await runner.complete_sql_results(frame_ids=[frame.frame_id])
    runner.refresh_sql_frames()
    frame = runner.frames[frame.frame_id]
    if not frame.result_id:
        raise ValueError("区块缺少可读取的完整保存结果，不能使用预览数据")

    def read():
        with tempfile.TemporaryDirectory(prefix="rubik-dashboard-data-") as directory:
            saved = runner.result_pages.materialize_input(frame.result_id, Path(directory), max_bytes=max_bytes)
            with Path(saved["path"]).open(encoding="utf-8") as file:
                rows = [json.loads(line) for line in file]
            return BlockData(columns=list(saved["columns"]), rows=rows)

    data = await asyncio.to_thread(read)
    return data, _data_note(data, frame, dependencies, supplied_note)


async def _trend_series(svc, runner, block: DashboardBlock, trend: dict | None) -> TrendSeries | None:
    """Read the KPI trend query's complete saved result, like any other block query."""
    if not trend:
        return None
    spec = TrendOutput.model_validate(trend)
    frame = runner.frames.get(spec.frame_id)
    if frame is None:
        raise ValueError("trend.frame_id 必须是本轮真实执行的趋势 SQL 结果帧")
    if frame.kind != "sql":
        raise ValueError("KPI 趋势必须直接来自一条只读 SQL 的结果")
    if frame.source_id not in block.source_ids:
        raise ValueError("KPI 趋势查询引用了本块范围之外的数据源")
    data, _note = await _data(runner, frame, svc.settings.python_max_output_bytes, [frame])
    return TrendSeries(x=spec.x, y=spec.y, query=Query(source_id=frame.source_id, sql=frame.sql, frame_id=frame.frame_id), data=data)


async def _check_precision(runner, frame, data, *, dimensions=(), measures=(), decimals=None):
    if frame.kind != "sql":
        return
    source = runner.scope.resolve(frame.source_id) if hasattr(runner.scope, "resolve") else None
    handle = getattr(source, "_handle", None)
    await runner.threads.run_save(validate_sql_precision, frame.sql, data, dimensions=dimensions, measures=measures,
                                  decimals=decimals, dialect=getattr(handle, "sqlglot_dialect", None),
                                  column_type=getattr(source, "column_type", None))


async def _block_result(svc, original, runner, frame, run_id, *, encoding=None, insight="", text="", data_note=None, value_handling=None,
                        intervals=None, trend=None, require_trend=False, title=None, series_periods=None,
                        check_precision=False):
    dependencies = _sql_dependencies(runner, frame)
    actual_sources = list(dict.fromkeys(item.source_id for item in dependencies))
    expected_sources = original.source_ids
    if any(source not in expected_sources for source in actual_sources):
        raise ValueError("区块结果包含计划之外的数据源")
    if len(expected_sources) > 1 and (frame.kind != "python" or set(actual_sources) != set(expected_sources)):
        raise ValueError("跨源区块必须由 Python 真实读取所有指定源的 SQL 结果")
    data, note = await _data(runner, frame, svc.settings.python_max_output_bytes, dependencies, data_note)
    value = original.model_dump()
    if title is not None:
        value["title"] = title
    if trend and trend.get("period_grain"):
        value["trend"] = {**(value.get("trend") or {}), "period_grain": trend["period_grain"]}
    queries = [Query(source_id=item.source_id, sql=item.sql, frame_id=item.frame_id) for item in dependencies]
    value.update(queries=[query.model_dump() for query in queries], data=data.model_dump(), data_note=note.model_dump(),
                 frame_ids=[item.frame_id for item in dependencies] + ([frame.frame_id] if frame.kind == "python" else []),
                 run_id=run_id, status="ready", error=None, error_code=None, insight=insight, insight_checked=False, text=text)
    receipts = getattr(runner, "knowledge_receipts", [])
    value["knowledge_receipts"] = [receipt.model_dump() for receipt in receipts]
    if encoding is not None:
        planned_metrics = {metric.field: metric for metric in original.encoding.metrics}
        encoding = {**encoding, "metrics": [
            {"missing_value": planned_metrics[metric["field"]].missing_value, **metric}
            if metric["field"] in planned_metrics else metric
            for metric in encoding.get("metrics", [])
        ]}
        value["encoding"] = Encoding.model_validate(encoding).model_dump()
    if value_handling is not None:
        value["value_handling"] = ValueHandling.model_validate(value_handling).model_dump()
    if series_periods is not None:
        value["series_periods"] = series_periods
    if intervals is not None:
        value["intervals"] = [Interval.model_validate(item).model_dump() for item in intervals]
    if frame.kind == "python":
        lineage = runner.python_lineage[frame.frame_id]
        input_queries = []
        # Preserve the exact aliases used by the code so refresh binds new real
        # outputs to those names without modifying or regenerating that code.
        for key in lineage["input_ids"]:
            item = runner.frames.get(key)
            if item is None:
                item = next((candidate for candidate in dependencies if candidate.result_id == key), None)
            if item is None:
                raise ValueError("Python 输入缺少来源 SQL")
            input_queries.append(Query(source_id=item.source_id, sql=item.sql, frame_id=key).model_dump())
        if lineage["aliases"]:
            for query in input_queries:
                query["frame_id"] = next((old for old, current in lineage["aliases"].items() if current == query["frame_id"]), query["frame_id"])
        value.update(python_code=lineage["code"], python_inputs=input_queries, python_output_name=lineage["output_name"],
                     input_read_ids=lineage["read_ids"])
    else:
        value.update(python_code=None, python_inputs=[], python_output_name=None, input_read_ids=[])
    known_columns = set(data.columns)
    fields = referenced_fields(Encoding.model_validate(value["encoding"]))
    unknown = [field for field in dict.fromkeys(fields) if field not in known_columns]
    advice = list(note.unverified)
    if unknown:
        advice.append("图表绑定字段不在结果中：" + "、".join(field or "空字符串" for field in unknown) + "。实际列：" + "、".join(data.columns))
    value.update(display_as_table=bool(unknown), advisories=advice, trend_series=None)
    result = DashboardBlock.model_validate(value)
    # Invalid cross-period dates must return to the existing finish retry loop,
    # rather than being published through chart-to-table/advisory fallbacks.
    validate_series_periods(result)
    if check_precision:
        encoding = result.encoding
        decimals = {metric.field: metric.decimals for metric in encoding.metrics}
        await _check_precision(runner, frame, data, decimals=decimals,
                               dimensions={*encoding.dimensions, encoding.x, encoding.series, encoding.source,
                                           encoding.target, encoding.parent, result.value_handling.period_field},
                               measures={*decimals, *encoding.y, encoding.value})

    def describe(exc):
        return format_validation_error(exc, submitted=result.model_dump(exclude={"data", "trend_series"}),
                                       max_value_chars=300).partition("\n")[2].removeprefix("1. ")

    def advise(check, *args):
        try:
            check(*args)
        except ValueError as exc:
            message = str(exc)
            if check is validate_chart_binding:
                finding = json.loads(message)
                message = "。".join([*finding["problems"], finding["needs"]])
            else:
                message = describe(exc)
            if message not in result.advisories:
                result.advisories.append(message)
            return False
        return True

    if not unknown and not advise(validate_chart_binding, data, result):
        result.display_as_table = True
    if not advise(validate_display_grain, data, result):
        result.display_as_table = True
    metric_indices = [data.columns.index(metric.field) for metric in result.encoding.metrics if metric.field in known_columns]
    excluded = sum(any(row[i] is None for i in metric_indices) for row in data.rows) if result.value_handling.null == "exclude" else 0
    try:
        normalized = normalize_data(data, result)
    except ValueError as exc:
        result.advisories.append(f"未能按缺值或期间声明处理结果，保留查询原始行。{describe(exc)}")
    else:
        if not advise(validate_display_grain, normalized, result):
            result.display_as_table = True
        filled = len(normalized.rows) - len(data.rows) + excluded
        if excluded:
            result.data_note.text += f"已按声明排除 {excluded} 行无值记录。"
        if filled:
            result.data_note.text += f"已按声明补齐 {filled} 行缺失周期，各指标按缺值声明显示。"
        result.data = normalized
        result.data_note.displayed_rows = len(normalized.rows)
    if not unknown:
        advise(validate_numeric_relations, result)
    advise(validate_intervals, result)
    if trend:
        result.trend_series = await _trend_series(svc, runner, result, trend)
        if check_precision:
            series = result.trend_series
            await _check_precision(runner, runner.frames[series.query.frame_id], series.data,
                                   dimensions={series.x}, measures={series.y})
        advise(validate_trend, result)
    elif require_trend and result.trend is not None and result.type == "kpi":
        result.advisories.append("规划要求 KPI 趋势，但未提交趋势查询结果。可另执行一条按 trend.period_grain 分组的同口径 SQL，"
                                 "并在 finish 中提供 trend 的 frame_id、x、y。")
    return result


async def _caption_diagnostic(runner, block: DashboardBlock, observe=None) -> list[str]:
    """Retain the model's exact caption and attach factual numeric findings."""
    missing = list(dict.fromkeys(unsupported_numbers(block.insight, block))) if block.insight.strip() else []
    block.insight_checked = True
    record = {"kind": "caption.diagnostic", "block_id": block.id,
              "insight": block.insight, "unsupported_numbers": missing}
    pages = getattr(runner, "result_pages", None)
    if pages is not None:
        await save_in_pool(append_submission, pages.directory, pages.run_id, record)
    notify = observe or getattr(runner, "dashboard_observe", lambda _event, _payload: None)
    notify("dashboard.caption_diagnostic", {"block_id": block.id, "run_id": block.run_id,
           "unsupported_numbers": missing})
    return missing


def _plan_template(plan: DashboardPlan):
    """The template a plan was made from, or None for a free-form dashboard."""
    from .templates import get_template

    if not plan.template_id:
        return None
    try:
        return get_template(plan.template_id)
    except ValueError:
        return None


async def generate_block(svc, request: dict, plan: DashboardPlan, block: BlockPlan) -> DashboardBlock:
    from .instructions import block_question

    run_id = "dashboard-block-" + uuid4().hex
    if request.get("_recovery_facts") is not None:
        request["_recovery_facts"]["run_id"] = run_id
    try:
        if not block.source_ids:
            block = block.model_copy(update={"source_ids": plan.source_ids})
        budget = request.get("_block_model_budget") or BlockModelBudget(
            getattr(svc.settings, "dashboard_block_budget_s", 3600.0))
        forward = request.get("_runtime_observe") or (lambda _event, _payload: None)
        def observe(event, payload):
            if event == "step.start":
                dashboard_progress.stage("model")
            elif event in {"reasoning.delta", "text.delta", "tool.delta"}:
                dashboard_progress.model_content()
            elif event == "dashboard.model_wait_budget":
                dashboard_progress.stage("retrying")
                dashboard_progress.note("本区块已暂停，稍后用已保存的查询结果继续", **payload)
            forward(event, {"block_id": block.id, **payload})
        async with _runner(svc, request, block.source_ids, run_id) as (scope, runner):
            runner.dashboard_block_id = block.id
            runner.dashboard_observe = observe
            runner.dashboard_recovery_facts = request.get("_recovery_facts")
            model = await save_in_pool(lambda: svc.models.get_chat(request["chat_model_id"]) if request.get("chat_model_id") else svc.models.default_chat())
            if model is None:
                raise ValueError("请先配置并选择对话模型")
            rules, runner.knowledge_receipts = await _retrieve_rules(scope, runner, request.get("question", "") + "\n" + block.metric_definition)
            for receipt in runner.knowledge_receipts:
                observe("dashboard.knowledge", {"block_id": block.id, **receipt.model_dump()})
            density_reviewed = []
            template = _plan_template(plan)
            async def validate(output):
                result = await _block_result(svc, block, runner, runner.frames[output.frame_id], run_id,
                    encoding=output.encoding.model_dump(exclude_unset=True), insight=output.insight, text=output.text,
                    data_note=output.data_note.model_dump(exclude_unset=True) if output.data_note is not None else None,
                    value_handling=output.value_handling.model_dump() if output.value_handling is not None else None,
                    intervals=[item.model_dump() for item in output.intervals] if output.intervals is not None else None,
                    trend=output.trend.model_dump() if output.trend is not None else None, require_trend=True,
                    title=output.title, check_precision=True,
                    series_periods=[item.model_dump() for item in output.series_periods] if output.series_periods is not None else None)
                density = template_reader.density_feedback(template, plan, block, result)
                if density and not density_reviewed:
                    density_reviewed.append(True)
                    raise _DensityReview(json.dumps(density, ensure_ascii=False))
                return result
            runner.dashboard_validate_result = validate
            client = await save_in_pool(svc.models.chat_client, model.id)
            no_image_models = request.get("_no_image_models", set())
            image = (template_reader.preview_data_url(template.id)
                     if template is not None and svc.settings.dashboard_template_image and model.id not in no_image_models else None)
            runner.template, runner.template_image = template, image is not None
            diagnostics = await start_diagnostics(svc, request, model, client, operation="block", run_id=run_id)
            dashboard_client = DashboardClient(diagnostics.client, observe, template=template, image=image, no_image_models=no_image_models,
                                               model_id=model.id)
            question = block_question(plan, block, {**request, "retrieved_rules": rules})
            if request.get("_recovery_summary"):
                question += ("\n\n上一轮本块的真实失败记录（本轮仍使用同一计划和业务定义）：\n"
                             + request["_recovery_summary"])
            result = None
            try:
                result = await run_loop(LoopInput(
                    question=question, history=[], scope=scope,
                    pasted_blocks=request.get("pasted_blocks", []),
                    client=dashboard_client, runner=runner,
                    max_steps=svc.settings.max_steps,
                    model_context_window_tokens=model.context_window_tokens or svc.settings.model_context_window_tokens,
                    model_output_reserve_tokens=svc.settings.model_output_reserve_tokens,
                    followups=False, chart=False, wording=False, followup_fill=False, diagnostics=False, run_id=run_id,
                    block_model_budget=budget,
                ), observe, lambda: False)
                if result.status != "done" and getattr(runner, "dashboard_valid_draft", None) is None:
                    error = _loop_failure(result, getattr(runner, "dashboard_last_failure", None))
                    dashboard_progress.failure(error)
                    raise error
                if runner.dashboard_result is None and dashboard_client.last_failure:
                    if getattr(runner, "dashboard_valid_draft", None) is not None:
                        runner.dashboard_result = runner.dashboard_valid_draft
                    else:
                        error = DashboardBlockError("model_error", dashboard_client.last_failure)
                        dashboard_progress.failure(error)
                        raise error
            except Exception:
                if getattr(runner, "dashboard_valid_draft", None) is None:
                    raise
                runner.dashboard_result = runner.dashboard_valid_draft
            finally:
                if runner.dashboard_result is None and getattr(runner, "dashboard_valid_draft", None) is not None:
                    runner.dashboard_result = runner.dashboard_valid_draft
                facts = request.get("_recovery_facts")
                if facts is not None:
                    facts["validation_message"] = runner.dashboard_last_failure or ""
                    facts["sql_timeout_count"] = getattr(runner, "dashboard_sql_timeouts", 0)
                    if dashboard_client.stop_code:
                        facts["stop_code"] = dashboard_client.stop_code
                dashboard_progress.stage("finishing")
                await diagnostics.finish(getattr(runner, "dashboard_result", None) is not None)
            if result is not None:
                observe("dashboard.block_usage", {"block_id": block.id, "run_id": run_id, "usage": result.usage})
            if runner.dashboard_result is not None:
                return runner.dashboard_result
            # SQL-only salvage still cannot manufacture a dashboard finish.
            feedback = getattr(runner, "dashboard_last_failure", None)
            if feedback:
                raise DashboardBlockError("dashboard_invalid_result", "本块未能在允许步数内修正提交。\n" + feedback)
            raise DashboardBlockError("dashboard_invalid_output", "模型没有提供可读取的看板最终结果，请点击「重试本块」。")
    except Exception as exc:
        failed = _error(block, exc, run_id)
        log.warning("Dashboard block %s failed (run_id=%s, code=%s): %s", block.id, run_id, failed.error_code, failed.error)
        return failed


async def refresh_block(svc, request: dict, block: DashboardBlock) -> DashboardBlock:
    """Execute the saved SQL and saved merge code without asking a model for SQL."""
    run_id = "dashboard-refresh-" + uuid4().hex
    try:
        # Refresh converts an ordinary execution/render failure into an error
        # block after closing its readers. It still uses the outer stage timer.
        async with _runner(svc, request, block.source_ids, run_id, publish_failure=False) as (_scope, runner):
            queries = block.python_inputs if block.python_code else block.queries
            if not queries:
                raise ValueError("区块没有可刷新的原始 SQL")

            async def replay(query, failure):
                outcome = await runner.call("run_sql_base", {"db_id": query.source_id, "sql": query.sql})
                if not outcome.ok or outcome.frame_id not in runner.frames:
                    code = outcome.error or "sql_error"
                    if code in {"tool_error", "sql_error"} and getattr(outcome, "extra", {}).get("sql_timeout"):
                        code = "sql_timeout"
                    raise DashboardBlockError(code, outcome.summary or failure)
                return runner.frames[outcome.frame_id]

            frames = []
            aliases = {}
            for query in queries:
                frame = await replay(query, "刷新 SQL 失败")
                frames.append(frame)
                if query.frame_id:
                    aliases[query.frame_id] = frame.frame_id
            if block.python_code:
                runner.python_workspace.aliases = aliases
                outcome = await runner.call("run_python", {"code": block.python_code, "input_ids": [item.frame_id for item in frames]})
                if not outcome.ok:
                    raise DashboardBlockError(outcome.error or "python_error", outcome.summary or "刷新 Python 合并失败")
                outputs = [output for output in outcome.extra.get("python_run", {}).get("outputs", [])
                           if output["name"] == block.python_output_name]
                if len(outputs) != 1:
                    raise ValueError("刷新没有返回原来的 Python 输出表")
                final = runner.frames[outputs[0]["frame_id"]]
            else:
                if len(frames) != 1:
                    raise ValueError("多条查询缺少可重放的 Python 合并代码")
                final = frames[0]
            trend = None
            if block.trend_series is not None:
                # The saved trend SQL is replayed as-is; its new frame replaces the old rows.
                query = block.trend_series.query
                trend_frame = await replay(query, "刷新 KPI 趋势 SQL 失败")
                trend = {"frame_id": trend_frame.frame_id, "x": block.trend_series.x, "y": block.trend_series.y}
            saved_note = block.data_note
            summary = {"kind": saved_note.kind, "text": saved_note.model_text, "totals": saved_note.totals,
                       "total_rows": saved_note.total_rows if saved_note.kind == "summarized" else None}
            refreshed = await _block_result(svc, block, runner, final, run_id,
                insight=block.insight, text=block.text, trend=trend,
                require_trend=True, data_note=summary if saved_note.kind == "summarized" else None)
            refreshed.knowledge_receipts = block.knowledge_receipts
            await _caption_diagnostic(runner, refreshed, request.get("_runtime_observe"))
            return refreshed
    except Exception as exc:
        return _error(block, exc, run_id)
