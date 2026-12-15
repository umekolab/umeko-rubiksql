"""Plan once, publish independent checked blocks, and apply scoped versioned edits.

The web owns snapshots. A disconnected event consumer cancels its producer and
waits for the active stream and SQL/Python resources to close.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from datetime import datetime, timezone
from uuid import uuid4
from types import SimpleNamespace
from weakref import WeakKeyDictionary

from pydantic import ValidationError as ModelValidationError

from ..concurrency.pools import save_in_pool
from ..concurrency.activity import ActivityResource, hold_resource
from ..errors import EngineError, Unavailable, Unprocessable, ValidationError
from ..hb.chat_wire import ChatRequestError
from ..hb.aux_model_pages import READ_TOOL, inline_input, input_window_tokens
from ..hb.request_budget import ContextBudgetError, RequestBudgetPolicy, request_budget
from ..hb.model_diagnostics import CURRENT as CURRENT_DIAGNOSTIC
from ..documents.context import DocumentContext
from ..documents.pasted import pasted_blocks, pasted_context, text_characters
from ..runs.tool_results import ToolResultPages
from ..llm.public_errors import model_error_message
from ..llm.request_facts import request_fact_scope
from ..llm.waits import StepNoProgressBudget
from ..llm.validation_feedback import format_validation_error
from ..runs.loop import MODEL_RETRIES
from ..runs.stream import merge_tool_calls
from ..unexpected_errors import unexpected_engine_error
from .data_rules import validate_intervals
from .instructions import PLAN_SYSTEM, template_plan_note
from .models import BlockPlan, Dashboard, DashboardBlock, DashboardPlan, EditPatch, Layout, ModelObservation
from .runtime import generate_block, planning_context, refresh_block, _error as block_error
from . import template_reader
from . import progress as dashboard_progress
from .templates import get_template
from .output import DashboardOutputError, response_issue
from .planning_recovery import (CORRECTION_LIMIT, DASHBOARD_STRUCTURE_TOOLS, REPEATS_WITHOUT_PROGRESS, Recovery,
                                Reply, assess, fill_outline, schema_without)
from .planning_density import planning_density_facts, planning_period_facts
from .planning_inputs import planning_input_facts
from .diagnostics import start_diagnostics
from .knowledge_errors import source_not_ready
from .recovery import BlockModelBudget, MAX_ATTEMPTS, recover_block, retry_backoff, wait_for_model_recovery

log = logging.getLogger(__name__)

EDIT_SYSTEM = """你是结构化看板编辑器，只输出 JSON 补丁，不输出 HTML 或数据行。
提交一份完整补丁，优先调用一次 dashboard_edit_patch；服务不支持函数调用时，在正文返回同样结构的完整 JSON 对象。
不要仅在思考中写补丁，不附解释文字或 Markdown；返回内容遵守实际JSON Schema。
只改用户选中的块；只有 scope=page 才能改整页主题、布局、增删块。
格式：{title?,theme?,layouts?:{块ID: {desktop:{x,y,w,h},phone:{x,y,w,h}}},
blocks?:[{id,...需修改的BlockPlan字段,refresh_data:boolean,style?:{...}}],
add_blocks?:[完整BlockPlan],remove_block_ids?:[ID]}。
blocks 中每项必须有字符串 id；其余 BlockChange 字段只在需要修改时提交，类型遵守函数 Schema。
encoding.y/dimensions/order 是字符串数组，dimension_labels 是字符串映射；metrics 是对象数组，
每项 field 必填且为字符串，role 只能取 value/comparison/share/target/contribution。
value_handling 等对象不能改写成字符串；只使用对应 Schema 中列出的字段。
layouts 按块ID映射到布局对象；desktop/phone 的坐标和尺寸为整数，遵守 Schema 边界。
theme 只能用 light/dark，remove_block_ids 是字符串数组，refresh_data 是布尔值。
add_blocks 中每项必须有非空 id、合法 type、title 和非空 metric_definition，字段类型同规划契约。
仅换图表、标题、颜色、布局时 refresh_data=false，保留真实数据和查询；
改统计口径、SQL、范围、筛选或指标时 refresh_data=true，程序会重新查询选中块。
用户要求重试失败块、重新执行查询或重新生成选中块时，也须令对应块 refresh_data=true，即使原口径没有改变。
保留未要求修改的字段。新增块必须有中文metric_definition、source_ids、类型和唯一ID。
不生成任何虚构数据。仅选中块的编辑不能改整页title/theme/layouts或其他块。
未请求的样式和字段省略；style只写需要改变的属性，不重置原有字体、颜色、间距。
只排序时若当前未满足排序，refresh_data=true，真实查询按要求ORDER BY；不能仅改标题。
新增块布局放在现有内容之后，保留全部旧块。环形类型是ring，不是donut。
"""


def _template_block(block, template=None) -> dict:
    """What the planner needs from one template block: what it draws, where, and which
    optional annotations (highlighted interval, KPI trend line) the preview shows."""
    item = {"type": block.type, "title": block.title}
    if block.intervals:
        item["intervals"] = [{"label": interval.label} for interval in block.intervals]
    if block.trend is not None:
        item["trend"] = {"period_grain": block.trend.period_grain}
    if template is not None:
        points = template_reader.example_point_counts(template, block)
        if points:
            item["points_per_line"] = points
    item["layout"] = block.layout.model_dump()
    return item


def output_failure_message(planning: bool, kind: str = "invalid_function_call", *, resubmitted: bool = False) -> str:
    label = "看板规划" if planning else "看板修改"
    prefix = "看板规划没有生成：" if planning else "看板修改没有完成："
    if kind == "output_truncated":
        return prefix + "输出达到长度上限，改用骨架和逐块补全的方式后，仍没有可用结果。"
    if kind == "incomplete_output":
        return prefix + "模型返回的内容没有写完，让模型重交后仍不完整。"
    if kind == "max_steps":
        return prefix + "模型在允许的处理步数内只读取了输入，没有提交结果。"
    retry = "，让模型重交后仍不正确" if resubmitted else ""
    return prefix + f"模型没有按要求返回有效的{label}{retry}。"


def _patch_error(message: str, field: tuple, value) -> ValidationError:
    issue = {"loc": field, "type": "value_error", "msg": message, "input": value}
    return ValidationError(message, detail={"submission_issues": [issue]})


def _validate_part(contract, value, path):
    try:
        return contract.model_validate(value)
    except ModelValidationError as exc:
        raise ModelValidationError.from_exception_data(contract.__name__, [
            {**error, "loc": (*path, *error["loc"])} for error in exc.errors(include_url=False)
        ]) from None


class DashboardService:
    def __init__(self, services):
        self.services = services
        self.capacity = asyncio.Semaphore(services.settings.max_concurrent_runs)
        self._capacity_resources = WeakKeyDictionary()
        self.tasks: set[asyncio.Task] = set()
        #: Chat models that rejected a template preview image in this process.
        self.no_image_models: set[str] = set()

    @asynccontextmanager
    async def _capacity(self):
        semaphore = self.capacity
        resource = self._capacity_resources.get(semaphore)
        if resource is None:
            resource = self._capacity_resources[semaphore] = ActivityResource()
        with dashboard_progress.resource_wait(resource):
            await semaphore.acquire()
        try:
            with hold_resource(resource):
                yield
        finally:
            semaphore.release()

    def validate_request(self, body: dict) -> dict:
        request = dict(body)
        request["pasted_blocks"] = pasted_blocks(request.get("pasted_blocks"), settings=getattr(self.services, 'settings', None), owner=request.get('owner_key', ''))
        if text_characters(str(request.get("question") or "")) > 4000:
            raise ValidationError("输入文字最多 4000 字，请删减后发送")
        source_ids = request.get("source_ids")
        if not isinstance(source_ids, list) or not source_ids:
            raise ValidationError("看板需要非空 source_ids 列表")
        request["source_ids"] = list(dict.fromkeys(source_ids))
        project_id = request.get("project_id")
        if project_id:
            self.services.catalog.get_project(project_id)
        for sid in request["source_ids"]:
            source = self.services.catalog.get_source(sid)
            if project_id and source.get("project_id") != project_id:
                raise ValidationError("数据源不可用或不属于所选项目")
            if not source.get("queryable"):
                raise source_not_ready(source)
        return request

    async def _model_json(self, request: dict, system: str, payload: dict, template=None, *, validate=None) -> dict:
        """Ask for the plan/patch function; a chosen template can be read first in the same exchange."""
        models = self.services.models
        def prepare_client():
            model = models.get_chat(request["chat_model_id"]) if request.get("chat_model_id") else models.default_chat()
            if model is None:
                raise ValidationError("尚未配置对话模型")
            return model, models.chat_client(model.id)
        model, client = await save_in_pool(prepare_client)
        window = input_window_tokens(client, getattr(self.services.settings, "model_context_window_tokens", 256_000))
        pages = ToolResultPages(SimpleNamespace(sources=[]), owner=request.get('owner_key', ''), run_id=uuid4().hex)
        pages.pasted_file_settings = self.services.settings
        context = DocumentContext(pages)
        planning = system.startswith(PLAN_SYSTEM)
        progress = request.get("_plan_progress") or (lambda _kind, _payload: None)
        function_name = DASHBOARD_STRUCTURE_TOOLS["plan" if planning else "edit"]
        contract = DashboardPlan if planning else EditPatch
        image = None
        if template is not None and self.services.settings.dashboard_template_image and model.id not in self.no_image_models:
            image = template_reader.preview_data_url(template.id)
        payload_view = await asyncio.to_thread(inline_input, pages, "dashboard_planning_input",
                                              json.dumps(payload, ensure_ascii=False), context_window_tokens=window)
        attachments = await asyncio.to_thread(pasted_context, pages, request.get("pasted_blocks", []), window=window)
        messages = [{"role": "user", "content": payload_view + attachments}]
        observations = []

        def observe(kind, fact):
            if kind == "fact.model_request" and fact.get("ended_at"):
                observations.append(ModelObservation.model_validate({key: fact[key] for key in ModelObservation.model_fields if key in fact}).model_dump())

        result = None
        template_read = False
        step = 0
        input_steps = 0
        read_errors = {}
        max_steps = getattr(self.services.settings, "max_steps", 0)
        diagnostics = await start_diagnostics(self.services, request, model, client, operation="plan" if planning else "edit")
        client = diagnostics.client
        recovery = Recovery(progress)

        def check(data):
            def validate_result(value):
                contract.model_validate(value)
                if validate:
                    validate(value, observations)
            return assess(data, validate_result, editing=not planning, allow_whole_parts=not planning)

        def history_calls(calls):
            return [{"id": call.get("id") or f"call-{step}-{index}", "type": "function",
                     "function": {"name": call["function"]["name"], "arguments": call["function"].get("arguments") or "{}"}}
                    for index, call in enumerate(calls)]

        async def ask(name, schema, instruction, feedback, previous):
            nonlocal step, input_steps, image, template_read
            new_step = previous is None
            while True:
                if new_step:
                    step += 1
                    progress("step.start", {"step": step + 1, "reminder": False})
                readers = {"read_tool_result"}
                tools = [{"type": "function", "function": {"name": name, "description": "提交本轮所需结构",
                          "parameters": schema}}, READ_TOOL]
                if template is not None and not template_read:
                    readers.add(template_reader.TOOL_NAME)
                    tools.insert(1, template_reader.TOOL)
                sent = list(messages)
                active_system = system
                if instruction:
                    active_system += f"\n本阶段使用 {name} 的契约提交，并按用户消息中的本阶段要求组织输出。"
                    sent.append({"role": "user", "content": instruction})
                if previous is not None:
                    if not previous.issue or previous.issue.kind != "output_truncated":
                        old = previous.text
                        if previous.calls:
                            old += "\n未执行的工具调用原文：\n" + json.dumps(previous.calls, ensure_ascii=False)
                        sent.append({"role": "assistant", "content": old})
                    sent.append({"role": "user", "content": feedback})
                model_recoveries = 0
                step_budget = StepNoProgressBudget()
                while True:
                    slots, remap, content, deltas = {}, {}, [], []
                    finish, thinking, received = None, False, False
                    attached = image if len(messages) > 1 else None
                    prepared_messages = template_reader.with_preview_images(sent, attached, template.name) if attached else sent
                    try:
                        step_budget.check()
                        dashboard_progress.stage("preparing")
                        bounded, bounded_system = await context.prepare(
                            prepared_messages, active_system, tools, client, context_window_tokens=window)
                        dashboard_progress.stage("model")
                        with step_budget:
                            async with aclosing(client.stream(bounded, tools=tools, system=bounded_system, tool_choice=None)) as chunks:
                                async for chunk in chunks:
                                    received = True
                                    if finish != "length":
                                        finish = getattr(chunk, "finish_reason", None) or finish
                                    if getattr(chunk, "think", "") or getattr(chunk, "text", "") or getattr(chunk, "tool_calls", []):
                                        dashboard_progress.model_content()
                                    if getattr(chunk, "think", ""):
                                        thinking = True
                                        diagnostic = CURRENT_DIAGNOSTIC.get()
                                        if diagnostic is not None:
                                            diagnostic.record["pipeline"]["reasoning_events"] += 1
                                        progress("reasoning.delta", {"text": chunk.think})
                                    if getattr(chunk, "text", ""):
                                        content.append(chunk.text)
                                        deltas.append(("text.delta", {"text": chunk.text}))
                                    deltas.extend(("tool.delta", delta) for delta in
                                                  merge_tool_calls(slots, remap, getattr(chunk, "tool_calls", [])))
                        break
                    except (ChatRequestError, TimeoutError) as exc:
                        if not received and attached and template_reader.rejects_image(exc):
                            log.info("对话模型 %s 不接收图片，模板只给示例数据", model.id)
                            self.no_image_models.add(model.id)
                            image = None
                        elif model_recoveries < MODEL_RETRIES and not step_budget.expired() and await wait_for_model_recovery(
                                exc, model_recoveries + 1, budget=step_budget):
                            model_recoveries += 1
                            progress("step.start", {"step": step + 1, "reminder": False, "retry": True})
                        else:
                            raise
                reply = Reply(text="".join(content), calls=[slots[index] for index in sorted(slots)], deltas=deltas)

                def accept(data):
                    reply.data = data

                reply.issue = response_issue(reply.calls, reply.text, finish, thinking,
                                             function=name, readers=readers, accept=accept)
                if reply.issue is not None or reply.data is not None:
                    return reply

                # Read calls keep their own input budget and never execute after a
                # length stop, or in a response mixed with a final submission.
                input_steps += 1
                if max_steps > 0 and input_steps >= max_steps:
                    raise DashboardOutputError("模型用完了允许的规划或编辑步数，只读取了输入，还没有提交最终结构", "max_steps")
                for kind, delta in reply.deltas:
                    progress(kind, delta)
                history = history_calls(reply.calls)
                messages.append({"role": "assistant", "content": reply.text, "tool_calls": history})
                new_step = True
                dashboard_progress.stage("tool")
                for call in history:
                    reader = call["function"]["name"]
                    args = json.loads(call["function"]["arguments"])
                    progress("tool.call", {"call_id": call["id"], "name": reader, "args": args})
                    if reader == "read_tool_result":
                        try:
                            value = await asyncio.to_thread(pages.read, **args)
                            read_errors.pop(reader, None)
                        except (TypeError, ValueError, LookupError) as exc:
                            reason = "附件读取没有完成：" + format_validation_error(exc, submitted=args)
                            recovery.failed_reads += 1
                            last, count = read_errors.get(reader, (None, 0))
                            count = count + 1 if reason == last else 1
                            read_errors[reader] = reason, count
                            if count > REPEATS_WITHOUT_PROGRESS or recovery.failed_reads >= CORRECTION_LIMIT:
                                recovery.stops.append({"function": reader, "reason": "correction_limit"
                                                       if recovery.failed_reads >= CORRECTION_LIMIT else "no_progress"})
                                raise Unprocessable("模型返回的附件读取参数无效，让模型重交后仍不正确",
                                    code="dashboard_input_read_invalid",
                                    detail={"reason": reason, "model_observations": observations,
                                            "planning_recovery": recovery.facts()}) from None
                            messages.append({"role": "tool", "tool_call_id": call["id"],
                                             "content": reason + "。请按工具要求重新提交参数。"})
                            progress("tool.result", {"call_id": call["id"], "ok": False, "summary": reason})
                            continue
                    else:
                        template_read = True
                        value = template_reader.template_text(template, image=image is not None)
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": value})
                    progress("tool.result", {"call_id": call["id"], "ok": True,
                             "summary": "已读取粘贴内容页面" if reader == "read_tool_result" else "已读取所选模板"})

        def publish(reply, name, *, review=None):
            json_plan = planning and not reply.calls
            for kind, delta in reply.deltas:
                if json_plan and kind == "text.delta":
                    delta = {**delta, "presentation": "dashboard_plan"}
                progress(kind, delta)
            history = history_calls(reply.calls)
            if review is not None:
                messages.append({"role": "assistant", "content": reply.text,
                                 **({"tool_calls": history} if history else {})})
                if not history:
                    messages.append({"role": "user", "content": json.dumps(review, ensure_ascii=False)})
            for call in history:
                progress("tool.call", {"call_id": call["id"], "name": name, "args": reply.data})
                if review is not None:
                    messages.append({"role": "tool", "tool_call_id": call["id"],
                                     "content": json.dumps(review, ensure_ascii=False)})
                progress("tool.result", {"call_id": call["id"], "ok": True,
                         "summary": "已返回规划草案，复核数据依据和展示方案" if review is not None else
                                    "已返回规划结构" if planning else "已返回编辑结构"})

        async def submit():
            reply, accepted, missing = await recovery.run(
                ask, function_name, schema_without(contract, {"unprepared_parts"}), check, switch_on_length=True)
            if reply.issue and reply.issue.kind == "output_truncated":
                truncated, recovered, omissions = await fill_outline(
                    recovery, ask, planning, check, sources=payload.get("source_ids", request.get("source_ids", [])),
                    publish=publish)
                missing.update(omissions)
                if recovered.data is not None and len(recovered.valid) >= len(accepted.valid):
                    missing.update((key, label) for key, label in accepted.parts.values() if key not in recovered.valid)
                    accepted = recovered
                reply = truncated
            return reply, accepted, {key: label for key, label in missing.items() if key not in accepted.valid}

        try:
            with request_fact_scope(observe), request_budget(RequestBudgetPolicy(
                    window, getattr(self.services.settings, "model_output_reserve_tokens", None), enforce_output_cap=False)):
                async with self._capacity():
                    reply, accepted, missing = await submit()
                    if accepted.data is None or (not planning and missing and not accepted.valid):
                        raise reply.issue or DashboardOutputError("模型没有提交可用的区块", "invalid_structure")
                    review = planning_density_facts(template, accepted.data) if planning else None
                    periods = planning_period_facts(accepted.data) if planning else None
                    if periods is not None:
                        review = {**review, "period_coverage": periods} if review is not None else periods
                    evidence = planning_input_facts(accepted.data, payload.get("knowledge", {})) if planning else None
                    if evidence is not None:
                        review = {**(review or {"kind": "template_data_evidence"}), "template_data_evidence": evidence}
                    complete_submission = reply.issue is None and reply.data is accepted.data
                    assembled_with_findings = evidence is not None and reply.issue is None and not accepted.issues
                    reviewed_draft = (review is not None and (complete_submission or assembled_with_findings)
                                      and (max_steps <= 0 or step < max_steps))
                    if reviewed_draft:
                        if complete_submission:
                            publish(reply, function_name, review=review)
                        else:
                            messages.append({"role": "user", "content": json.dumps(
                                {"submitted_plan": accepted.data, "review": review}, ensure_ascii=False)})
                        reviewed, revision, omitted = await submit()
                        if revision.data is not None and not revision.issues:
                            reply, accepted = reviewed, revision
                            missing.update(omitted)
                            reviewed_draft = False
                    if not reviewed_draft and reply.issue is None and reply.data is accepted.data:
                        publish(reply, function_name)
                    result = dict(accepted.data)
                    result.pop("unprepared_parts", None)
                    unresolved = [label for key, label in missing.items() if key not in accepted.valid]
                    if unresolved:
                        result["unprepared_parts"] = list(dict.fromkeys(unresolved))
                    if validate:
                        validate(accepted.data, observations)
        except DashboardOutputError as exc:
            raise Unprocessable(
                output_failure_message(planning, exc.kind, resubmitted=True),
                code="dashboard_plan_invalid" if planning else "dashboard_edit_invalid",
                detail={"reason": exc.reason, "errors": [{"type": exc.kind}], "model_observations": observations,
                        "planning_recovery": recovery.facts()},
            ) from None
        except ContextBudgetError as exc:
            error = exc.public_error()
            raise Unprocessable(error["message"], code=error["code"], detail=error) from None
        except ChatRequestError as exc:
            # Preserve the Q&A boundary's safe classification for all other
            # failures, including a failed compatibility request.
            error = Unavailable(
                model_error_message(exc), code="model_error",
                detail={"model_observations": observations},
            )
            dashboard_progress.failure(error)
            raise error from exc
        finally:
            dashboard_progress.stage("finishing")
            await diagnostics.finish(result is not None, recovery=recovery.facts())
        result["_model_observations"] = observations
        return result

    async def plan(self, request: dict) -> DashboardPlan:
        request = await save_in_pool(self.validate_request, request)
        if not str(request.get("question") or "").strip() and not any(block["text"].strip() or block.get('file_id') for block in request.get("pasted_blocks", [])):
            raise ValidationError("question 不能为空")
        template_id = request.get("template_id")
        try:
            template = get_template(template_id) if template_id else None
        except ValueError:
            raise ValidationError("所选看板模板不存在，请重新选择模板后重试") from None
        progress = request.get("_plan_progress") or (lambda _kind, _payload: None)
        progress("step.start", {"step": 1, "reminder": False})
        progress("tool.call", {"call_id": "dashboard-context", "name": "dashboard_context", "args": {}})
        context = await planning_context(self.services, request)
        knowledge_receipts = context.pop("_knowledge_receipts", [])
        notices = [receipt["notice"] for receipt in knowledge_receipts if receipt.get("notice")]
        progress("tool.result", {"call_id": "dashboard-context", "ok": True,
                 "summary": " ".join(notices) if notices else "已读取数据源与业务规则"})
        payload = {"question": request.get("question", ""), "source_ids": request["source_ids"], "knowledge": context}
        if template:
            payload["template"] = {"id": template.id, "name": template.name,
                                   "approach": template.approach, "structure": template.structure, "theme": template.theme,
                                   "example_range": template.example.data_range.model_dump(),
                                   "blocks": [_template_block(b, template) for b in template.example.blocks]}
        system = PLAN_SYSTEM + template_plan_note(template) if template else PLAN_SYSTEM
        plan = None
        plan_id = uuid4().hex
        def validate_plan(data, observations):
            nonlocal plan
            # Validate server-owned scope and evidence before accepting a model
            # turn, while the same model can still correct its own block fields.
            plan = DashboardPlan.model_validate({**data, "id": plan_id,
                "source_ids": request["source_ids"], "template_id": template_id,
                "knowledge_receipts": knowledge_receipts, "model_observations": observations})
        response = await self._model_json(request, system, payload, template, validate=validate_plan)
        plan.unprepared_parts = response.get("unprepared_parts", [])
        reasons = []
        if template_id:
            reasons.append("已选择模板，请确认需求摘要")
        if len(plan.source_ids) >= 2:
            reasons.append("使用多个数据源，请确认关联与统计定义")
        if any(b.ambiguity for b in plan.blocks):
            reasons.append("存在待确认的统计定义")
        plan.requires_confirmation = bool(reasons)
        plan.confirmation_reasons = reasons
        return plan

    def _check_sources(self, request: dict, snapshot):
        allowed = set(request["source_ids"])
        if not set(snapshot.source_ids) <= allowed:
            raise ValidationError("看板引用了当前未选择的数据源")

    async def _block(self, request: dict, plan: DashboardPlan, block: BlockPlan) -> DashboardBlock:
        emit = request.get("_progress_emit") or (lambda _kind, _payload: None)
        budget = None

        def retry(attempt, label):
            emit("dashboard.progress", {"block_id": block.id, "step": "retrying", "attempt": attempt,
                "max_attempts": MAX_ATTEMPTS, "label": label, "elapsed_seconds": 0,
                "started_at": datetime.now(timezone.utc).isoformat()})

        async def run(current):
            attempt = current["_recovery_attempt"]
            label = current.get("_recovery_label")

            def progress(kind, payload):
                if kind == "dashboard.progress":
                    payload = {**payload, "attempt": attempt, "max_attempts": MAX_ATTEMPTS,
                               **({"label": label} if label else {})}
                emit(kind, payload)

            current = {**current, "_progress_emit": progress, "_await_attempt_cleanup": True}

            async def execute():
                nonlocal budget
                async with AsyncExitStack() as capacity:
                    async def cool_down(delay):
                        await capacity.aclose()
                        await asyncio.sleep(delay)
                        await capacity.enter_async_context(self._capacity())

                    await capacity.enter_async_context(self._capacity())
                    if budget is None:
                        budget = BlockModelBudget(getattr(self.services.settings, "dashboard_block_budget_s", 3600.0))
                    budget.cool_down = cool_down
                    current["_block_model_budget"] = budget
                    dashboard_progress.stage("preparing")
                    if attempt == 1 and request.get("_block_started"):
                        request["_block_started"](block.id)
                    return await generate_block(self.services, current, plan, block)
            try:
                return await dashboard_progress.run_owned(self, current, execute, block_id=block.id)
            except Exception as exc:
                draft = current["_recovery_facts"].get("_valid_caption_draft")
                if isinstance(exc, TimeoutError) and isinstance(draft, DashboardBlock) and draft.status == "ready":
                    return draft
                failed = self._failed_block(block, exc)
                run_id = current["_recovery_facts"].get("run_id")
                return failed.model_copy(update={"run_id": run_id}) if isinstance(run_id, str) and run_id else failed

        return await recover_block(request, run, retry=retry)

    @staticmethod
    def _failed_block(block: BlockPlan, exc: Exception) -> DashboardBlock:
        if isinstance(exc, (TimeoutError, ValueError, ChatRequestError)) and not isinstance(exc, ModelValidationError):
            return block_error(block, exc, "")
        if isinstance(exc, ModelValidationError):
            error = EngineError(format_validation_error(exc), code="dashboard_invalid_structure")
        elif isinstance(exc, EngineError):
            error = exc
        else:
            error = unexpected_engine_error(exc, "dashboards.block")
            error.message += "。" + error.detail["exception_type"] + "，" + error.detail["reason"]
        return block_error(block, error, "")

    async def _generate(self, request: dict, emit):
        started = time.perf_counter()
        request = {**request, "_runtime_observe": lambda kind, payload: emit(kind, payload)
                   if kind in {"dashboard.model", "dashboard.block_usage", "dashboard.knowledge", "dashboard.query",
                               "dashboard.model_wait_budget"} else None,
                   "_block_started": lambda bid: emit("dashboard.block.started", {"block_id": bid}),
                   "_no_image_models": self.no_image_models}
        plan = DashboardPlan.model_validate(request["plan"]) if request.get("plan") else await self.plan(request)
        self._check_sources(request, plan)
        dashboard_progress.stage("generating")
        # Confirmation is enforced even for a client-supplied plan.
        required = bool(plan.template_id or len(plan.source_ids) >= 2 or any(b.ambiguity for b in plan.blocks))
        plan.requires_confirmation = required
        emit("dashboard.plan", {"plan": plan.model_dump(), "elapsed_ms": (time.perf_counter()-started)*1000})
        if required and not request.get("confirmed"):
            emit("dashboard.awaiting_confirmation", {"plan": plan.model_dump()})
            return
        async def one(block):
            try:
                result = await self._block(request, plan, block)
            except Exception as exc:
                result = self._failed_block(block, exc)
            emit("dashboard.block.ready" if result.status == "ready" else "dashboard.block.error",
                 {"block_id": block.id, "block": result.model_dump(), "elapsed_ms": (time.perf_counter()-started)*1000})
            return result
        blocks = await asyncio.gather(*(one(block) for block in plan.blocks))
        dashboard = Dashboard(id=plan.id, title=plan.title, data_range=plan.data_range,
                              source_ids=plan.source_ids, theme=plan.theme, template_id=plan.template_id, blocks=blocks)
        emit("dashboard.complete", {"dashboard": dashboard.model_dump(), "elapsed_ms": (time.perf_counter()-started)*1000})

    async def _edit(self, request: dict, emit):
        request = {**request, "_runtime_observe": lambda kind, payload: emit(kind, payload)
                   if kind in {"dashboard.model", "dashboard.block_usage", "dashboard.knowledge", "dashboard.query"} else None}
        current = Dashboard.model_validate(request["dashboard"])
        self._check_sources(request, current)
        page = request.get("scope", "selected") == "page"
        selected = set(request.get("selected_block_ids") or [])
        known = {b.id for b in current.blocks}
        if not selected <= known or (not page and not selected):
            raise ValidationError("请提供当前看板中需要修改的块 ID")
        editable = known if page else selected
        instruction = str(request.get("instruction") or "").strip()
        if not instruction:
            raise ValidationError("instruction 不能为空")
        patch = None
        prepared = []
        layouts = {}
        additions = []

        def validate_patch(raw, observations):
            nonlocal patch, prepared, layouts, additions
            patch = EditPatch.model_validate(raw).model_dump(exclude_unset=True)
            patch = {key: value for key, value in patch.items() if value is not None
                     and (key not in {"layouts", "add_blocks", "remove_block_ids"} or value)}
            if not page:
                for key in ("title", "theme", "layouts", "add_blocks"):
                    if key in patch:
                        raise _patch_error("选中块编辑不能修改整页或新增块", (key,), patch[key])
            removed = set(patch.get("remove_block_ids") or [])
            for index, bid in enumerate(patch.get("remove_block_ids", [])):
                if bid not in editable:
                    raise _patch_error("不能删除未选中块", ("remove_block_ids", index), bid)
            changes = patch.get("blocks") or []
            counts = Counter(item["id"] for item in changes)
            duplicates = [{"loc": ("blocks", index, "id"), "type": "value_error", "msg": "编辑补丁包含重复块", "input": item["id"]}
                          for index, item in enumerate(changes) if counts[item["id"]] > 1]
            if duplicates:
                raise ValidationError("编辑补丁包含重复块", detail={"submission_issues": duplicates})
            by_id = {block.id: block for block in current.blocks}
            prepared = []
            for index, item in enumerate(changes):
                bid = item["id"]
                if bid not in editable or bid in removed:
                    raise _patch_error("不能修改未选中块或已删除块", ("blocks", index, "id"), bid)
                old = by_id[bid]
                merged, needs_data = self._merge_change(old, item)
                if not set(merged["source_ids"]) <= set(current.source_ids):
                    raise _patch_error("区块数据源必须属于当前看板", ("blocks", index, "source_ids"), merged["source_ids"])
                if not item.get("refresh_data", False) and not needs_data:
                    candidate = _validate_part(DashboardBlock, merged, ("blocks", index))
                    if "intervals" in item:
                        try:
                            validate_intervals(candidate)
                        except ValueError:
                            candidate.advisories.append("声明的区间边界与当前横轴不一致，图中无法标出该区间。")
                else:
                    candidate = _validate_part(BlockPlan, {key: merged[key] for key in BlockPlan.model_fields},
                                               ("blocks", index))
                style = old.style.model_validate(merged["style"])
                prepared.append((bid, old, item, merged, candidate, style))
            layouts = {}
            for bid, layout in (patch.get("layouts") or {}).items():
                if not page or bid not in by_id or bid in removed:
                    raise _patch_error("布局修改引用无效块", ("layouts", bid), layout)
                changed = next((candidate for key, _old, _item, _merged, candidate, _style in prepared if key == bid), by_id[bid])
                previous = changed.layout.model_dump()
                for device, position in layout.items():
                    if position is not None:
                        previous[device] = {**previous[device], **{key: value for key, value in position.items() if value is not None}}
                layouts[bid] = _validate_part(Layout, previous, ("layouts", bid))
            additions = []
            added_ids = Counter(data["id"] for data in patch.get("add_blocks", []))
            for index, data in enumerate(patch.get("add_blocks") or []):
                candidate = BlockPlan.model_validate(data)
                if candidate.id in known or added_ids[candidate.id] > 1:
                    raise _patch_error("新增块 ID 已存在", ("add_blocks", index, "id"), candidate.id)
                if not set(candidate.source_ids) <= set(current.source_ids):
                    raise _patch_error("区块数据源必须属于当前看板", ("add_blocks", index, "source_ids"), candidate.source_ids)
                additions.append(candidate)

        response = await self._model_json(request, EDIT_SYSTEM, {
            "instruction": instruction, "scope": "page" if page else "selected",
            "title": current.title, "theme": current.theme,
            "data_range": current.data_range.model_dump(), "source_ids": current.source_ids,
            "blocks": [b.model_dump(exclude={"data"}) for b in current.blocks if b.id in editable],
        }, validate=validate_patch)
        dashboard_progress.stage("generating")
        for observation in response.get("_model_observations", []):
            emit("dashboard.model", observation)
        result = current.model_copy(deep=True)
        result.version += 1
        if page:
            if "title" in patch:
                result.title = patch["title"]
            if "theme" in patch:
                result.theme = patch["theme"]
        removed = set(patch.get("remove_block_ids") or [])
        by_id = {b.id: b for b in result.blocks}
        changes = patch.get("blocks") or []
        plan = DashboardPlan(id=current.id, title=result.title, business_goal=instruction,
                             chart_approach="在现有看板上修改", data_range=current.data_range,
                             template_id=current.template_id,
                             source_ids=current.source_ids, theme=result.theme,
                             blocks=[BlockPlan.model_validate(b.model_dump(include=set(BlockPlan.model_fields))) for b in current.blocks])
        async def change(prepared_item):
            bid, old, item, merged, candidate, style = prepared_item
            if isinstance(candidate, DashboardBlock):
                updated = candidate
            else:
                updated = await self._block({**request, "question": instruction, "existing_block": old.model_dump(),
                                             "requested_changes": item}, plan, candidate)
                updated.style = style
            return updated
        updated_blocks = await asyncio.gather(*(change(item) for item in prepared))
        for updated in updated_blocks:
            if updated.status != "ready":
                raise EngineError(f"AI 修改未完成，原看板和版本已保留。{updated.error or ''}",
                                  code=updated.error_code or "dashboard_edit_failed")
            by_id[updated.id] = updated
        for bid, layout in layouts.items():
            by_id[bid].layout = layout
        result.blocks = [by_id[b.id] for b in current.blocks if b.id not in removed]
        for block_plan in additions:
            added = await self._block({**request, "question": instruction}, plan, block_plan)
            if added.status != "ready":
                raise EngineError(f"AI 修改未完成，原看板和版本已保留。{added.error or ''}",
                                  code=added.error_code or "dashboard_edit_failed")
            result.blocks.append(added)
            updated_blocks.append(added)
        result = Dashboard.model_validate(result.model_dump())
        changed = {b["id"] for b in changes} | removed | set(patch.get("layouts") or {})
        changed.update(b["id"] for b in patch.get("add_blocks") or [])
        for updated in updated_blocks:
            emit("dashboard.block.ready", {"block_id": updated.id, "block": updated.model_dump()})
        emit("dashboard.complete", {"dashboard": result.model_dump(), "changed_block_ids": sorted(changed),
                                    **({"unprepared_parts": response["unprepared_parts"]}
                                       if response.get("unprepared_parts") else {})})

    @staticmethod
    def _merge_change(old: DashboardBlock, item: dict) -> tuple[dict, bool]:
        """Apply the existing partial edit once, before accepting its model turn."""
        allowed = set(BlockPlan.model_fields) | {"style", "insight", "text"}
        merged = old.model_dump()
        for key, value in item.items():
            if key not in allowed or value is None and key != "ambiguity":
                continue
            if key in {"style", "encoding", "value_handling"}:
                merged[key] = {**merged[key], **value}
                if key == "encoding" and "metrics" in value:
                    old_metrics = {metric.field: metric.model_dump() for metric in old.encoding.metrics}
                    merged[key]["metrics"] = [{**old_metrics.get(metric["field"], {}), **metric} for metric in value["metrics"]]
            elif key == "layout":
                for device, position in value.items():
                    if position is not None:
                        merged[key][device] = {**merged[key][device], **{field: value for field, value in position.items() if value is not None}}
            else:
                merged[key] = value
        needs_data = (merged["metric_definition"] != old.metric_definition or merged["source_ids"] != old.source_ids
                      or merged["value_handling"] != old.value_handling.model_dump())
        encoding = merged["encoding"]
        old_missing_values = {metric.field: metric.missing_value for metric in old.encoding.metrics}
        needs_data = needs_data or any(
            metric.get("missing_value", "null") != old_missing_values.get(metric["field"], "null")
            for metric in encoding.get("metrics", [])
        )
        needs_data = needs_data or encoding.get("order", []) != old.encoding.order
        bound_fields = encoding.get("dimensions", []) + encoding.get("y", []) + [metric["field"] for metric in encoding.get("metrics", [])]
        bound_fields += [encoding.get(key) for key in ("x", "series", "value", "source", "target", "parent") if encoding.get(key)]
        needs_data = needs_data or any(field not in old.data.columns for field in bound_fields)
        needs_data = needs_data or any(item.get(field) is not None for field in ("insight", "text"))
        needs_data = needs_data or merged.get("trend") != (old.trend.model_dump() if old.trend else None)
        return merged, needs_data

    async def _refresh(self, request: dict, emit):
        dashboard = Dashboard.model_validate(request["dashboard"])
        self._check_sources(request, dashboard)
        bid = request["block_id"]
        block = next((b for b in dashboard.blocks if b.id == bid), None)
        if block is None:
            raise ValidationError("看板中不存在这个块")
        for attempt in range(1, MAX_ATTEMPTS + 1):
            async with self._capacity():
                dashboard_progress.stage("preparing")
                refreshed = await refresh_block(self.services, request, block)
            if refreshed.status == "ready" or refreshed.error_code not in {
                "tool_error", "sql_error", "sql_timeout", "source_unreachable", "timeout"
            }:
                break
            if attempt < MAX_ATTEMPTS:
                await asyncio.sleep(retry_backoff(attempt))
        if refreshed.status == "ready":
            issues = [issue for issue in refreshed.advisories
                      if issue not in block.advisories and issue not in refreshed.data_note.unverified]
            if issues:
                planned = BlockPlan.model_validate(block.model_dump(include=set(BlockPlan.model_fields)))
                goal = "按原统计口径刷新看板，处理新结果和显示声明不一致的问题"
                plan = DashboardPlan(id=dashboard.id, title=dashboard.title, business_goal=goal,
                                     chart_approach="刷新原图表", data_range=dashboard.data_range,
                                     source_ids=dashboard.source_ids, template_id=dashboard.template_id,
                                     theme=dashboard.theme, blocks=[planned])
                refreshed = await self._block({**request, "question": goal, "existing_block": block.model_dump(exclude={"data"}),
                                               "requested_changes": {"refresh_findings": issues, "columns": refreshed.data.columns}},
                                              plan, planned)
        if refreshed.status != "ready":
            raise EngineError(f"刷新未完成，仍显示上次的数据和解读。{refreshed.error or ''}",
                              code=refreshed.error_code or "dashboard_refresh_failed")
        result = dashboard.model_copy(deep=True)
        result.version += 1
        result.blocks = [refreshed if b.id == bid else b for b in result.blocks]
        emit("dashboard.block.ready", {"block_id": bid, "block": refreshed.model_dump()})
        emit("dashboard.complete", {"dashboard": result.model_dump(), "changed_block_ids": [bid]})

    async def events(self, operation: str, body: dict) -> AsyncIterator[dict]:
        try:
            request = await save_in_pool(self.validate_request, body)
        except (EngineError, ModelValidationError):
            raise
        except Exception as exc:
            error = unexpected_engine_error(exc, f"/v1/dashboards/{operation}")
            yield {"seq": 1, "type": "dashboard.error", "payload": {"code": error.code, "message": error.message}}
            return
        queue: asyncio.Queue = asyncio.Queue()
        seq = 0
        terminal = False
        def emit(kind, payload):
            nonlocal seq, terminal
            if terminal:
                return
            seq += 1
            event = {"seq": seq, "type": kind, "payload": payload}
            event["at"] = datetime.now(timezone.utc).isoformat()
            queue.put_nowait(event)
            terminal = (kind in {"dashboard.complete", "dashboard.error", "dashboard.awaiting_confirmation"}
                        or operation == "plan" and kind == "dashboard.plan")
        states = set()
        request = {**request, "_progress_emit": emit, "_progress_states": states}
        async def plan(request, emit):
            result = await self.plan({**request, "_plan_progress": emit})
            emit("dashboard.plan", {"plan": result.model_dump()})
        async def produce():
            try:
                async def execute():
                    return await {"plan": plan, "generate": self._generate, "edit": self._edit, "refresh": self._refresh}[operation](request, emit)
                await dashboard_progress.run_owned(self, request, execute,
                    block_id=request.get("block_id") if operation == "refresh" else None)
            except Exception as exc:
                if isinstance(exc, ModelValidationError):
                    emit("dashboard.error", {"code": "dashboard_invalid_structure", "message": "看板字段不符合契约",
                         "detail": {"reason": format_validation_error(exc)},
                         "fields": [{"field": ".".join(map(str, error["loc"])), "type": error["type"], "message": error["msg"]}
                                    for error in exc.errors(include_input=False, include_context=False, include_url=False)]})
                    return
                if isinstance(exc, TimeoutError):
                    emit("dashboard.error", {"code": "dashboard_timeout", "message": str(exc)})
                    return
                if isinstance(exc, EngineError):
                    for observation in exc.detail.get("model_observations", []):
                        emit("dashboard.model", observation)
                    error = exc
                else:
                    error = unexpected_engine_error(exc, f"/v1/dashboards/{operation}")
                detail = error.detail.get("reason")
                emit("dashboard.error", {"code": error.code, "message": str(error),
                     **({"detail": {"reason": detail}} if isinstance(detail, str) and detail else {})})
            finally:
                queue.put_nowait(None)
        task = asyncio.create_task(produce())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        try:
            heartbeat = min(10.0, float(getattr(self.services.settings, "dashboard_event_idle_timeout_s", 45.0)) / 3)
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=heartbeat)
                except TimeoutError:
                    for state in tuple(states):
                        emit("dashboard.progress", state.payload())
                    continue
                if event is None:
                    return
                yield event
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def stop(self):
        if hasattr(self, "operations"):
            await self.operations.stop()
        if self.tasks:
            await asyncio.gather(*list(self.tasks), return_exceptions=True)


def dashboard_service(services) -> DashboardService:
    current = getattr(services, "dashboard_service", None)
    if current is None:
        current = DashboardService(services)
        services.dashboard_service = current
    return current
