"""Model-directed recovery for dashboard plan and edit submissions."""
from collections import Counter
from dataclasses import dataclass, field
import json

from pydantic import Field, ValidationError as ModelValidationError, model_validator

from ..errors import ValidationError
from ..llm.validation_feedback import format_issues
from .models import (BlockChange, BlockPlan, BlockType, Contract, DashboardPlanHeader,
                     EditPatch, Layout, LayoutChange, duplicate_block_issues)
from .output import DashboardOutputError

# Shared across the full draft, skeleton, details and optional density review.
# First-try successes do not spend the correction budget.
CORRECTION_LIMIT = 24
REPEATS_WITHOUT_PROGRESS = 2


def schema_without(contract, excluded):
    schema = contract.model_json_schema()
    for key in excluded:
        schema["properties"].pop(key, None)
    if "required" in schema:
        schema["required"] = [key for key in schema["required"] if key not in excluded]
    return schema


class PlanBlockOutline(Contract):
    id: str = Field(min_length=1)
    type: BlockType
    title: str
    layout: Layout


class EditBlockOutline(Contract):
    id: str
    type: BlockType | None = None
    title: str | None = None
    layout: LayoutChange | None = None


class PlanOutline(DashboardPlanHeader):
    blocks: list[PlanBlockOutline] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_outline_ids(self):
        issues = duplicate_block_issues(self.blocks)
        if issues:
            raise ModelValidationError.from_exception_data("PlanOutline", issues)
        return self


class EditOutline(EditPatch):
    blocks: list[EditBlockOutline] = Field(default_factory=list)
    add_blocks: list[PlanBlockOutline] = Field(default_factory=list)


@dataclass
class Reply:
    data: dict | None = None
    issue: DashboardOutputError | None = None
    text: str = ""
    calls: list = field(default_factory=list)
    deltas: list = field(default_factory=list)


def _items(data):
    """Map independently applicable parts to their real paths and user-facing names."""
    parts = {}
    for name in ("blocks", "add_blocks", "remove_block_ids"):
        values = data.get(name)
        if not isinstance(values, list):
            if name in data:
                parts[name,] = ((name,), {"blocks": "区块列表", "add_blocks": "新增区块", "remove_block_ids": "删除区块"}[name])
            continue
        for index, value in enumerate(values):
            identity = value.get("id") if isinstance(value, dict) else value if name == "remove_block_ids" else None
            title = value.get("title") if isinstance(value, dict) else None
            identity = identity if isinstance(identity, str) and identity else None
            parts[name, index] = ((name, identity) if identity else (name, index),
                                  title if isinstance(title, str) and title else identity or f"第 {index + 1} 个区块")
    if isinstance(data.get("layouts"), dict):
        parts.update({("layouts", key): (("layouts", key), f"{key} 的布局") for key in data["layouts"]})
    else:
        if "layouts" in data:
            parts["layouts",] = (("layouts",), "布局")
    for key, label in (("title", "看板标题"), ("theme", "看板主题")):
        if data.get(key) is not None:
            parts[key,] = ((key,), label)
    return parts


def _without(data, excluded):
    result = dict(data)
    for path in excluded:
        if len(path) == 1:
            result.pop(path[0], None)
    for key in ("blocks", "add_blocks", "remove_block_ids"):
        if isinstance(result.get(key), list):
            result[key] = [item for index, item in enumerate(result[key]) if (key, index) not in excluded]
    if isinstance(result.get("layouts"), dict):
        result["layouts"] = {bid: item for bid, item in result["layouts"].items() if ("layouts", bid) not in excluded}
    return result


def _issues(exc):
    if isinstance(exc, ModelValidationError):
        return exc.errors(include_url=False)
    if isinstance(exc, ValidationError):
        return exc.detail.get("submission_issues") or [{"loc": (), "type": "value_error", "msg": exc.message}]
    return [{"loc": (), "type": "value_error", "msg": str(exc)}]


@dataclass
class Assessment:
    data: dict | None
    issues: list = field(default_factory=list)
    valid: set = field(default_factory=set)
    parts: dict = field(default_factory=dict)

    @property
    def signature(self):
        def signature(issue):
            path = tuple(issue["loc"])
            part = self.parts.get(path[:2])
            if part:
                path = (*part[0], *path[2:])
            return path, issue["type"], issue.get("msg") if issue["type"] == "value_error" else None
        return frozenset(signature(issue) for issue in self.issues)


def assess(data, validate, *, editing=False, allow_whole_parts=False):
    """Try the complete submission, then validate the untouched usable subset."""
    parts = _items(data)
    if not editing:
        parts.pop(("title",), None)
        parts.pop(("theme",), None)
    try:
        validate(data)
        return Assessment(data, valid={item[0] for item in parts.values()}, parts=parts)
    except (ModelValidationError, ValidationError, ValueError) as error:
        issues = _issues(error)

    candidate, remaining = data, parts
    all_issues = list(issues)
    while remaining:
        excluded = set()
        for issue in issues:
            path = tuple(issue["loc"])
            match = next((key for key in (path[:2], path[:1]) if key in remaining), None)
            if match is not None:
                excluded.add(match)
            elif allow_whole_parts and len(path) == 1:
                excluded.update(key for key in remaining if key[0] == path[0])
        if not excluded:
            break
        candidate = _without(candidate, excluded)
        # Reindex the paths after omissions, keeping the original identities.
        remaining = {path: item for path, item in remaining.items() if path not in excluded}
        reindexed = {}
        offsets = Counter()
        for path, item in remaining.items():
            if isinstance(path[-1], int):
                name = path[0]
                reindexed[name, offsets[name]] = item
                offsets[name] += 1
            else:
                reindexed[path] = item
        remaining = reindexed
        try:
            validate(candidate)
            if remaining:
                return Assessment(candidate, all_issues, {item[0] for item in remaining.values()}, parts)
            break
        except (ModelValidationError, ValidationError, ValueError) as error:
            issues = _issues(error)
            # Report the original path, even after an earlier block was excluded.
            original_paths = {item[0]: path for path, item in parts.items()}
            for issue in issues:
                loc = tuple(issue["loc"])
                part = remaining.get(loc[:2])
                issue = {**issue, "loc": (*original_paths[part[0]], *loc[2:])} if part else issue
                if not any((issue["loc"], issue["type"], issue.get("msg"))
                           == (old["loc"], old["type"], old.get("msg")) for old in all_issues):
                    all_issues.append(issue)
    return Assessment(None, all_issues, parts=parts)


@dataclass
class Recovery:
    observe: object
    turns: int = 0
    corrections: int = 0
    failed_reads: int = 0
    stops: list = field(default_factory=list)

    def facts(self):
        return {"correction_limit": CORRECTION_LIMIT, "repeat_limit": REPEATS_WITHOUT_PROGRESS,
                "submissions": self.turns, "invalid_submissions": self.corrections,
                "failed_input_reads": self.failed_reads, "stops": self.stops}

    async def run(self, ask, name, schema, check, *, instruction="", switch_on_length=False):
        previous = None
        feedback = ""
        signature, repeated, best = None, 0, Assessment(None)
        inventory = {}
        while self.corrections < CORRECTION_LIMIT:
            reply = await ask(name, schema, instruction, feedback, previous)
            self.turns += 1
            trial = check(reply.data) if reply.issue is None else Assessment(None)
            inventory.update(trial.parts.values())
            if reply.issue is None and not trial.issues:
                return reply, trial, {key: label for key, label in inventory.items() if key not in trial.valid}
            if trial.data is not None and len(trial.valid) >= len(best.valid):
                best = trial
            self.corrections += 1
            issue = reply.issue or DashboardOutputError(
                "模型提交的字段有误：" + format_issues(trial.issues, max_errors=len(trial.issues), max_value_chars=8),
                "invalid_structure")
            if switch_on_length and issue.kind == "output_truncated":
                self.stops.append({"function": name, "reason": "output_truncated"})
                return reply, best, {key: label for key, label in inventory.items() if key not in best.valid}
            current = (issue.kind, trial.signature if trial.issues else issue.reason)
            previous_signature, previous_valid = signature or (None, 0)
            repeated = repeated + 1 if current == previous_signature and len(trial.valid) <= previous_valid else 0
            signature = current, len(trial.valid)
            if repeated >= REPEATS_WITHOUT_PROGRESS or self.corrections >= CORRECTION_LIMIT:
                reason = "correction_limit" if self.corrections >= CORRECTION_LIMIT else "no_progress"
                self.stops.append({"function": name, "reason": reason})
                reply.issue = issue
                return reply, best, {key: label for key, label in inventory.items() if key not in best.valid}
            self.observe("warning", {"code": "dashboard_output_resubmitting",
                         "message": issue.reason + "，正在请同一模型重新提交。", "retry": self.corrections})
            targets = "、".join(dict.fromkeys(label for key, label in inventory.items() if key not in trial.valid))
            feedback = (f"系统反馈：{issue.reason}。请修正这些字段并完整提交 {name}，保留已正确的区块。"
                        "请提交完整 JSON 对象，不要接续上一次被截断的片段。")
            if targets:
                feedback += f" 仍需处理：{targets}。"
            previous = reply
        self.stops.append({"function": name, "reason": "correction_limit"})
        return Reply(issue=DashboardOutputError("已达到规划修正安全上限", "correction_limit")), best, {}


DASHBOARD_STRUCTURE_TOOLS = {
    "plan": "dashboard_plan",
    "edit": "dashboard_edit_patch",
    "plan_outline": "dashboard_plan_skeleton",
    "edit_outline": "dashboard_edit_skeleton",
    "edit_block": "dashboard_edit_block",
    "plan_block": "dashboard_plan_block",
    "add_block": "dashboard_edit_add_block",
}


async def fill_outline(recovery, ask, planning, check, *, sources, publish):
    outline_name = DASHBOARD_STRUCTURE_TOOLS["plan_outline" if planning else "edit_outline"]
    contract = PlanOutline if planning else EditOutline
    server_fields = {"id", "source_ids", "template_id", "model_observations", "knowledge_receipts",
                     "requires_confirmation", "confirmation_reasons", "unprepared_parts"} if planning else set()

    def check_outline(data):
        def validate(value):
            if planning:
                value = {**value, "id": "skeleton", "source_ids": sources}
            contract.model_validate(value)
        return assess(data, validate, editing=not planning, allow_whole_parts=not planning)

    instruction = ("上一次输出因长度上限截断。先提交简洁骨架。"
                   "列出所有计划区块的 ID、类型、标题、布局。"
                   "同时简要填写看板标题、业务目标、图表方案及需要保留的统计范围。"
                   if planning else
                   "上一次输出因长度上限截断。先提交简洁编辑骨架。"
                   "保留计划修改、添加、删除或移动的区块 ID，填写计划修改的标题、类型、布局，以及需要修改的看板标题或主题。")
    reply, skeleton, missing = await recovery.run(ask, outline_name, schema_without(contract, server_fields),
                                                  check_outline, instruction=instruction)
    if skeleton.data is None:
        return reply, Assessment(None), missing
    if reply.issue is None and reply.data is skeleton.data:
        publish(reply, outline_name)

    draft = dict(skeleton.data)
    if planning:
        draft.update(id="skeleton", source_ids=sources)
    header = {key: value for key, value in skeleton.data.items() if key not in {"blocks", "add_blocks"}}
    context = json.dumps(header, ensure_ascii=False)
    for section in ("blocks",) if planning else ("blocks", "add_blocks"):
        draft[section] = []
        for block in skeleton.data.get(section, []):
            existing = section == "blocks" and not planning
            detail_contract = BlockChange if existing else BlockPlan
            detail_name = DASHBOARD_STRUCTURE_TOOLS["edit_block" if existing else "plan_block" if planning else "add_block"]
            # The model owns every value, including the identity, from its outline.
            reserved = {"id", "type", "title", "layout"}
            outline = {key: value for key, value in block.items() if value is not None}

            def check_detail(data):
                overlap = reserved & data.keys()
                if overlap:
                    return Assessment(None, [{"loc": (key,), "type": "extra_forbidden", "input": data[key]}
                                             for key in sorted(overlap)])
                combined = {**outline, **data}
                candidate = ({**draft, "blocks": [combined]} if planning else {section: [combined]})
                result = check(candidate)
                return Assessment(combined if result.data is not None and not result.issues else None, result.issues)

            target = json.dumps(outline, ensure_ascii=False)
            instruction = (f"看板整体信息：{context}。本轮只补全骨架中区块 {target} 的其余字段，"
                           "使用本轮工具给出的 Schema。骨架里的 ID、类型、标题、布局会原样合并，请勿在本轮重复。")
            last, detail, _ = await recovery.run(ask, detail_name, schema_without(detail_contract, reserved),
                                                 check_detail, instruction=instruction)
            if detail.data is not None:
                draft[section].append(detail.data)
                publish(last, detail_name)
            else:
                missing[section, outline["id"]] = outline.get("title") or outline["id"]
                reply = last
    assembled = check(draft)
    missing.update((key, label) for key, label in assembled.parts.values() if key not in assembled.valid)
    if assembled.data is None and assembled.issues and reply.issue is None:
        reply.issue = DashboardOutputError(format_issues(assembled.issues, max_value_chars=8), "invalid_structure")
    if not planning and missing and not assembled.valid:
        assembled.data = None
    return Reply(issue=reply.issue), assembled, missing
