"""用户自己的知识：问答页保存的规则（知识库里的 RuleEntity）、规则草稿与 skill 总结。

账号与权限在 web：它按账号算出 owner_key，只把这个人能用的数据源传进来。
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel

from ..assist.knowledge import draft_description, draft_rule, learn_corrections, summarize_skills
from ..concurrency.pools import run_in_pool
from ..knowledge.safety import check_text_references, scan_existing
from ..knowledge.user_rules import _require_owner
from ..llm.waits import aux_total_s, request_class, request_deadline
from .deps import Auth, Services, services

router = APIRouter(prefix="/v1", dependencies=[Auth])


class SafetyIn(BaseModel):
    table_policies: dict[str, Any] | None = None
    safety_resolution: Literal["replace", "keep_both", "cancel"] | None = None
    applicability: dict[str, str] | None = None
    chat_model_id: str | None = None


class RuleIn(SafetyIn):
    origin: Literal["auto", "confirmed", "hand"] = "hand"
    owner_key: str
    source_ids: list[str]
    desc: str
    triggers: list[str] = []
    all_sources: bool = False
    #: 草稿给的英文短名；没有就请模型起一个
    name: str | None = None
    chat_model_id: str | None = None


class RuleUpdateIn(SafetyIn):
    origin: Literal["auto", "confirmed", "hand"] | None = None
    owner_key: str
    source_ids: list[str]
    #: 这条规则可能在的全部数据源：不在 source_ids 里的副本会被删掉
    candidate_ids: list[str] = []
    desc: str
    triggers: list[str] = []
    all_sources: bool = False


class SyncIn(BaseModel):
    owner_key: str
    source_ids: list[str]


class DraftIn(BaseModel):
    turns: list[dict[str, Any]]
    focus: int
    note: str = ""
    chat_model_id: str | None = None


class SkillsIn(BaseModel):
    items: list[dict[str, Any]]
    chat_model_id: str | None = None


class LearnTurnIn(BaseModel):
    role: Literal["user", "assistant"]
    text: str
    sql: str | None = None


class LearnConversationIn(BaseModel):
    id: str
    source_id: str
    title: str = ""
    turns: list[LearnTurnIn]


class LearnRejectionIn(BaseModel):
    kind: Literal["rule", "description"]
    source_id: str
    target: str | None = None
    text: str
    evidence: str | None = None
    created_at: str


class LearnIn(BaseModel):
    # Missing keys use the same 400 validation_error as malformed rule owners.
    owner_key: str = ""
    chat_model_id: str | None = None
    conversations: list[LearnConversationIn]
    rejections: list[LearnRejectionIn] = []


class DescriptionIn(SafetyIn):
    # Trusted bridge rebuild catch-up already resolved applicability. This flag
    # is intentionally limited to descriptions and keeps that path zero-LLM.
    skip_safety: bool = False
    origin: Literal["auto", "confirmed", "hand"] | None = None
    owner_key: str
    source_id: str
    kind: str
    table: str
    column: str | None = None
    desc: str


class DescriptionDraftIn(BaseModel):
    kind: str
    table: str
    column: str | None = None
    current: str
    instruction: str
    chat_model_id: str | None = None


class PublicDescriptionIn(SafetyIn):
    operation_id: str
    target: dict[str, Any]
    field: Literal["description"] = "description"
    operation: Literal["set", "reset", "restore", "disable"]
    value: str | None = None
    restore_revision: int | None = None
    expected_active_version: int
    expected_source_revision: int
    expected_field_revision: int
    actor: str
    reason: str = ""


class PublicRuleIn(SafetyIn):
    operation_id: str
    title: str
    operation: Literal["create", "update", "delete"]
    value: dict[str, Any] | None = None
    expected_active_version: int
    expected_source_revision: int
    actor: str
    reason: str = ""


def _ids(value: str) -> list[str]:
    return [item for item in (part.strip() for part in value.split(",")) if item]


def _safety(body: SafetyIn) -> dict:
    return {key: getattr(body, key) for key in ("safety_resolution", "applicability", "chat_model_id", "table_policies")}


class CheckIn(BaseModel):
    table_policies: dict[str, Any] | None = None
    owner_key: str
    source_ids: list[str]
    chat_model_id: str | None = None


class OriginBackfillIn(BaseModel):
    entries: list[dict[str, Any]]


class ReferencesIn(BaseModel):
    source_ids: list[str]
    texts: list[str]


@router.post("/user-knowledge/references/check")
async def check_references(body: ReferencesIn, svc: Services = Depends(services)) -> dict:
    return await asyncio.to_thread(check_text_references, svc.user_rules, body.source_ids, body.texts)


@router.post("/user-knowledge/check")
async def check_user_knowledge(body: CheckIn, svc: Services = Depends(services)) -> dict:
    return await asyncio.to_thread(scan_existing, svc.user_rules, _require_owner(body.owner_key), body.source_ids,
                                   chat_model_id=body.chat_model_id, table_policies=body.table_policies)


@router.post("/sources/{source_id}/public-knowledge/check")
async def check_public_knowledge(source_id: str, svc: Services = Depends(services)) -> dict:
    return await asyncio.to_thread(scan_existing, svc.user_rules, None, [source_id])


@router.post("/knowledge/user-rules/backfill-origin")
async def backfill_rule_origins(body: OriginBackfillIn, svc: Services = Depends(services)) -> dict:
    return await asyncio.to_thread(svc.user_rules.backfill_origins, body.entries)


@router.get("/user-rules")
def list_user_rules(owner_key: str, source_ids: str = Query(""), svc: Services = Depends(services)) -> list[dict]:
    return svc.user_rules.list(owner_key, _ids(source_ids))


@router.get("/user-knowledge")
def list_user_knowledge(owner_key: str, source_ids: str = Query(""), svc: Services = Depends(services)) -> dict:
    return svc.user_rules.list_knowledge(owner_key, _ids(source_ids))


@router.get("/sources/{source_id}/user-knowledge")
def list_source_user_knowledge(source_id: str, owner_key: str, svc: Services = Depends(services)) -> dict:
    return svc.user_rules.list_knowledge(owner_key, [source_id], include_system=True, strict=True)


@router.get("/sources/{source_id}/user-rules")
def list_source_user_rules(source_id: str, svc: Services = Depends(services)) -> list[dict]:
    return svc.user_rules.list_source(source_id)


@router.get("/sources/{source_id}/system-rules")
def list_source_system_rules(source_id: str, svc: Services = Depends(services)) -> list[dict]:
    return svc.user_rules.list_system(source_id)


@router.get("/sources/{source_id}/public-rules")
def list_public_rules(source_id: str, svc: Services = Depends(services)) -> dict:
    return svc.jobs.public_knowledge.rules(source_id)


@router.post("/sources/{source_id}/public-rules/changes", status_code=202)
def change_public_rule(source_id: str, body: PublicRuleIn, svc: Services = Depends(services)) -> dict:
    return svc.jobs.public_knowledge.submit_rule(source_id, body.model_dump())


@router.post("/user-rules", status_code=201)
async def create_user_rule(body: RuleIn, svc: Services = Depends(services)) -> dict:
    name = body.name or await svc.user_rules.name(body.desc, body.chat_model_id)
    # The deadline follows the thread; do not abandon a write thread on an outer
    # asyncio timeout and let it save after the browser has already retried.
    with request_deadline(aux_total_s()):
        return await run_in_pool("saves", svc.user_rules.save, body.owner_key, body.source_ids, body.desc, body.triggers,
                                       all_sources=body.all_sources, base=name, origin=body.origin, **_safety(body))


@router.put("/user-rules/{title}")
async def update_user_rule(title: str, body: RuleUpdateIn, svc: Services = Depends(services)) -> dict:
    with request_deadline(aux_total_s()):
        return await run_in_pool("saves", svc.user_rules.update, body.owner_key, title, body.source_ids, body.desc, body.triggers,
                                       all_sources=body.all_sources, candidate_ids=body.candidate_ids, origin=body.origin, **_safety(body))


@router.delete("/user-rules/{title}")
async def delete_user_rule(title: str, owner_key: str, source_ids: str = Query(""), svc: Services = Depends(services)) -> dict:
    return await asyncio.to_thread(svc.user_rules.delete, owner_key, title, _ids(source_ids))


@router.post("/user-rules/sync")
async def sync_user_rules(body: SyncIn, svc: Services = Depends(services)) -> dict:
    return await asyncio.to_thread(svc.user_rules.sync, body.owner_key, body.source_ids)


@router.post("/user-rules/draft")
async def draft_user_rule(body: DraftIn, svc: Services = Depends(services)) -> dict:
    return await draft_rule(svc.models, turns=body.turns, focus=body.focus, note=body.note, chat_model_id=body.chat_model_id)


@router.post("/skills/summarize")
async def summarize(body: SkillsIn, svc: Services = Depends(services)) -> dict:
    return await summarize_skills(svc.models, body.items, chat_model_id=body.chat_model_id)


@router.post("/user-knowledge/learn")
async def learn_user_knowledge(body: LearnIn, svc: Services = Depends(services)) -> dict:
    with request_class("background"):
        return await learn_corrections(svc.models, svc.user_rules, body.owner_key,
                                       [conversation.model_dump() for conversation in body.conversations], body.chat_model_id,
                                       rejections=[rejection.model_dump() for rejection in body.rejections])


@router.get("/user-descriptions")
def list_user_descriptions(owner_key: str, source_ids: str = Query(""), svc: Services = Depends(services)) -> list[dict]:
    return svc.user_rules.list_descriptions(owner_key, _ids(source_ids))


@router.get("/sources/{source_id}/user-descriptions")
def list_source_user_descriptions(source_id: str, svc: Services = Depends(services)) -> list[dict]:
    return svc.user_rules.list_source_descriptions(source_id)


@router.put("/user-descriptions")
async def save_user_description(body: DescriptionIn, svc: Services = Depends(services)) -> dict:
    safety = _safety(body)
    return await asyncio.to_thread(svc.user_rules.save_description, body.owner_key, body.source_id, body.kind, body.table, body.column, body.desc,
                                   origin=body.origin, skip_safety=body.skip_safety, **safety)


@router.delete("/user-descriptions")
async def delete_user_description(owner_key: str, source_id: str, kind: str, table: str, column: str | None = None,
                                  svc: Services = Depends(services)) -> dict:
    return await asyncio.to_thread(svc.user_rules.delete_description, owner_key, source_id, kind, table, column)


@router.post("/user-descriptions/draft")
async def draft_user_description(body: DescriptionDraftIn, svc: Services = Depends(services)) -> dict:
    return await draft_description(svc.models, kind=body.kind, table=body.table, column=body.column, current=body.current,
                                   instruction=body.instruction, chat_model_id=body.chat_model_id)


@router.get("/sources/{source_id}/public-knowledge")
def public_description(source_id: str, kind: str, table: str, column: str | None = None, svc: Services = Depends(services)) -> dict:
    return svc.jobs.public_knowledge.read(source_id, {"kind": kind, "table": table, "column": column})


@router.get("/sources/{source_id}/public-knowledge/history")
def public_history(source_id: str, kind: str, table: str, column: str | None = None, limit: int = 50, offset: int = 0,
                   svc: Services = Depends(services)) -> list[dict]:
    return svc.jobs.public_knowledge.history(source_id, {"kind": kind, "table": table, "column": column}, limit, offset)


@router.post("/sources/{source_id}/public-knowledge/changes", status_code=202)
async def change_public_description(source_id: str, body: PublicDescriptionIn, svc: Services = Depends(services)) -> dict:
    return await asyncio.to_thread(svc.jobs.public_knowledge.submit, source_id, body.model_dump(exclude_none=True))


@router.get("/sources/{source_id}/public-knowledge/changes/{operation_id}")
def public_change(source_id: str, operation_id: str, svc: Services = Depends(services)) -> dict:
    return svc.jobs.public_knowledge.operation(source_id, operation_id)


@router.get("/sources/{source_id}/public-knowledge/changes/{operation_id}/archive")
def public_archive(source_id: str, operation_id: str, svc: Services = Depends(services)) -> dict:
    return svc.jobs.public_knowledge.archive(source_id, operation_id)
