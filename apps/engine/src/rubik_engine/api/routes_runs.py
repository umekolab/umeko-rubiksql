"""提问：创建 / 续跑、查询、事件流、取消、结果帧。"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from ..concurrency.pools import finish_pool_task, run_in_pool
from ..errors import Conflict, ValidationError
from .deps import Auth, Services, services
from .sse import sse_response

router = APIRouter(prefix="/v1", dependencies=[Auth])


@router.post('/pasted-attachments/{owner}', status_code=201)
async def begin_pasted_file(owner: str, request: Request, svc: Services = Depends(services)):
    from ..documents.pasted_files import pasted_file_store
    body = await request.json()
    files = body.get('files', [])
    if len(files) != 1 or files[0].get('name') != 'pasted.txt':
        raise ValidationError('每次只能上传一个粘贴文本文件')
    return await run_in_pool('saves', pasted_file_store(svc.settings, owner).begin, 'documents', files)


@router.put('/pasted-attachments/{owner}/{identity}')
async def append_pasted_file(owner: str, identity: str, request: Request, offset: int = Query(ge=0), svc: Services = Depends(services)):
    from ..catalog.uploads import CHUNK_MAX_BYTES
    from ..documents.pasted_files import pasted_file_store
    content = bytearray()
    async for part in request.stream():
        content.extend(part)
        if len(content) > CHUNK_MAX_BYTES:
            raise ValidationError('粘贴文件分块超过大小限制')
    return await run_in_pool('saves', pasted_file_store(svc.settings, owner).append, identity, 'pasted.txt', offset, bytes(content))


@router.post('/pasted-attachments/{owner}/{identity}/finish', status_code=201)
async def finish_pasted_file(owner: str, identity: str, svc: Services = Depends(services)):
    from ..documents.pasted_files import pasted_file_store
    return await run_in_pool('saves', pasted_file_store(svc.settings, owner).finish, identity)


@router.get('/pasted-attachments/{owner}/{identity}')
def read_pasted_file(owner: str, identity: str, svc: Services = Depends(services)):
    from ..documents.pasted_files import pasted_file_path
    return FileResponse(pasted_file_path(svc.settings, owner, identity), media_type='text/plain; charset=utf-8', filename='pasted.txt')


class RunIn(BaseModel):
    project_id: str | None = None
    source_ids: Any = "all"
    #: Host-authenticated callers may explicitly reference queryable sources
    #: outside the session project.  The run still belongs to ``project_id``.
    allow_cross_project_sources: bool = False
    chat_model_id: str | None = None
    question: str | None = None
    pasted_blocks: list[dict[str, str]] = []
    history: list[dict[str, Any]] = []
    client_ref: str | None = None
    request_key: str | None = Field(default=None, min_length=1, max_length=200)
    #: Trusted web-server conversation identity and its preceding native runs.
    conversation_key: str | None = None
    previous_run_ids: list[str] = []
    resume_run_id: str | None = None
    restart_interrupted: bool = False
    answer: dict[str, Any] | None = None
    #: web 按用户权限算出的表策略 {source_id: {mode: all, deny[]} | {mode: listed, allow[]}}；缺省 = 全部表
    table_policy: dict[str, Any] | None = None
    #: Trusted web-server document collection policy, scoped by source ID.
    collection_policy: dict[str, Any] | None = None
    #: 回答后是否让模型给追问 / 主结果是否让模型给图表提示；缺省 True（web 按问答体验配置解析后传入）
    followups: bool | None = None
    chart: bool | None = None
    #: 提问人的规则归属键（web 由账号算出）：只有这个人保存的规则参与这次检索
    owner_key: str | None = None
    #: 回答里能不能带规则草稿（用户说「记住……」时）；访客经分享链接提问时 web 传 false：用主用户的规则答题，但不能替他存规则
    rule_proposals: bool | None = None
    diagnostics: Any = False
    # Explicit execution mode.  ``None`` keeps the pre-0.4 table behaviour.
    mode: Literal["tables", "documents", "mixed"] | None = None
    document_bindings: list[dict[str, Any]] = Field(default_factory=list)
    run_rules: list[dict[str, Any]] = Field(default_factory=list)
    run_descriptions: list[dict[str, Any]] = Field(default_factory=list)
    description_revisions: dict[str, Any] = Field(default_factory=dict)
    run_synonyms: list[dict[str, Any]] = Field(default_factory=list)
    run_examples: list[dict[str, Any]] = Field(default_factory=list)
    synonym_revisions: dict[str, Any] = Field(default_factory=dict)
    example_revisions: dict[str, Any] = Field(default_factory=dict)
    session_key: str | None = None


class DiagnosisExplainIn(BaseModel):
    question: str
    scope: dict[str, Any]
    conversation_id: str | None = None
    request_id: str | None = None
    background: bool = True


class DiagnosisKnowledgeCheckIn(BaseModel):
    scope: dict[str, Any]
    personal_items: list[dict[str, Any]]


@router.post("/runs", status_code=202)
def create_run(body: RunIn, svc: Services = Depends(services)) -> dict:
    return svc.runs.create(body.model_dump(exclude_unset=True))


@router.get("/runs/{run_id}")
def get_run(run_id: str, svc: Services = Depends(services)) -> dict:
    return svc.runs.get(run_id)


@router.get("/runs/{run_id}/number-provenance")
async def run_number_provenance(run_id: str, svc: Services = Depends(services)) -> dict:
    return await svc.runs.number_provenance(run_id)


@router.get("/runs/{run_id}/reasoning-chain")
async def run_reasoning_chain(run_id: str, table_policy: str | None = None, svc: Services = Depends(services)) -> dict:
    try:
        policy = json.loads(table_policy) if table_policy is not None else None
    except json.JSONDecodeError as exc:
        raise ValidationError("table_policy 必须是有效的 JSON 对象") from exc
    if policy is not None and not isinstance(policy, dict):
        raise ValidationError("table_policy 必须是有效的 JSON 对象")
    return await svc.runs.reasoning_chain(run_id, table_policy=policy)


@router.get("/runs/{run_id}/diagnosis")
def run_diagnosis(run_id: str, summary: bool = False, svc: Services = Depends(services)) -> dict:
    return svc.runs.diagnosis_summary(run_id) if summary else svc.runs.diagnosis(run_id)


@router.post("/runs/{run_id}/diagnosis/explain")
async def explain_diagnosis(run_id: str, body: DiagnosisExplainIn, svc: Services = Depends(services)) -> dict:
    from ..runs.diagnosis_explanation import explain
    return await explain(svc.runs, run_id, body.model_dump())


@router.post("/runs/{run_id}/diagnosis/knowledge-check")
async def check_diagnosis_knowledge(run_id: str, body: DiagnosisKnowledgeCheckIn, svc: Services = Depends(services)) -> dict:
    from ..runs.diagnosis_knowledge_check import check
    return await check(svc, run_id, body.model_dump())


@router.get("/runs/{run_id}/diagnosis/explain/{conversation_id}")
def diagnosis_progress(run_id: str, conversation_id: str, scope: str, svc: Services = Depends(services)) -> dict:
    from ..diagnosis_agent import progress
    return progress(svc.runs, conversation_id, run_id, json.loads(scope))


@router.get("/runs/{run_id}/diagnosis/explain/{conversation_id}/records/{record_id}")
def diagnosis_record(run_id: str, conversation_id: str, record_id: str, scope: str, offset: int = Query(0, ge=0), limit: int = Query(6000, ge=1, le=6000), svc: Services = Depends(services)) -> dict:
    from ..diagnosis_agent import record_page
    return record_page(svc.runs, conversation_id, record_id, run_id, offset, limit, json.loads(scope))


@router.get("/diagnostics/model-runs")
def model_diagnostics(limit: int = Query(default=20, ge=1, le=100), svc: Services = Depends(services)) -> list[dict]:
    return svc.runs.model_diagnostics(limit)


def _client_refs(value: str) -> list[str]:
    return list(dict.fromkeys(ref.strip() for ref in value.split(",") if ref.strip()))


@router.get("/diagnostics/raw")
def raw_diagnostics(client_refs: str = "", svc: Services = Depends(services)) -> list[dict]:
    return svc.runs.raw_diagnostics(_client_refs(client_refs))


@router.delete("/diagnostics/raw")
def delete_raw_diagnostics(client_refs: str = "", svc: Services = Depends(services)) -> dict:
    return svc.runs.delete_raw_diagnostics(_client_refs(client_refs))


@router.get("/diagnostics/raw/{run_id}/{step}/{retry}")
def raw_diagnostic(run_id: str, step: int, retry: int, svc: Services = Depends(services)) -> dict:
    record = svc.runs.raw_diagnostic(run_id, step, retry)
    record.pop("response_text")
    record["request_body"] = record["request_body"].decode("utf-8", "replace")
    record["request_headers"] = json.loads(record.pop("request_headers_json"))
    record["response_headers"] = json.loads(record.pop("response_headers_json"))
    return record


@router.get("/diagnostics/raw/{run_id}/{step}/{retry}/request.json")
def raw_request(run_id: str, step: int, retry: int, svc: Services = Depends(services)) -> Response:
    body = svc.runs.raw_diagnostic(run_id, step, retry)["request_body"]
    try:
        content = json.dumps(json.loads(body), ensure_ascii=False, indent=2).encode("utf-8")
    except (ValueError, UnicodeDecodeError):
        content = body
    return Response(content, media_type="application/json; charset=utf-8")


@router.get("/diagnostics/raw/{run_id}/{step}/{retry}/response.txt")
def raw_response(run_id: str, step: int, retry: int, svc: Services = Depends(services)) -> Response:
    return Response(svc.runs.raw_diagnostic(run_id, step, retry)["response_text"], media_type="text/plain")


@router.get("/runs/{run_id}/events")
async def run_events(run_id: str, request: Request, after: int = 0, svc: Services = Depends(services)) -> StreamingResponse:
    await finish_pool_task(asyncio.create_task(run_in_pool("saves", svc.runs.get, run_id)))
    last_id = request.headers.get("last-event-id")
    if last_id and last_id.isdigit():
        after = max(after, int(last_id))
    return sse_response(svc.runs.events.subscribe(run_id, after), request)


@router.post("/runs/{run_id}/cancel")
def cancel_run(run_id: str, svc: Services = Depends(services)) -> dict:
    return svc.runs.cancel(run_id)


class FrameExportIn(BaseModel):
    table_policy: dict[str, Any] | None = None


@router.get("/runs/{run_id}/frames")
def list_frames(run_id: str, svc: Services = Depends(services)) -> dict:
    return {"frames": svc.runs.frames(run_id)}


@router.post("/runs/{run_id}/frames/{frame_id}/export", status_code=202)
def export_frame(run_id: str, frame_id: str, body: FrameExportIn | None = None, svc: Services = Depends(services)) -> dict:
    return svc.runs.export_frame(run_id, frame_id, body.table_policy if body else None)


@router.get("/runs/{run_id}/frames/{frame_id}", response_model=None)
def get_frame(run_id: str, frame_id: str, format: str | None = None, svc: Services = Depends(services)) -> Response | dict:
    frame = svc.runs.frame(run_id, frame_id)
    if format == "csv":
        job = frame.get("export")
        if job is None:
            raise Conflict("请先请求这条查询的完整导出", code="export_not_ready")
        path = svc.runs.exports.download(run_id, job["export_id"])
        return FileResponse(path, media_type="text/csv; charset=utf-8", filename=f"{frame_id}.csv")
    return frame


@router.get("/runs/{run_id}/exports/{export_id}")
def get_export(run_id: str, export_id: str, svc: Services = Depends(services)) -> dict:
    return svc.runs.exports.get(run_id, export_id)


@router.post("/runs/{run_id}/exports/{export_id}/cancel")
def cancel_export(run_id: str, export_id: str, svc: Services = Depends(services)) -> dict:
    return svc.runs.exports.cancel(run_id, export_id)


@router.get("/runs/{run_id}/exports/{export_id}/download")
def download_export(run_id: str, export_id: str, svc: Services = Depends(services)) -> FileResponse:
    path = svc.runs.exports.download(run_id, export_id)
    return FileResponse(path, media_type="text/csv; charset=utf-8", filename=f"{export_id}.csv")
