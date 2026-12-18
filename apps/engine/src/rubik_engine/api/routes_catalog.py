"""项目、数据源、上传。路由只做解析与序列化，逻辑在 CatalogService / JobService。"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .deps import Auth, Services, services  # isort: skip  —— 必须先加载 deps（连带 assist），否则 catalog 包自举成环
from ..errors import NotFound
from ..storage.db import wal_reads_of
from .source_operations import read_source_operation, track_source_operation

router = APIRouter(prefix="/v1", dependencies=[Auth])


class ProjectIn(BaseModel):
    name: str


class DraftRefIn(BaseModel):
    draft_id: UUID | None = None
    draft_owner: str | None = None


class DraftIn(BaseModel):
    kind: str
    connection: dict[str, Any]
    extras: dict[str, Any]


class SourceIn(DraftRefIn):
    project_id: str
    name: str | None = None
    kind: str
    connection: dict[str, Any]
    options: dict[str, Any] = {}


class SourceTestIn(DraftRefIn):
    project_id: str | None = None
    kind: str
    connection: dict[str, Any]
    options: dict[str, Any] = {}
    probe_context: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    probe_receipt: str | None = Field(default=None, min_length=32, max_length=128)


class ConnectionPatchIn(BaseModel):
    """只带要改的连接项；密码、令牌、keytab、CA 留空表示不改。"""

    connection: dict[str, Any]


class SourceSetupIn(BaseModel):
    kind: str
    connection: dict[str, Any]
    options: dict[str, Any] = {}
    probe_context: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    probe_receipt: str | None = Field(default=None, min_length=32, max_length=128)


class AllowlistTestIn(BaseModel):
    allowlist: list[str] | str


class ScopeCheckIn(DraftRefIn):
    project_id: str | None = None
    source_id: str | None = None
    kind: str | None = None
    connection: dict[str, Any] | None = None
    allowlist: list[str] | str
    description_upload_ids: list[str] = []
    probe_context: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    probe_receipt: str | None = Field(default=None, min_length=32, max_length=128)


SCOPE_CHECK_TIMEOUT_S = 10.0


class RebuildIn(BaseModel):
    options: dict[str, Any] | None = None
    allowlist: list[str] | str | None = None
    reuse_database_readings: bool = True


class RenameIn(BaseModel):
    name: str

class SourceOptionsPatchIn(BaseModel):
    chat_model_id: str | None = None

class ProjectDeleteIn(BaseModel):
    extra_source_ids: list[str] = []


class ScheduleIn(BaseModel):
    """自动重建计划：enabled 开关；every_days 每隔几天（1–365）；time 为本地 HH:MM；start_date 首次执行日期 YYYY-MM-DD（开启且缺省时取今天）。"""

    enabled: bool = False
    every_days: int = 1
    time: str = "02:00"
    start_date: str | None = None


class AssistIn(BaseModel):
    """问答体验的局部更新：只带要改的键。"""

    starter: dict[str, Any] | None = None
    followups: dict[str, Any] | None = None
    chart: dict[str, Any] | None = None


@router.get("/projects")
def list_projects(svc: Services = Depends(services)) -> list[dict]:
    with wal_reads_of(svc.catalog):
        return svc.catalog.list_projects()


@router.post("/projects", status_code=201)
def create_project(body: ProjectIn, svc: Services = Depends(services)) -> dict:
    return svc.catalog.create_project(body.name)


@router.patch("/projects/{project_id}")
def rename_project(project_id: str, body: RenameIn, svc: Services = Depends(services)) -> dict:
    return svc.catalog.rename_project(project_id, body.name)


@router.delete("/projects/{project_id}", response_model=None)
async def delete_project(project_id: str, request: Request, body: ProjectDeleteIn | None = None,
                         purge_history: bool = Query(False), extra_source_ids: list[str] = Query(default=[]),
                         svc: Services = Depends(services)) -> dict | Response:
    if not purge_history:
        svc.catalog.delete_project(project_id)
        return Response(status_code=204)
    # Stop every in-memory owner before CatalogService removes its durable
    # rows.  The source list is captured first so retired/unlinked sources
    # supplied through extra_source_ids are covered as well.
    source_ids = {str(row["id"]) for row in svc.catalog.list_sources(project_id)}
    from ..errors import Conflict
    import re

    requested_extra = [*(body.extra_source_ids if body else []), *extra_source_ids]
    for sid in requested_extra:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", sid):
            raise Conflict("无效的数据源标识")
        owner = svc.catalog.db.one("SELECT project_id FROM sources WHERE id=?", (sid,))
        if owner and owner["project_id"] != project_id:
            raise Conflict("数据源不属于此项目")
        source_ids.add(sid)

    async def settle():
        deadline = asyncio.get_running_loop().time() + 15.0

        def remaining():
            return max(0.0, deadline - asyncio.get_running_loop().time())

        for sid in source_ids:
            svc.assist.cancel_source(sid)
        active = {"queued", "running", "pausing", "paused", "cancelling"}
        jobs = [job["id"] for job in svc.jobs.list(limit=-1)
                if job.get("target_id") in source_ids and job.get("status") in active]
        for jid in jobs:
            try:
                svc.jobs.cancel(jid)
            except NotFound:
                pass
        runs, *assist = await asyncio.gather(
            svc.runs.cancel_project(project_id, sorted(source_ids), timeout=remaining()),
            *(svc.assist.wait_source_cancelled(sid, timeout=remaining()) for sid in source_ids),
        )
        if runs["pending"] or not all(assist):
            raise Conflict("项目仍有任务运行，请稍后重试")
        while True:
            try:
                busy = any(svc.jobs.get(jid, tail=0)["status"] in active for jid in jobs)
            except NotFound:
                busy = False
            if not busy:
                return
            if remaining() <= 0:
                raise Conflict("等待项目任务停止超时")
            await asyncio.sleep(min(.05, remaining()))

    try:
        await asyncio.wait_for(settle(), timeout=15)
    except TimeoutError as exc:
        raise Conflict("等待项目任务停止超时") from exc
    return svc.catalog.purge_project(project_id, extra_source_ids=requested_extra)


@router.patch("/projects/{project_id}/assist")
def update_project_assist(project_id: str, body: AssistIn, svc: Services = Depends(services)) -> dict:
    svc.assist.update_project(project_id, body.model_dump(exclude_none=True))
    return svc.catalog.project_view(project_id)


@router.post("/projects/{project_id}/assist/generate")
async def generate_project_assist(project_id: str, svc: Services = Depends(services)) -> dict:
    return await svc.assist.generate_for_project(project_id)


@router.post("/projects/{project_id}/assist/auto")
def auto_project_assist(project_id: str, svc: Services = Depends(services)) -> dict:
    svc.assist.reset_to_auto_project(project_id)
    return svc.catalog.project_view(project_id)


@router.get("/projects/{project_id}/source-drafts")
def list_drafts(project_id: str, owner_id: str, svc: Services = Depends(services)) -> list[dict]:
    return svc.catalog.drafts.list(project_id, owner_id)


@router.get("/projects/{project_id}/source-drafts/{draft_id}")
def get_draft(project_id: str, owner_id: str, draft_id: UUID, svc: Services = Depends(services)) -> dict:
    return svc.catalog.drafts.get(project_id, owner_id, str(draft_id))


@router.put("/projects/{project_id}/source-drafts/{draft_id}")
def save_draft(project_id: str, owner_id: str, draft_id: UUID, body: DraftIn, svc: Services = Depends(services)) -> dict:
    return svc.catalog.drafts.save(project_id, owner_id, str(draft_id), body.kind, body.connection, body.extras)


@router.delete("/projects/{project_id}/source-drafts/{draft_id}", status_code=204)
def delete_draft(project_id: str, owner_id: str, draft_id: UUID, svc: Services = Depends(services)) -> Response:
    svc.catalog.drafts.delete(project_id, owner_id, str(draft_id))
    return Response(status_code=204)


def _draft_connection(body: SourceIn | SourceTestIn | ScopeCheckIn, svc: Services) -> dict[str, Any]:
    if body.draft_id is None:
        return body.connection
    if not body.project_id or not body.draft_owner or not body.kind or body.connection is None:
        raise NotFound("草稿")
    return svc.catalog.drafts.restore_credentials(body.project_id, body.draft_owner, str(body.draft_id), body.kind, body.connection)


@router.get("/sources")
def list_sources(project_id: str | None = None, svc: Services = Depends(services)) -> list[dict]:
    with wal_reads_of(svc.catalog):
        return svc.catalog.list_sources(project_id)


@router.post("/sources", status_code=202)
def create_source(body: SourceIn, request: Request, svc: Services = Depends(services)) -> dict:
    with track_source_operation(request):
        result = svc.jobs.create_source(project_id=body.project_id, name=body.name, kind=body.kind,
                                        connection=_draft_connection(body, svc), options=body.options)
        if body.draft_id is not None and body.draft_owner is not None:
            svc.catalog.drafts.delete(body.project_id, body.draft_owner, str(body.draft_id))
        return result


@router.get("/source-operations/{operation}")
def source_operation(operation: str, request: Request, response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    return read_source_operation(request, operation)


@router.post("/sources/test")
async def test_source(body: SourceTestIn, request: Request, svc: Services = Depends(services)) -> dict:
    with track_source_operation(request):
        return await asyncio.to_thread(svc.catalog.test_connection, body.kind, _draft_connection(body, svc), body.options,
                                       **({"probe_context": body.probe_context, "probe_receipt": body.probe_receipt} if body.probe_context else {}))


@router.post("/sources/scope-check")
async def check_description_scope(body: ScopeCheckIn, request: Request, svc: Services = Depends(services)) -> dict:
    stop = threading.Event()
    kind = body.kind
    if body.source_id and kind is None:
        try:
            kind = svc.catalog.get_source(body.source_id)["kind"]
        except NotFound:
            pass  # 由现有预检入口给出可继续编辑的软失败。
    try:
        with track_source_operation(request):
            return await asyncio.wait_for(asyncio.to_thread(
                svc.catalog.check_description_scope, body.source_id, body.kind, _draft_connection(body, svc),
                body.allowlist, body.description_upload_ids, stop=stop, timeout_s=SCOPE_CHECK_TIMEOUT_S,
                **({"probe_context": body.probe_context, "probe_receipt": body.probe_receipt} if body.probe_context else {}),
            ), timeout=None if kind == "elasticsearch" else SCOPE_CHECK_TIMEOUT_S)
    except TimeoutError:
        return {"status": "soft_failure", "reason": "范围检查超时，请稍后重试", "outside_scope": [], "not_in_database": []}
    finally:
        stop.set()


@router.get("/sources/{source_id}")
def get_source(source_id: str, svc: Services = Depends(services)) -> dict:
    return svc.catalog.source_detail(source_id)


@router.post("/sources/{source_id}/check")
async def check_source(source_id: str, request: Request, svc: Services = Depends(services)) -> dict:
    """用已保存的连接信息跑一遍体检（0918-003 §3.3）；与 /sources/test 同形，404 / 409 check_running。"""
    with track_source_operation(request):
        return await asyncio.to_thread(svc.catalog.check_source, source_id)


@router.post("/sources/{source_id}/connection")
async def update_source_connection(source_id: str, body: ConnectionPatchIn, request: Request, svc: Services = Depends(services)) -> dict:
    """改连接设置：先体检再保存；``saved`` 为假时原连接不动，其余字段与 /sources/test 同形。"""
    with track_source_operation(request):
        return await asyncio.to_thread(svc.catalog.update_connection, source_id, body.connection)


@router.put("/sources/{source_id}/setup", status_code=202)
def update_source_setup(source_id: str, body: SourceSetupIn, request: Request, svc: Services = Depends(services)) -> dict:
    """从未构建成功的数据源可重新填写接入配置，保存后沿用原数据源发起构建。"""
    with track_source_operation(request):
        return svc.jobs.setup_source(source_id, kind=body.kind, connection=body.connection, options=body.options)


@router.post("/sources/{source_id}/setup/test")
async def test_source_setup(source_id: str, body: SourceSetupIn, request: Request, svc: Services = Depends(services)) -> dict:
    """测试重新填写的配置；秘密留空沿用已保存值，不保存、不发起构建。"""
    with track_source_operation(request):
        return await asyncio.to_thread(svc.catalog.test_source_setup, source_id, body.kind, body.connection, body.options,
                                       **({"probe_context": body.probe_context, "probe_receipt": body.probe_receipt} if body.probe_context else {}))


@router.post("/sources/{source_id}/allowlist/test")
async def test_source_allowlist(source_id: str, body: AllowlistTestIn, request: Request, svc: Services = Depends(services)) -> dict:
    with track_source_operation(request):
        return await asyncio.to_thread(svc.catalog.test_allowlist, source_id, body.allowlist)


@router.post("/sources/{source_id}/rebuild", status_code=202)
def rebuild_source(source_id: str, body: RebuildIn, svc: Services = Depends(services)) -> dict:
    return {"job_id": svc.jobs.rebuild_source(source_id, body.options, allowlist=body.allowlist,
                                            reuse_database_readings=body.reuse_database_readings)}


@router.patch("/sources/{source_id}")
def rename_source(source_id: str, body: RenameIn, svc: Services = Depends(services)) -> dict:
    return svc.catalog.rename_source(source_id, body.name)

@router.patch("/sources/{source_id}/options")
def update_source_options(source_id: str, body: SourceOptionsPatchIn, svc: Services = Depends(services)) -> dict:
    svc.catalog.update_source_options(source_id, body.model_dump(exclude_none=True))
    return svc.catalog.get_source(source_id)


@router.patch("/sources/{source_id}/schedule")
def update_source_schedule(source_id: str, body: ScheduleIn, svc: Services = Depends(services)) -> dict:
    return svc.catalog.update_schedule(source_id, body.model_dump())


@router.patch("/sources/{source_id}/assist")
def update_source_assist(source_id: str, body: AssistIn, svc: Services = Depends(services)) -> dict:
    svc.assist.update_source(source_id, body.model_dump(exclude_none=True))
    return svc.catalog.get_source(source_id)


@router.post("/sources/{source_id}/assist/generate")
async def generate_source_assist(source_id: str, svc: Services = Depends(services)) -> dict:
    return await svc.assist.generate_for_source(source_id)


@router.post("/sources/{source_id}/assist/auto")
def auto_source_assist(source_id: str, svc: Services = Depends(services)) -> dict:
    svc.assist.reset_to_auto_source(source_id)
    return svc.catalog.get_source(source_id)


@router.post("/sources/{source_id}/assist/refresh", status_code=202)
async def refresh_source_assist(source_id: str, svc: Services = Depends(services)) -> dict:
    """Queue questions/examples for the active version without rebuilding it."""
    from ..concurrency.pools import save_in_pool
    await svc.assist.request_refresh_async(source_id)
    return await save_in_pool(svc.catalog.get_source, source_id)


@router.get("/sources/{source_id}/delete-summary")
async def source_delete_summary(source_id: str, svc: Services = Depends(services)) -> dict:
    return await asyncio.to_thread(svc.catalog.delete_summary, source_id, svc.user_rules)


@router.delete("/sources/{source_id}", response_model=None)
async def delete_source(source_id: str, svc: Services = Depends(services), purge: bool = Query(False), force: bool = Query(False)) -> Response | dict:
    if not purge:
        svc.catalog.delete_source(source_id, in_use=source_id in svc.runs.active_source_ids())
        return Response(status_code=204)

    from ..errors import Conflict
    from ..jobs.dependencies import assert_source_deletable
    source = svc.catalog.get_source(source_id)
    assert_source_deletable(svc.jobs.db, source_id, has_knowledge=source["active_version"] is not None, purge=True)

    # Purge owns cancellation of all in-memory work before the source row is
    # removed.  RunService scopes this to the requested source and protects
    # foreground asks unless force=True.
    await svc.runs.cancel_source(source_id, force=force, timeout=15.0)
    svc.assist.cancel_source(source_id)
    if not await svc.assist.wait_source_cancelled(source_id, timeout=15.0):
        raise Conflict("取消推荐问题生成超时", code="source_cancel_timeout")
    for row in svc.jobs.db.query("SELECT id FROM jobs WHERE target_id=? AND kind IN ('source_build','public_knowledge') AND status IN ('queued','running','pausing','paused','cancelling')", (source_id,)):
        svc.jobs.cancel(row["id"])
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        active_jobs = svc.jobs.db.query("SELECT id FROM jobs WHERE target_id=? AND kind IN ('source_build','public_knowledge') AND status IN ('queued','running','pausing','paused','cancelling')", (source_id,))
        if not active_jobs:
            break
        await asyncio.sleep(0.05)
    if active_jobs:
        raise Conflict("取消数据源构建超时", code="source_cancel_timeout")
    return svc.catalog.delete_source(source_id, in_use=False, purge=True, force=force) or {"deleted_source_id": source_id}


@router.get("/sources/{source_id}/table-names")
def source_table_names(source_id: str, svc: Services = Depends(services)) -> dict:
    """只读 meta.json 的表名清单：毫秒级，不打开知识库工作区。"""
    return svc.catalog.source_table_names(source_id)


@router.get("/sources/{source_id}/tables")
async def source_tables(source_id: str, version: int | None = Query(default=None, ge=1), defer_fallback_descriptions: bool = False,
                        table: str | None = None, offset: int = Query(default=0, ge=0), limit: int | None = Query(default=None, ge=1, le=100),
                        search: str = "", include_columns: bool = True, svc: Services = Depends(services)) -> dict:
    """缺省读活动版；version 只读仍保留的就绪版本，不修改活动指针。"""
    options = {"defer_fallback_descriptions": defer_fallback_descriptions}
    if table is not None or limit is not None or offset or search or not include_columns:
        options.update(table=table, offset=offset, limit=limit, search=search, include_columns=include_columns)
    return await asyncio.to_thread(svc.catalog.source_tables, source_id, version, **options)


@router.get("/sources/{source_id}/columns")
async def source_columns(source_id: str, table: str, version: int | None = Query(default=None, ge=1),
                         offset: int = Query(default=0, ge=0), limit: int = Query(default=100, ge=1, le=100), svc: Services = Depends(services)) -> dict:
    return await asyncio.to_thread(svc.catalog.source_columns, source_id, table, version, offset=offset, limit=limit)


@router.get("/sources/{source_id}/column-description")
async def column_description(source_id: str, table: str, column: str, version: int = Query(ge=1), svc: Services = Depends(services)) -> dict:
    """完整说明只读准确的已发布版本，不回退到当前活动版。"""
    return await asyncio.to_thread(svc.catalog.column_description, source_id, version, table, column)


@router.post("/uploads", status_code=201)
async def upload(kind: str = Form(...), files: list[UploadFile] = File(...), svc: Services = Depends(services)) -> dict:
    return await svc.catalog.uploads.save(kind, list(files))


class UploadBegin(BaseModel):
    kind: str
    files: list[dict[str, Any]]


@router.post("/uploads/chunked", status_code=201)
async def upload_begin(body: UploadBegin, svc: Services = Depends(services)) -> dict:
    """大文件分块上传：每个请求都很快应答，不受网关对单个请求的时限约束。"""
    return await asyncio.to_thread(svc.catalog.uploads.begin, body.kind, body.files)


@router.put("/uploads/chunked/{upload_id}")
async def upload_chunk(upload_id: str, name: str, offset: int, request: Request, svc: Services = Depends(services)) -> dict:
    data = await request.body()
    return await asyncio.to_thread(svc.catalog.uploads.append, upload_id, name, offset, data)


@router.post("/uploads/chunked/{upload_id}/finish", status_code=201)
async def upload_finish(upload_id: str, svc: Services = Depends(services)) -> dict:
    return await asyncio.to_thread(svc.catalog.uploads.finish, upload_id)


@router.get("/uploads/{upload_id}")
async def upload_detail(upload_id: str, kind: str | None = None, svc: Services = Depends(services)) -> dict:
    """详情页查看上传件内容：标准文件（含初始化时模型转换的结果）与转换前的原文件名。只读。给 kind 才识别每个文件的标准写法。"""
    return await asyncio.to_thread(svc.catalog.uploads.describe, upload_id, kind)


@router.get("/uploads/{upload_id}/download")
async def upload_download(upload_id: str, kind: str, name: str | None = None, svc: Services = Depends(services)) -> Response:
    content, media_type, filename = await asyncio.to_thread(svc.catalog.uploads.download, upload_id, kind, name)
    return Response(content, media_type=media_type, headers={
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename, safe='')}",
        "Cache-Control": "no-store",
    })
