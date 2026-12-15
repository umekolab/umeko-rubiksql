"""Authenticated dashboard planning, incremental generation, scoped edits and refresh."""
from typing import Any, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from ..dashboard.models import Dashboard, DashboardPlan, DashboardTemplate
from ..dashboard.service import dashboard_service
from ..dashboard.operations import dashboard_operations
from ..dashboard.templates import list_templates
from .deps import Auth, Services, services
from .sse import sse_response

router = APIRouter(prefix="/v1/dashboards", dependencies=[Auth])


def dashboard_stream(svc, operation, body, request):
    response = sse_response(dashboard_service(svc).events(operation, body.model_dump()), request)
    response.headers["X-Dashboard-Event-Timeout-Seconds"] = str(getattr(svc.settings, "dashboard_event_idle_timeout_s", 45.0))
    return response


class DashboardContext(BaseModel):
    project_id: str | None = None
    source_ids: list[str] = Field(min_length=1)
    chat_model_id: str | None = None
    table_policy: dict[str, Any] | None = None
    owner_key: str | None = None
    pasted_blocks: list[dict[str, str]] = Field(default_factory=list)
    diagnostics: bool = False
    client_ref: str | None = None


class PlanIn(DashboardContext):
    question: str = ""
    template_id: str | None = None


class GenerateIn(DashboardContext):
    question: str = ""
    template_id: str | None = None
    plan: DashboardPlan | None = None
    confirmed: bool = False


class EditIn(DashboardContext):
    dashboard: Dashboard
    instruction: str = Field(min_length=1)
    selected_block_ids: list[str] = Field(default_factory=list)
    scope: Literal["selected", "page"] = "selected"


class RefreshIn(DashboardContext):
    dashboard: Dashboard
    block_id: str = Field(min_length=1)


class OperationIn(BaseModel):
    kind: Literal["plan", "generate", "edit", "refresh"]
    request: dict[str, Any]
    operation_id: str | None = None
    conversation_id: str | None = None
    message_id: str | None = None
    history: dict[str, Any] | None = None


@router.post("/operations", status_code=202)
async def start_operation(body: OperationIn, svc: Services = Depends(services)):
    # Apply the existing request contract; operation metadata never enters prompts.
    model = {"plan": PlanIn, "generate": GenerateIn, "edit": EditIn, "refresh": RefreshIn}[body.kind]
    request = model.model_validate(body.request).model_dump()
    return await dashboard_operations(svc).start(body.kind, request, operation_id=body.operation_id,
        conversation_id=body.conversation_id, message_id=body.message_id, history=body.history)


@router.get("/operations")
async def latest_operation(owner_key: str, conversation_id: str, svc: Services = Depends(services)):
    from ..concurrency.pools import save_in_pool
    return await save_in_pool(dashboard_operations(svc).latest, owner_key, conversation_id)


@router.get("/operations/{operation_id}")
async def operation(operation_id: str, owner_key: str, svc: Services = Depends(services)):
    from ..concurrency.pools import save_in_pool
    return await save_in_pool(dashboard_operations(svc).get, operation_id, owner_key)


@router.get("/operations/{operation_id}/events")
async def operation_events(operation_id: str, request: Request, owner_key: str, after: int = 0, svc: Services = Depends(services)):
    from ..concurrency.pools import save_in_pool
    ops = dashboard_operations(svc)
    await save_in_pool(ops.get, operation_id, owner_key)
    last_id = request.headers.get("last-event-id", "0")
    cursor = max(after, int(last_id) if last_id.isdigit() else 0)
    return sse_response(ops.subscribe(operation_id, owner_key, cursor), request)


@router.post("/operations/{operation_id}/cancel")
async def cancel_operation(operation_id: str, owner_key: str, svc: Services = Depends(services)):
    return await dashboard_operations(svc).cancel(operation_id, owner_key)


@router.get("/templates", response_model=list[DashboardTemplate])
def templates():
    return list_templates()


@router.post("/plan", response_model=DashboardPlan)
async def plan(body: PlanIn, request: Request, svc: Services = Depends(services)):
    if "text/event-stream" in request.headers.get("accept", ""):
        return dashboard_stream(svc, "plan", body, request)
    return await dashboard_service(svc).plan(body.model_dump())


@router.post("/generate")
async def generate(body: GenerateIn, request: Request, svc: Services = Depends(services)):
    return dashboard_stream(svc, "generate", body, request)


@router.post("/edit")
async def edit(body: EditIn, request: Request, svc: Services = Depends(services)):
    return dashboard_stream(svc, "edit", body, request)


@router.post("/refresh")
async def refresh(body: RefreshIn, request: Request, svc: Services = Depends(services)):
    return dashboard_stream(svc, "refresh", body, request)
