"""Engine-token protected admin test facts and independent explanations."""
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field, Json, TypeAdapter, ValidationError as PydanticValidationError, model_validator

from .deps import Auth, Services, services
from ..admin_diagnosis import get_facts
from ..admin_explanation import explain

router = APIRouter(prefix="/v1/admin-diagnoses", dependencies=[Auth], responses={
    401: {"description": "缺少有效的引擎访问凭据"},
})


class ExplainScope(BaseModel):
    """The web server binds one test or build; an empty scope never means all data."""
    model_config = ConfigDict(extra="allow", json_schema_extra={"anyOf": [
        {"required": ["diagnosis_id"], "properties": {"diagnosis_id": {"type": "string", "minLength": 1}}},
        {"required": ["job_id"], "properties": {"job_id": {"type": "string", "minLength": 1}}},
    ]})
    source_ids: list[Annotated[str, Field(min_length=1)]]
    table_policy: dict[str, Any]
    diagnosis_id: str | None = None
    job_id: str | None = None
    owner_key: str | None = None

    @model_validator(mode="after")
    def require_subject(self):
        if not self.diagnosis_id and not self.job_id:
            raise ValueError("必须指定诊断测试 diagnosis_id 或构建任务 job_id；空范围不表示全库")
        return self


class ExplainIn(BaseModel):
    question: str = Field(min_length=1, max_length=10000)
    scope: ExplainScope = Field(description="由Web服务端绑定诊断测试或构建任务及其数据源、表权限；不接受空对象，也不隐式选择全库")
    conversation_id: str | None = None
    request_id: str | None = None
    background: bool = True


_SCOPE_QUERY = TypeAdapter(Json[dict[str, Any]])


def query_scope(scope: str = Query(description="JSON对象形式的既有诊断会话固定范围", json_schema_extra={
    "contentMediaType": "application/json", "contentSchema": {"type": "object"},
})) -> dict[str, Any]:
    # FastAPI query parameters remain strings; Pydantic handles JSON decoding and
    # object validation in the dependency rather than an unsupported dict Query.
    try:
        return _SCOPE_QUERY.validate_python(scope)
    except PydanticValidationError as exc:
        raise RequestValidationError([
            {**error, "loc": ("query", "scope", *error["loc"])} for error in exc.errors()
        ]) from exc


@router.get("/{diagnosis_id}", responses={
    404: {"description": "测试诊断不存在"},
})
def facts(diagnosis_id: str, svc: Services = Depends(services)) -> dict:
    return get_facts(svc.models.db, diagnosis_id)


@router.post("/explain", responses={
    400: {"description": "固定诊断范围或当前表权限与诊断对象不匹配"},
    404: {"description": "诊断测试、构建任务或已有诊断会话不存在"},
    409: {"description": "已有诊断会话正在运行"},
})
async def explanation(body: ExplainIn, svc: Services = Depends(services)) -> dict:
    payload = body.model_dump()
    # Omitted optional scope keys must stay omitted so existing scope equality and
    # authorization keep exactly the caller's bound scope.
    payload["scope"] = body.scope.model_dump(exclude_unset=True)
    return await explain(svc, payload)


@router.get("/explain/{conversation_id}", responses={
    400: {"description": "诊断会话固定范围与当前权限不匹配"},
    404: {"description": "诊断会话不存在"},
})
def explanation_progress(conversation_id: str, scope: dict[str, Any] = Depends(query_scope), svc: Services = Depends(services)) -> dict:
    from ..diagnosis_agent import progress
    return progress(svc, conversation_id, scope=scope)


@router.get("/explain/{conversation_id}/records/{record_id}", responses={
    400: {"description": "诊断会话固定范围与当前权限不匹配"},
    404: {"description": "诊断会话或记录不存在"},
})
def explanation_record(conversation_id: str, record_id: str, scope: dict[str, Any] = Depends(query_scope), offset: int = Query(0, ge=0), limit: int = Query(6000, ge=1, le=6000), svc: Services = Depends(services)) -> dict:
    from ..diagnosis_agent import record_page
    return record_page(svc, conversation_id, record_id, offset=offset, limit=limit, scope=scope)
