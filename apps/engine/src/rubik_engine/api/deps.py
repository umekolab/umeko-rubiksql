"""鉴权与依赖注入。"""

from __future__ import annotations

import hmac
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request

from ..assist import AssistService
from ..catalog import CatalogService
from ..errors import EngineError
from ..jobs import JobService
from ..knowledge.user_rules import UserRules
from ..llm.models import ModelService
from ..runs.service import RunService
from ..settings import Settings

UNAUTHORIZED = {"error": {"code": "unauthorized", "message": "缺少或错误的 Bearer 令牌"}}


@dataclass
class Services:
    settings: Settings
    models: ModelService
    catalog: CatalogService
    jobs: JobService
    runs: RunService
    assist: AssistService
    user_rules: UserRules
    documents: object | None = None


def services(request: Request) -> Services:
    return request.app.state.services


def bearer_matches(authorization: str, token: str) -> bool:
    presented = authorization[7:] if authorization.lower().startswith("bearer ") else ""
    return hmac.compare_digest(presented, token)


def require_token(request: Request) -> None:
    settings: Settings = request.app.state.services.settings
    if not bearer_matches(request.headers.get("authorization", ""), settings.api_token):
        raise HTTPException(status_code=401, detail=UNAUTHORIZED)


Auth = Depends(require_token)


def engine_error_body(exc: EngineError) -> dict:
    return {"error": {"code": exc.code, "message": exc.message, "detail": exc.detail or None}}
