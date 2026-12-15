"""Authenticated, explicit SQL execution for a dashboard block; permission checks are shared with runs."""
from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from .deps import Auth, Services, services
from ..runs.dashboard_sql import execute_dashboard_sql

router = APIRouter(prefix="/v1/dashboards", dependencies=[Auth])


class SqlIn(BaseModel):
    project_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    sql: str = Field(min_length=1)
    table_policy: dict[str, Any]
    owner_key: str | None = None


@router.post("/sql")
async def dashboard_sql(body: SqlIn, svc: Services = Depends(services)) -> dict:
    return await execute_dashboard_sql(svc.runs, body.model_dump())
