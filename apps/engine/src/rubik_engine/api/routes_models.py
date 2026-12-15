"""对话模型与检索模型。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from .deps import Auth, Services, services
from ..storage.db import wal_reads_of

router = APIRouter(prefix="/v1", dependencies=[Auth])


class ChatModelIn(BaseModel):
    name: str
    model: str
    base_url: str
    api_key: str | None = None
    extra_body: Any = None
    context_window_tokens: int | None = Field(default=None, gt=0, strict=True)
    fallback_enabled: bool = False
    fallback_ids: list[str] = Field(default_factory=list, max_length=3)


class ChatModelPatch(BaseModel):
    name: str | None = None
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    extra_body: Any = None
    context_window_tokens: int | None = Field(default=None, gt=0, strict=True)
    fallback_enabled: bool | None = None
    fallback_ids: list[str] | None = Field(default=None, max_length=3)
    model_config = {"extra": "forbid"}


class TestIn(BaseModel):
    id: str | None = None
    name: str | None = None
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    extra_body: Any = None
    context_window_tokens: int | None = Field(default=None, gt=0, strict=True)
    dimension: int | None = None


@router.get("/chat-models")
def list_chat_models(svc: Services = Depends(services)) -> list[dict]:
    with wal_reads_of(svc.models):
        return [m.public() for m in svc.models.list_chat()]


@router.post("/chat-models", status_code=201)
def create_chat_model(body: ChatModelIn, svc: Services = Depends(services)) -> dict:
    return svc.models.create_chat(name=body.name, model=body.model, base_url=body.base_url, api_key=body.api_key, extra_body=body.extra_body, context_window_tokens=body.context_window_tokens, fallback_enabled=body.fallback_enabled, fallback_ids=body.fallback_ids).public()


@router.patch("/chat-models/{model_id}")
def patch_chat_model(model_id: str, body: ChatModelPatch, svc: Services = Depends(services)) -> dict:
    return svc.models.update_chat(model_id, body.model_dump(exclude_unset=True)).public()


@router.delete("/chat-models/{model_id}", status_code=204)
def delete_chat_model(model_id: str, svc: Services = Depends(services)) -> None:
    svc.models.delete_chat(model_id)


@router.post("/chat-models/{model_id}/default")
def default_chat_model(model_id: str, svc: Services = Depends(services)) -> dict:
    return svc.models.set_default_chat(model_id).public()


@router.post("/chat-models/test")
async def test_chat_model(body: TestIn, svc: Services = Depends(services)) -> dict:
    override = {k: v for k, v in body.model_dump(exclude_unset=True).items() if k not in ("id", "dimension", "name")}
    return await svc.models.test_chat(body.id, override or None)


class EmbeddingIn(BaseModel):
    name: str
    model: str
    base_url: str
    api_key: str | None = None
    dimension: int = Field(ge=1)
    copy_api_key_from: str | None = None
    fallback_enabled: bool = False
    fallback_ids: list[str] = Field(default_factory=list, max_length=3)


class EmbeddingPatch(BaseModel):
    name: str | None = None
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    dimension: int | None = Field(default=None, ge=1)
    is_active: bool | None = None
    verify_endpoint: bool = False
    fallback_enabled: bool | None = None
    fallback_ids: list[str] | None = Field(default=None, max_length=3)
    model_config = {"extra": "forbid"}


class ActivateIn(BaseModel):
    rebuild: bool = False


@router.get("/embeddings")
def list_embeddings(svc: Services = Depends(services)) -> list[dict]:
    with wal_reads_of(svc.models):
        return [m.public() for m in svc.models.list_embeddings()]


@router.post("/embeddings", status_code=201)
def create_embedding(body: EmbeddingIn, svc: Services = Depends(services)) -> dict:
    return svc.models.create_embedding(name=body.name, model=body.model, base_url=body.base_url, api_key=body.api_key, dimension=body.dimension,
                                       copy_api_key_from=body.copy_api_key_from, fallback_enabled=body.fallback_enabled, fallback_ids=body.fallback_ids).public()


@router.get("/embeddings/activation-preflight")
def embedding_activation_preflight(svc: Services = Depends(services)) -> dict:
    """保存候选前检查能否切换；实际应用时仍会重新检查。"""
    return svc.jobs.embedding_activation_preflight()


@router.patch("/embeddings/{model_id}")
def patch_embedding(model_id: str, body: EmbeddingPatch, svc: Services = Depends(services)) -> dict:
    return svc.models.update_embedding(model_id, body.model_dump(exclude_unset=True)).public()


@router.delete("/embeddings/{model_id}", status_code=204)
def delete_embedding(model_id: str, svc: Services = Depends(services)) -> None:
    svc.models.delete_embedding(model_id)


@router.post("/embeddings/test")
def test_embedding(body: TestIn, svc: Services = Depends(services)) -> dict:
    override = {k: v for k, v in body.model_dump(exclude_unset=True).items() if k not in ("id", "extra_body", "name")}
    return svc.models.test_embedding(body.id, override or None)


@router.post("/embeddings/{model_id}/activate")
def activate_embedding(model_id: str, body: ActivateIn, svc: Services = Depends(services)) -> dict:
    return svc.jobs.activate_embedding(model_id, rebuild=body.rebuild)
