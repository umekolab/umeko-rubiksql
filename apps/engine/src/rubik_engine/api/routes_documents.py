"""Document administration and permission-scoped library/citation endpoints."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, StrictStr

from .deps import Auth, Services, services
from ..concurrency.pools import run_in_pool, save_in_pool
from ..errors import Conflict, NotFound

router = APIRouter(prefix='/v1/sources/{source_id}', dependencies=[Auth])
container_router = APIRouter(prefix='/v1', dependencies=[Auth])


class AccessIn(BaseModel):
    table_policy: dict[str, Any] | None = None
    collection_policy: dict[str, Any] | None = None


class CollectionIn(BaseModel):
    name: str
    kind: str = 'files'
    table: str | None = None
    column: str | None = None
    embedding_model_id: StrictStr | None = None
    document_prefix: StrictStr = ''
    query_prefix: StrictStr = ''


class CollectionPatch(BaseModel):
    name: str


class ImportIn(BaseModel):
    paths: list[str] = Field(default_factory=list)
    upload_id: str | None = None
    upload_ids: list[str] | None = None
    replace_missing: bool = True


class SearchIn(AccessIn):
    query: str
    entities: list[dict[str, Any]] | None = None
    collection: str | None = None
    top_k: int = Field(default=10, ge=1, le=100)
    period: dict[str, Any] | None = None


class ListIn(AccessIn):
    collection: str | None = None


class ReadIn(AccessIn):
    doc_id: str
    chunk_id: str | None = None
    around: int = Field(default=0, ge=0, le=20)


def scoped(svc, source_id, body):
    return svc.documents.scoped(source_id, body.table_policy, body.collection_policy)


@router.get('/document-collections')
def collections(source_id: str, svc: Services = Depends(services)):
    return {'collections': svc.documents.scoped(source_id).collections}


@router.post('/document-collections/list')
def scoped_collections(source_id: str, body: AccessIn, svc: Services = Depends(services)):
    return {'collections': scoped(svc, source_id, body).collections}


@router.post('/document-collections', status_code=201)
def create(source_id: str, body: CollectionIn, svc: Services = Depends(services)):
    return svc.documents.create_collection(source_id, **body.model_dump())


@router.patch('/document-collections/{collection_id}')
def rename(source_id: str, collection_id: str, body: CollectionPatch, svc: Services = Depends(services)):
    with svc.documents.lock:
        return svc.documents.store.update_collection(source_id, collection_id, name=body.name)


@router.delete('/document-collections/{collection_id}', status_code=204)
def delete(source_id: str, collection_id: str, svc: Services = Depends(services)):
    with svc.documents.store._mutation_lock(source_id, collection_id), svc.documents.lock:
        if any(j['status'] in ('queued', 'running') for j in svc.documents.list_jobs(source_id, collection_id)['jobs']):
            raise Conflict('请等待正在运行的文档任务结束')
        svc.documents.store.delete_collection(source_id, collection_id)


@router.post('/document-collections/{collection_id}/imports', status_code=202)
async def start_import(source_id: str, collection_id: str, body: ImportIn, svc: Services = Depends(services)):
    return await svc.documents.start_import(source_id, collection_id, **body.model_dump())


class ContainerIn(BaseModel):
    container_id: str
    logical_source_id: str | None = None
    use_model_metadata: bool = False


class ContainerDocumentIn(BaseModel):
    target_collection_id: str | None = None
    path: str
    document_id: str | None = None
    display_name: str | None = None


@container_router.post('/document-containers', status_code=201)
def create_container(body: ContainerIn, svc: Services = Depends(services)):
    return svc.documents.ensure_container(body.container_id,
        logical_source_id=body.logical_source_id, use_model_metadata=body.use_model_metadata)


@container_router.get('/document-containers/{container_id}/documents')
def list_container_documents(container_id: str, svc: Services = Depends(services)):
    return {'documents': svc.documents.list_container_documents(container_id)}


@container_router.post('/document-containers/{container_id}/collections/{collection_id}/documents', status_code=202)
async def append_container_document(container_id: str, collection_id: str, body: ContainerDocumentIn,
                                    svc: Services = Depends(services)):
    return await run_in_pool('builds', svc.documents.put_document, container_id, collection_id,
                             body.path, body.document_id, body.display_name, replace=False)


@container_router.put('/document-containers/{container_id}/collections/{collection_id}/documents/{document_id}')
async def replace_container_document(container_id: str, collection_id: str, document_id: str,
                                     body: ContainerDocumentIn, svc: Services = Depends(services)):
    return await run_in_pool('builds', svc.documents.put_document, container_id, collection_id,
                             body.path, document_id, body.display_name, replace=True,
                             target=body.target_collection_id)


@container_router.delete('/document-containers/{container_id}/collections/{collection_id}/documents/{document_id}', status_code=204)
def delete_container_document(container_id: str, collection_id: str, document_id: str,
                              svc: Services = Depends(services)):
    svc.documents.delete_container_document(container_id, collection_id, document_id)


@container_router.delete('/document-containers/{container_id}', status_code=204)
def delete_document_container(container_id: str, svc: Services = Depends(services)):
    svc.documents.delete_container(container_id)


@router.get('/document-collections/{collection_id}/imports')
def import_jobs(source_id: str, collection_id: str, svc: Services = Depends(services)):
    return svc.documents.list_jobs(source_id, collection_id)


@router.get('/document-collections/{collection_id}/imports/{job_id}')
def import_status(source_id: str, collection_id: str, job_id: str, svc: Services = Depends(services)):
    return svc.documents.get_job(source_id, collection_id, job_id)


@router.post('/document-columns/candidates')
async def column_candidates(source_id: str, body: AccessIn, svc: Services = Depends(services)):
    return await run_in_pool('builds', svc.documents.column_candidates, source_id, body.table_policy)


@router.post('/documents/search')
async def search(source_id: str, body: SearchIn, svc: Services = Depends(services)):
    binding = await save_in_pool(scoped, svc, source_id, body)
    return await run_in_pool('tools', binding.search, body.query, body.entities, body.collection, body.top_k, body.period)


@router.post('/document-collections/{collection_id}/metadata/backfill')
async def backfill_metadata(source_id: str, collection_id: str, svc: Services = Depends(services)):
    return await run_in_pool('builds', svc.documents.backfill_metadata, source_id, collection_id)


@router.post('/documents/list')
def documents(source_id: str, body: ListIn, svc: Services = Depends(services)):
    binding = scoped(svc, source_id, body)
    with svc.documents.lock:
        return {'documents': svc.documents.store.list_documents(source_id, binding.access, collection_id=body.collection)}


@router.post('/documents/read')
def read(source_id: str, body: ReadIn, svc: Services = Depends(services)):
    return scoped(svc, source_id, body).read(body.doc_id, body.chunk_id, body.around)


@router.get('/document-collections/{collection_id}/documents')
def admin_documents(source_id: str, collection_id: str, svc: Services = Depends(services)):
    return documents(source_id, ListIn(collection=collection_id), svc)


@router.get('/document-collections/{collection_id}/documents/{document_id}')
def admin_read(source_id: str, collection_id: str, document_id: str, svc: Services = Depends(services)):
    doc = svc.documents.scoped(source_id).read(document_id)
    if doc['collection_id'] != collection_id:
        raise NotFound('文档不在这个集合中')
    return doc
