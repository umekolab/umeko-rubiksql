"""后台任务：列表、详情、事件流、暂停、继续与取消。"""

from __future__ import annotations

import asyncio
from typing import Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from ..concurrency.pools import finish_pool_task, submit_in_pool
from .deps import Auth, Services, services
from .sse import sse_response
from ..errors import NotFound
from ..storage.db import wal_reads_of

router = APIRouter(prefix="/v1", dependencies=[Auth])


@router.get("/jobs")
def list_jobs(limit: int = 20, kind: Literal["source_build", "embedding_rebuild"] | None = None, svc: Services = Depends(services)) -> list[dict]:
    return svc.jobs.list(limit, kind=kind)


@router.get("/jobs/{job_id}")
def get_job(job_id: str, tail: int = 10, svc: Services = Depends(services)) -> dict:
    """``tail``：随详情返回的最近事件条数（缺省 10，上限 200）。"""
    with wal_reads_of(svc.jobs):
        return svc.jobs.get(job_id, tail=tail)


@router.get("/jobs/{job_id}/logs")
def job_logs(job_id: str, after: int = 0, limit: int = 200, through: int | None = None, svc: Services = Depends(services)) -> dict:
    """Read retained events in seq order; pass first page's last_seq as through."""
    return svc.jobs.logs(job_id, after=after, limit=limit, through=through)


@router.get("/jobs/{job_id}/events")
async def job_events(job_id: str, request: Request, after: int = 0, svc: Services = Depends(services)) -> StreamingResponse:
    # Opening a stream needs identity only, not a historical job-detail scan.
    if await finish_pool_task(submit_in_pool("saves", svc.jobs.db.one, "SELECT id FROM jobs WHERE id = ?", (job_id,))) is None:
        raise NotFound("任务不存在")
    return sse_response(svc.jobs.events.subscribe(job_id, after), request)


@router.get("/jobs/{job_id}/diagnosis")
def get_job_diagnosis(job_id: str, svc: Services = Depends(services), view: Literal["full", "display"] = "full") -> dict:
    with wal_reads_of(svc.jobs):
        return svc.jobs.diagnosis(job_id, view=view)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, svc: Services = Depends(services)) -> dict:
    return svc.jobs.cancel(job_id)


@router.get("/jobs/{job_id}/resume-state")
def get_job_resume_state(job_id: str, svc: Services = Depends(services)) -> dict:
    """Read the same failed/paused resumability used by resume, without decoding outputs."""
    job = svc.jobs.get(job_id, tail=0)
    saved = svc.jobs.db.one("SELECT 1 FROM job_checkpoints WHERE job_id=? LIMIT 1", (job_id,)) is not None
    return {"status": job["status"], "kind": job["kind"], "target_id": job.get("target_id"),
            "checkpoint_available": saved,
            "resumable": saved and job["kind"] in ("source_build", "embedding_rebuild") and (job["status"] == "paused" or job.get("resumable", False)),
            **{key: job.get(key) for key in ("retained_until", "retained_bytes", "resume_reason")}}


@router.post("/jobs/{job_id}/pause")
def pause_job(job_id: str, svc: Services = Depends(services)) -> dict:
    return svc.jobs.pause(job_id)


@router.post("/jobs/{job_id}/resume")
def resume_job(job_id: str, svc: Services = Depends(services)) -> dict:
    return svc.jobs.resume(job_id)
