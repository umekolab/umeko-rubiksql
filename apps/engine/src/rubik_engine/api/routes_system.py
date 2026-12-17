"""健康、指标、容量。`/v1/health` 是唯一免鉴权的接口。

默认健康检查包含存储和模型状态；显式 live=true 仅检查 HTTP 存活，
不等待数据库、磁盘或容量状态。
"""

from __future__ import annotations

import os
import time

from fastapi import APIRouter, Depends, Request

from ..build_version import get_build_version
from ..storage.db import now_iso
from .deps import Auth, Services, services

router = APIRouter(prefix="/v1")
_started: tuple[float, str] | None = None  # (monotonic, ISO)：lifespan 启动完成时记下


def mark_started() -> None:
    global _started
    _started = (time.monotonic(), now_iso())


def _data_dir_writable(svc: Services) -> bool:
    probe = svc.settings.data_dir / ".write-probe"
    try:
        probe.write_bytes(b"ok")
        os.remove(probe)
        return True
    except OSError:
        return False


@router.get("/health")
async def health(request: Request, live: bool = False) -> dict:
    if live:
        return {"status": "ok"}
    from starlette.concurrency import run_in_threadpool
    return await run_in_threadpool(_deep_health, services(request))


def _deep_health(svc: Services) -> dict:
    cap = svc.runs.capacity()
    return {
        "status": "ok", "version": svc.settings.version, "build_version": get_build_version(), "data_dir_writable": _data_dir_writable(svc),
        "capacity": {"limit": cap["limit"], "running": cap["running"]},
        "embedding_active": svc.models.active_embedding() is not None,
        "open_workspaces": len(getattr(svc.runs.workspaces, "_items", {})),
        "started_at": _started[1] if _started else None, "uptime_s": int(time.monotonic() - _started[0]) if _started else 0,
    }


@router.get("/metrics", dependencies=[Auth])
def metrics(request: Request, svc: Services = Depends(services)) -> dict:
    return svc.runs.metrics()


@router.get("/capacity", dependencies=[Auth])
def capacity(svc: Services = Depends(services)) -> dict:
    return svc.runs.capacity()
