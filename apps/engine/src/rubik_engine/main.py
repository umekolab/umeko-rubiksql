"""FastAPI 应用工厂与生命周期：装配服务、注册路由、启动恢复与定时维护。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from .api import routes_admin_diagnoses, routes_catalog, routes_dashboard, routes_dashboards, routes_jobs, routes_knowledge, routes_models, routes_runs, routes_system
from .api.source_operations import SourceOperations
from .api.console import mount_console
from .api.deps import Services, engine_error_body
from .assist import AssistService
from .catalog import CatalogService, UploadStore
from .concurrency.pools import finish_pool_task, save_in_pool, submit_in_pool, configure_pools, run_in_pool
from .errors import EngineError
from .documents.service import DocumentService
from .api import routes_documents
from .hb.context import ensure_context
from .hb.tls import configure_tls
from .jobs import JobService
from .knowledge.user_rules import UserRules
from .knowledge.versions import WorkspaceCache
from .llm.models import ModelService
from .runs.service import RunService
from .settings import Settings, get_settings
from .sources.redact import install_log_redaction
from .storage import Database, Secrets, get_db
from .storage.db import close_db
from .unexpected_errors import safe_exception_reason, safe_exception_traceback

log = logging.getLogger("rubik_engine")
CLEANUP_INTERVAL_S = 3600


def build_services(settings: Settings, db: Database) -> Services:
    configure_pools(settings)
    secrets = Secrets(settings.secret_key)
    stored = db.setting("secret_key_fingerprint")
    has_encrypted = db.one("SELECT 1 FROM chat_models UNION SELECT 1 FROM embedding_models UNION SELECT 1 FROM sources LIMIT 1")
    if stored and stored != secrets.fingerprint and has_encrypted:
        raise SystemExit("RUBIK_SECRET_KEY 已更换，现有配置无法解密；请恢复原密钥或清空数据目录")
    db.set_setting("secret_key_fingerprint", secrets.fingerprint)
    workspaces = WorkspaceCache(settings.knowledge_dir, capacity=settings.knowledge_cache_capacity,
                                budget_bytes=settings.knowledge_cache_budget_bytes, idle_s=settings.knowledge_cache_idle_s)
    models = ModelService(db, secrets, settings, workspaces=workspaces)
    catalog = CatalogService(db, secrets, settings, workspaces, UploadStore(settings), models)
    documents = DocumentService(settings, catalog, models)
    catalog.attach_documents(documents)
    runs = RunService(db, settings, models, workspaces, catalog)
    runs.document_service = documents
    user_rules = UserRules(catalog, workspaces, models)
    assist = AssistService(db, models, workspaces, catalog)
    jobs = JobService(db, settings, models, catalog, workspaces, user_rules=user_rules, assist=assist)
    return Services(settings=settings, models=models, catalog=catalog, jobs=jobs, runs=runs, assist=assist, user_rules=user_rules, documents=documents)


def create_app(settings: Settings | None = None, db: Database | None = None, *, console: bool = True) -> FastAPI:
    settings = settings or get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if level > logging.DEBUG:
        # pyhive 按 INFO 把每条 SQL 全文写进日志（建一次库几十条上千字的统计 SQL，还带表名字段名）；调试级别才放出来
        logging.getLogger("pyhive").setLevel(logging.WARNING)
    install_log_redaction()
    owns_db = db is None
    db = db or get_db(settings.engine_db)
    services = build_services(settings, db)

    async def maintenance() -> None:
        while True:
            await asyncio.sleep(CLEANUP_INTERVAL_S)
            removed = await save_in_pool(services.runs.cleanup)
            if removed:
                log.info("清理了 %d 个过期 run 的事件与结果帧", removed)
            removed_jobs = await save_in_pool(services.jobs.cleanup)
            if removed_jobs:
                log.info("清理了 %d 个过期任务及其事件", removed_jobs)

    def warm_knowledge() -> None:
        """启动后在后台把所有可查询数据源的当前版本打开一遍：第一问、第一次翻页都不再付打开工作区的几秒。"""
        targets = [(s["id"], s["active_version"]) for s in services.catalog.list_sources() if s.get("queryable") and s.get("active_version")]
        if targets:
            opened = services.runs.workspaces.warm(targets, reason="启动")
            log.info("启动预热：%d/%d 个知识库已打开，合计 %.1f 秒", len(opened), len(targets), sum(opened.values()))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_tls(ca_file=settings.tls_ca_file, insecure=settings.tls_insecure, data_dir=settings.data_dir)
        ensure_context()
        loop = asyncio.get_running_loop()
        services.runs.bind_loop(loop)
        interrupted = await run_in_pool("saves", services.runs.recover_on_start)
        if interrupted:
            log.warning("启动时标记 %d 个中断的 run 为失败", interrupted)
        await asyncio.to_thread(services.runs.cleanup)
        await services.jobs.start_async(loop)
        services.assist.start(backfill=not settings.disable_assist_backfill)
        janitor = loop.create_task(maintenance())
        warmup = loop.create_task(finish_pool_task(submit_in_pool("builds", warm_knowledge))) if not settings.disable_startup_warm else None
        documents = getattr(services, 'documents', None)
        if documents is not None:
            documents.start_metadata_detection()
        routes_system.mark_started()
        yield
        dashboards = getattr(services, "dashboard_service", None)
        if dashboards is not None:
            await dashboards.stop()
        janitor.cancel()
        with suppress(asyncio.CancelledError):
            await janitor
        await services.assist.stop()
        await services.jobs.stop()
        await services.runs.stop()
        documents = getattr(services, "documents", None)
        if documents is not None:
            await documents.stop()
        from .hb.http_connections import close_http_connections
        from .hb.database import close_query_pools
        await close_http_connections()
        await run_in_pool("saves", close_query_pools)
        # 先等预热线程收尾再释放：否则它可能在 close_all 之后又打开一个无人释放的工作区
        if warmup is not None:
            with suppress(Exception):
                await finish_pool_task(warmup)
        await run_in_pool("saves", services.runs.workspaces.close_all)
        if owns_db:
            await run_in_pool("saves", close_db)

    app = FastAPI(title="RubikSQL Engine", version=settings.version, lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.services = services
    app.state.source_operations = SourceOperations()

    @app.exception_handler(EngineError)
    async def _engine_error(_: Request, exc: EngineError) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content=engine_error_body(exc))

    @app.exception_handler(HTTPException)
    async def _http_error(_: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, dict) and "error" in exc.detail else {"error": {"code": "http_error", "message": str(exc.detail)}}
        return JSONResponse(status_code=exc.status_code, content=detail)

    @app.exception_handler(Exception)
    async def _unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        error_id = uuid4().hex
        # The matched template excludes query values and path parameter values.
        route = request.scope.get("route")
        operation = getattr(route, "path", None) or "unmatched_route"
        reason = safe_exception_reason(exc)
        log.error("未预期的引擎异常 error_id=%s operation=%s\n%s",
                  error_id, operation, safe_exception_traceback(exc))
        error = EngineError(
            f"服务发生内部错误，请联系管理员并提供错误编号：{error_id}",
            code="internal_error",
            detail={"error_id": error_id, "operation": operation,
                    "exception_type": type(exc).__name__, "reason": reason},
        )
        return JSONResponse(status_code=500, content=engine_error_body(error))

    @app.middleware("http")
    async def _request_id(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        try:
            response = await call_next(request)
        except (EngineError, HTTPException):
            raise
        except Exception as exc:
            # Starlette's outer Exception handler re-raises after responding,
            # which lets the server log the original exception payload again.
            # Handle here as well so only our sanitized full trace is emitted.
            response = await _unexpected_error(request, exc)
        rid = request.headers.get("x-request-id")
        if rid:
            response.headers["X-Request-Id"] = rid
        return response

    for router in (routes_system.router, routes_models.router, routes_catalog.router, routes_runs.router, routes_jobs.router, routes_knowledge.router, routes_admin_diagnoses.router, routes_documents.router, routes_documents.container_router, routes_dashboard.router, routes_dashboards.router):
        app.include_router(router)
    if console:
        mount_console(app, settings.api_token, services.catalog, services.runs.workspaces)
    return app
