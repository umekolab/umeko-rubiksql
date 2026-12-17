"""知识库表格看板：DashboardAPI 从引擎目录读取活动版本，按前缀构造 ASGI app。

`api/console.py` 只做前缀分发与 Bearer 守卫，不接触 heavenbase；HB 的看板接口有变化时只改这里。
"""

from __future__ import annotations

import contextvars
import threading
import warnings
from functools import wraps
from typing import Any

from rubiksql_hb.query_policy import validate_query_spec

from .console_ui import PrefixedUiCache

_console_session = contextvars.ContextVar("rubik_console_session", default="default")
_console_workspace = contextvars.ContextVar("rubik_console_workspace", default=None)


class _QueryPolicy:
    """Apply the product reducer contract to the native dashboard assistant too."""

    @staticmethod
    def _checked_query(tool: Any) -> Any:
        @wraps(tool)
        def checked(entity: str, spec: Any = None) -> Any:
            validate_query_spec(spec)
            return tool(entity, spec)
        return checked

    def _assist_query_tool(self, *args: Any, **kwargs: Any) -> Any:
        return self._checked_query(super()._assist_query_tool(*args, **kwargs))

    def _assist_explain_tool(self, *args: Any, **kwargs: Any) -> Any:
        return self._checked_query(super()._assist_explain_tool(*args, **kwargs))

    def _assist_python_tools(self, workspace: Any = None) -> list[Any]:
        return []  # Product users never need the optional in-process Python tools.


def bind_console_request(session_id: str | None, workspace_id: str | None) -> tuple[Any, Any]:
    """把当前请求绑定到 Web 会话和页面选中的工作区；直连时保留单会话行为。"""
    return _console_session.set(session_id or "default"), _console_workspace.set(workspace_id)


def reset_console_request(tokens: tuple[Any, Any]) -> None:
    _console_session.reset(tokens[0])
    _console_workspace.reset(tokens[1])


def source_dashboard(catalog: Any, workspaces: Any) -> Any:
    """让看板读取引擎活动知识库，不依赖 HB 的全局工作区注册。"""
    from heavenbase.api import DashboardAPI

    from ..knowledge.versions import workspace_id

    class SourceDashboard(_QueryPolicy, DashboardAPI):
        def __init__(self) -> None:
            super().__init__()
            self._source_ids: dict[str, str] = {}
            self._leases: dict[str, tuple[str, int]] = {}

        def _selected_source(self, sources: list[dict[str, Any]]) -> str | None:
            requested = _console_workspace.get()
            if requested:
                source = next(
                    (s for s in sources if requested == workspace_id(s["id"], s["active_version"])
                     or requested.startswith(f"{s['id']}-v")),
                    None,
                )
                if source is not None:
                    self._source_ids[_console_session.get()] = source["id"]
                    return source["id"]
                raise ValueError("知识库未就绪或版本已更新，请刷新数据源列表")
            return self._source_ids.get(_console_session.get())

        def workspaces(self) -> list[dict[str, Any]]:
            sources = [s for s in catalog.list_sources() if s["active_version"] is not None]
            with self._workspace_lock:
                source_id = self._selected_source(sources)
            return [{
                "id": workspace_id(s["id"], s["active_version"]),
                "name": s["name"],
                "active": s["id"] == source_id or (source_id is None and i == 0),
                "open": s["id"] == source_id,
            } for i, s in enumerate(sources)]

        def open(self, ws_id: str) -> dict[str, Any]:
            with self._workspace_lock:
                source = next((s for s in catalog.list_sources() if s["active_version"] is not None
                               and workspace_id(s["id"], s["active_version"]) == ws_id), None)
                if source is None:
                    raise ValueError("知识库未就绪或版本已更新，请刷新数据源列表")
                session_id = _console_session.get()
                previous = self._source_ids.get(session_id)
                self._source_ids[session_id] = source["id"]
                try:
                    old = self._leases.pop(session_id, None)
                    if old is not None:
                        workspaces.release(*old)
                    wrapped, _ = workspaces.open(source["id"], source["active_version"], expected_dimension=None, lease=True)
                    self._leases[session_id] = (source["id"], source["active_version"])
                    self.ws, self.ws_id = wrapped._ws, wrapped.id
                    workspace = self.ws
                    return {"ws_id": workspace.id, **workspace.health()}
                except Exception:
                    if previous is None:
                        self._source_ids.pop(session_id, None)
                    else:
                        self._source_ids[session_id] = previous
                    raise

        def _open_ws(self) -> Any:
            with self._workspace_lock:
                sources = [s for s in catalog.list_sources() if s["active_version"] is not None]
                source_id = self._selected_source(sources)
                if source_id is None:
                    raise ValueError("请先选择一个已完成初始化的数据源")
                source = next((s for s in sources if s["id"] == source_id), None)
                if source is None:
                    self._source_ids.pop(_console_session.get(), None)
                    raise ValueError("数据源尚未完成初始化或已被删除")
                # 使用与问答相同的版本目录、后端路径及实体定义；缓存淘汰后也可重新打开。
                session_id = _console_session.get()
                current = self._leases.get(session_id)
                target = (source["id"], source["active_version"])
                if current != target:
                    if current is not None:
                        workspaces.release(*current)
                    wrapped, _ = workspaces.open(source["id"], source["active_version"], expected_dimension=None, lease=True)
                    self._leases[session_id] = target
                    self.ws, self.ws_id = wrapped._ws, wrapped.id
                else:
                    # Keep the lease acquired when this session selected the source.
                    return self.ws
                self.ws, self.ws_id = wrapped._ws, wrapped.id
                return self.ws

        def remove_workspace(self, ws_id: str) -> dict[str, Any]:
            raise ValueError("请在 RubikSQL 的项目与数据源页面管理数据源")

    return SourceDashboard()


class ConsoleApps:
    """前缀 → 数据查询 app（共用知识库选择，不同的 static_dir）。"""

    def __init__(self, catalog: Any = None, workspaces: Any = None) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from heavenbase.api import DashboardAPI

            class ProductDashboard(_QueryPolicy, DashboardAPI):
                pass

            self._service = source_dashboard(catalog, workspaces) if catalog is not None else ProductDashboard()
        self._ui = PrefixedUiCache()
        self._apps: dict[str, Any] = {}
        self._lock = threading.Lock()

    def for_prefix(self, prefix: str) -> Any:
        with self._lock:
            app = self._apps.get(prefix)
            if app is None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    from heavenbase.api import build_app

                    app = build_app(api=self._service, allowed_hosts=None, static_dir=str(self._ui.get(prefix)))
                    _offload_sync_responses(app, self._service)
                self._apps[prefix] = app
                # 与 UI 缓存同样的上限：UI 目录被淘汰后对应的 app 也不再保留
                for stale in [p for p in self._apps if p not in self._ui.prefixes()]:
                    self._apps.pop(stale, None)
            return app


def _offload_sync_responses(app, service):
    """Keep native synchronous operations and response config reads off-loop.

    HB already uses the framework pool for service calls. Its response JSON
    serializer also reads configuration, so retain that same worker boundary
    through validation and serialization. Streaming/async endpoints stay native.
    """
    import inspect
    from heavenbase.api import http
    from heavenbase.api.models import DASHBOARD_OPERATIONS
    from starlette.concurrency import run_in_threadpool
    from starlette.routing import request_response

    def endpoint(operation, function):
        def execute(arguments):
            try:
                result = function(**arguments)
            except KeyError as error:
                return http._json({"error": str(error.args[0] if error.args else error)}, status_code=404)
            except http._pydantic_validation_error() as error:
                return http._json({"error": http._validation_message(error)}, status_code=400)
            except (TypeError, ValueError) as error:
                return http._json({"error": str(error)}, status_code=400)
            except RuntimeError as error:
                return http._json({"error": str(error)}, status_code=500)
            try:
                payload = operation.response_model.model_validate(result).model_dump(mode="json", by_alias=True)
            except http._pydantic_validation_error() as error:
                raise RuntimeError(f"{operation.operation_id} produced an invalid response: {http._validation_message(error)}") from error
            return http._json(payload)

        async def call(request):
            try:
                arguments = await http._operation_arguments(request, operation)
            except http._pydantic_validation_error() as error:
                return await run_in_threadpool(http._json, {"error": http._validation_message(error)}, status_code=400)
            except (TypeError, ValueError) as error:
                return await run_in_threadpool(http._json, {"error": str(error)}, status_code=400)
            except KeyError as error:
                return await run_in_threadpool(http._json, {"error": str(error.args[0] if error.args else error)}, status_code=404)
            except RuntimeError as error:
                return await run_in_threadpool(http._json, {"error": str(error)}, status_code=500)
            return await run_in_threadpool(execute, arguments)
        return call

    operations = {operation.operation_id: operation for operation in DASHBOARD_OPERATIONS if not operation.stream}
    for route in app.routes:
        operation = operations.get(getattr(route, "name", None))
        if operation is not None:
            function = getattr(service, operation.service_method)
            if not inspect.iscoroutinefunction(function) and not inspect.isasyncgenfunction(function):
                route.endpoint = endpoint(operation, function)
                route.app = request_response(route.endpoint)
