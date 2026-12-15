"""`/console/`：HB 原生 Dashboard 挂在前缀下。ASGI 层要求同样的 Bearer（http 与 websocket 都查）；
按 `X-Forwarded-Prefix`（浏览器看到的前缀，web 转发时给）选一份改写过引用的 UI 树，接口路由共用一个服务实例。"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from ..hb.console import ConsoleApps, bind_console_request, reset_console_request
from ..hb.console_ui import CONSOLE_PREFIX, normalize_prefix
from .deps import UNAUTHORIZED, bearer_matches

log = logging.getLogger("rubik_engine.console")


def build_console_app(catalog: Any = None, workspaces: Any = None) -> Any:
    apps = ConsoleApps(catalog, workspaces)

    async def app(scope: dict, receive: Any, send: Any) -> None:
        prefix = CONSOLE_PREFIX
        session_id = None
        workspace_id = None
        if scope["type"] in ("http", "websocket"):
            headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
            prefix = normalize_prefix(headers.get("x-forwarded-prefix"))
            session_id = headers.get("x-rubiksql-session")
            workspace_id = headers.get("x-rubiksql-workspace")
        request_tokens = bind_console_request(session_id, workspace_id)
        try:
            await apps.for_prefix(prefix)(scope, receive, send)
        finally:
            reset_console_request(request_tokens)

    return app


def guard(inner: Any, token: str) -> Any:
    async def app(scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] in ("http", "websocket"):
            headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
            if not bearer_matches(headers.get("authorization", ""), token):
                if scope["type"] == "http":
                    await JSONResponse(status_code=401, content=UNAUTHORIZED)(scope, receive, send)
                else:
                    await send({"type": "websocket.close", "code": 4401})
                return
            # 仅信任通过引擎 Bearer 鉴权的 Web 代理；Node fetch 的 Host 是内部地址。
            # 恢复代理传来的浏览器 Host，保留原始 Origin 交给 HB LocalGuard 校验。
            forwarded_host = headers.get("x-forwarded-host")
            if forwarded_host:
                scope = dict(scope)
                scope["headers"] = [(k, v) for k, v in scope.get("headers", []) if k.lower() != b"host"]
                scope["headers"].append((b"host", forwarded_host.encode()))
        await inner(scope, receive, send)

    return app


def mount_console(app: FastAPI, token: str, catalog: Any = None, workspaces: Any = None) -> None:
    """构造失败只记 warning，不影响主服务。"""
    try:
        app.mount(CONSOLE_PREFIX, guard(build_console_app(catalog, workspaces), token))
    except Exception as exc:  # noqa: BLE001
        log.warning("未能挂载 HeavenBase Dashboard：%s", exc)
