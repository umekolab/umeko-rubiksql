"""Run explicitly edited dashboard SQL through the existing product SQL guard and tools."""
from __future__ import annotations

import asyncio
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..concurrency.pools import finish_pool_task, save_in_pool, submit_in_pool
from ..errors import EngineError, Unprocessable, ValidationError
from .policy import parse_policies
from .tools import ToolRunner


async def execute_dashboard_sql(service, body: dict[str, Any]) -> dict[str, Any]:
    """Trusted web boundary supplies a fresh source/table policy; this does not call a model."""
    project_id, source_id = body["project_id"], body["source_id"]
    sql = body["sql"].strip()
    if not sql:
        raise ValidationError("SQL 不能为空")
    def prepare_policy():
        service.catalog.get_project(project_id)
        if not any(row["id"] == source_id and row["queryable"] for row in service.catalog.list_sources(project_id)):
            raise Unprocessable("数据源不存在、不属于该项目或尚未就绪", code="source_not_ready")
        policies = parse_policies(body.get("table_policy"))
        # Require an explicit source policy even for admins; callers must never rely on a missing policy granting all.
        if policies is None or source_id not in policies:
            raise ValidationError("缺少当前数据源的表权限策略")
        return policies
    policies = await save_in_pool(prepare_policy)
    opening = submit_in_pool("tools", service._open_scope, [source_id], None, policies)
    try:
        scope = await finish_pool_task(opening)
    except asyncio.CancelledError:
        scope = opening.result()
        await save_in_pool(scope.dispose)
        raise
    runner = None
    try:
        settings = service.settings
        runner = ToolRunner(scope, lambda _: [], model_rows=settings.model_rows,
                            frame_max_rows=settings.frame_max_rows, frame_max_bytes=settings.frame_max_bytes,
                            owner=body.get("owner_key") or "", proposals=False)
        outcome = await runner.call("run_sql_base", {"db_id": source_id, "sql": sql})
        if not outcome.ok:
            message = outcome.summary or "SQL 执行失败"
            code = outcome.error or "sql_error"
            raise EngineError(message, code=code) if code == "source_unreachable" else DashboardSqlError(message, code=code)
        if not outcome.frame_id or outcome.frame_id not in runner.frames:
            raise DashboardSqlError("SQL 没有返回可显示的结果", code="sql_result_missing")
        await runner.complete_sql_results(frame_ids=[outcome.frame_id])
        await runner.wait_frame_saves()
        frame = runner.frames[outcome.frame_id]

        def read_saved():
            with tempfile.TemporaryDirectory(prefix="rubik-dashboard-sql-") as directory:
                saved = runner.result_pages.materialize_input(frame.result_id, Path(directory), max_bytes=None)
                with Path(saved["path"]).open(encoding="utf-8") as file:
                    return [json.loads(line) for line in file]

        result = asdict(frame)
        if frame.result_id and (frame.truncated or frame.rows_truncated or frame.truncated_cells):
            rows = await finish_pool_task(asyncio.create_task(asyncio.to_thread(read_saved)))
            result.update(rows=rows, truncated_cells=0, frame_payload_limit_reached=False,
                          rows_truncated=len(rows) < frame.row_count,
                          truncated=bool(frame.possibly_truncated or not frame.row_count_exact or len(rows) < frame.row_count))
        return {"frame": result}
    finally:
        try:
            if runner is not None:
                async def close_runner():
                    try:
                        await runner.threads.drain()
                    finally:
                        await save_in_pool(runner.close)
                await finish_pool_task(asyncio.create_task(close_runner()))
        finally:
            await save_in_pool(scope.dispose)


class DashboardSqlError(EngineError):
    status = 400
