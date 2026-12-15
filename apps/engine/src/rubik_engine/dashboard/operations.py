"""Durable operation identity and event delivery; dashboard computation stays in service.

An operation owns its producer. Subscribers own only their EventLog subscription.
Payloads are stored untouched and replayed through the same dashboard renderer.
"""
from __future__ import annotations

import asyncio
from contextlib import aclosing
from uuid import uuid4

from ..concurrency.pools import save_in_pool
from ..errors import Conflict, NotFound
from ..storage.db import dumps, loads, now_iso
from ..storage.events import EventLog, EventTable

TERMINAL = {"dashboard.complete", "dashboard.error", "dashboard.awaiting_confirmation", "dashboard.cancelled"}
SHAPE = EventTable("dashboard_operation_events", "operation_id", "type", ("event_at", "operation_kind"),
                   lambda event: event["type"] in TERMINAL or event["type"] == "dashboard.plan" and event.get("operation_kind") == "plan")

class _OperationAlreadyEnded(Exception):
    pass


class DashboardOperations:
    def __init__(self, service):
        self.service = service
        self.db = service.services.catalog.db
        self.events = EventLog(self.db, SHAPE)
        self.tasks = {}
        # Retain prior evidence after restart; never silently repeat model work.
        for row in self.db.query("SELECT id FROM dashboard_operations WHERE status='running'"):
            self._append(row["id"], {"type": "dashboard.error", "payload": {
                "code": "dashboard_interrupted", "message": "看板服务已重启，已完成内容保留，请重新发起未完成的操作。"}})

    def _append(self, operation_id, event):
        kind, payload = event["type"], event["payload"]
        operation_kind = self.db.one("SELECT kind FROM dashboard_operations WHERE id=?", (operation_id,))["kind"]
        terminal = kind in TERMINAL or kind == "dashboard.plan" and operation_kind == "plan"
        status = "cancelled" if kind == "dashboard.cancelled" else "failed" if kind == "dashboard.error" else "done" if terminal else "running"
        def update(cur):
            cur.execute("UPDATE dashboard_operations SET status=?,finished_at=? WHERE id=? AND status='running'",
                        (status, now_iso() if status != "running" else None, operation_id))
            if not cur.rowcount:
                raise _OperationAlreadyEnded
        try:
            self.events.append(operation_id, kind, payload, event_at=event.get("at", now_iso()), operation_kind=operation_kind, before_write=update)
        except _OperationAlreadyEnded:
            # A cancellation racing with an already committed version may
            # not append a second terminal event or change the version state.
            return

    def get(self, operation_id, owner_key):
        row = self.db.one("SELECT * FROM dashboard_operations WHERE id=? AND owner_key=?", (operation_id, owner_key))
        if not row:
            raise NotFound("看板任务不存在")
        return {"id": row["id"], "kind": row["kind"], "status": row["status"],
                "conversation_id": row["conversation_id"], "message_id": row["message_id"],
                "created_at": row["created_at"], "finished_at": row["finished_at"],
                "request": loads(row["request_json"], {}), "history": loads(row["history_json"], None),
                "last_seq": self.events.last_seq(operation_id)}

    def latest(self, owner_key, conversation_id):
        row = self.db.one("SELECT id FROM dashboard_operations WHERE owner_key=? AND conversation_id=? ORDER BY created_at DESC,rowid DESC LIMIT 1", (owner_key, conversation_id))
        return self.get(row["id"], owner_key) if row else None

    async def start(self, kind, body, *, operation_id=None, conversation_id=None, message_id=None, history=None):
        self.events.bind_loop(asyncio.get_running_loop())
        operation_id = operation_id or uuid4().hex
        owner = body.get("owner_key") or ""
        def admit():
            with self.db.tx() as cur:
                old = cur.execute("SELECT owner_key FROM dashboard_operations WHERE id=?", (operation_id,)).fetchone()
                if old:
                    if old["owner_key"] != owner:
                        raise NotFound("看板任务不存在")
                    return False
                if conversation_id and cur.execute("SELECT id FROM dashboard_operations WHERE owner_key=? AND conversation_id=? AND status='running'", (owner, conversation_id)).fetchone():
                    raise Conflict("这个会话已有看板任务正在运行")
                cur.execute("INSERT INTO dashboard_operations(id,owner_key,conversation_id,message_id,kind,status,request_json,history_json,created_at) VALUES(?,?,?,?,?,'running',?,?,?)",
                            (operation_id, owner, conversation_id, message_id, kind, dumps(body), dumps(history) if history is not None else None, now_iso()))
            return True
        admitted = await save_in_pool(admit)
        if admitted:
            task = asyncio.create_task(self._produce(operation_id, kind, body))
            self.tasks[operation_id] = task
            task.add_done_callback(lambda done: self.tasks.pop(operation_id, None))
        return await save_in_pool(self.get, operation_id, owner)

    async def _produce(self, operation_id, kind, body):
        try:
            async with aclosing(self.service.events(kind, body)) as stream:
                async for event in stream:
                    await save_in_pool(self._append, operation_id, event)
        except asyncio.CancelledError:
            await save_in_pool(self._append, operation_id, {"type": "dashboard.cancelled", "payload": {}})
        except Exception as exc:
            from ..sources.redact import public_error
            await save_in_pool(self._append, operation_id, {"type": "dashboard.error", "payload": {
                "code": "dashboard_failed", "message": public_error(exc)}})

    async def subscribe(self, operation_id, owner_key, after=0):
        meta = await save_in_pool(self.get, operation_id, owner_key)
        if meta["status"] != "running" and after >= meta["last_seq"]:
            return
        async with aclosing(self.events.subscribe(operation_id, after)) as stream:
            async for event in stream:
                stamp = event.get("event_at")
                yield {key: value for key, value in event.items() if key not in {"event_at", "operation_kind"}} | ({"at": stamp} if stamp else {})

    async def cancel(self, operation_id, owner_key):
        meta = await save_in_pool(self.get, operation_id, owner_key)
        task = self.tasks.get(operation_id)
        if task and meta["status"] == "running":
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if (await save_in_pool(self.get, operation_id, owner_key))["status"] == "running":
                await save_in_pool(self._append, operation_id, {"type": "dashboard.cancelled", "payload": {}})
        return await save_in_pool(self.get, operation_id, owner_key)

    async def stop(self):
        if self.tasks:
            await asyncio.gather(*tuple(self.tasks.values()), return_exceptions=True)


def dashboard_operations(svc):
    from .service import dashboard_service
    service = dashboard_service(svc)
    if not hasattr(service, "operations"):
        service.operations = DashboardOperations(service)
    return service.operations
