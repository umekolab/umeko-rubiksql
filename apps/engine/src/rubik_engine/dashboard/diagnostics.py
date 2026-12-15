"""Opt-in dashboard model capture using the existing run diagnostic storage."""

from __future__ import annotations

import asyncio
from contextlib import aclosing
from contextvars import ContextVar
from time import perf_counter
from uuid import uuid4

from ..concurrency.pools import save_in_pool
from ..hb.model_diagnostics import DiagnosticClient
from ..storage.db import dumps, now_iso


class _StreamOptions:
    """Forward call-specific options without changing the shared diagnostic client."""

    def __init__(self, client):
        self.client = client
        self.options = ContextVar(f"dashboard_diagnostic_options_{id(self)}", default=None)

    def stream(self, messages, *, tools, system):
        return self.client.stream(messages, tools=tools, system=system, **(self.options.get() or {}))


class _DashboardDiagnosticClient:
    def __init__(self, session):
        self.session = session
        self.forward = _StreamOptions(session.client)
        self.diagnostic = DiagnosticClient(self.forward, session.run_id, session.records.append, session.raw_records.append)

    def __getattr__(self, name):
        return getattr(self.forward.client, name)

    async def stream(self, messages, *, tools, system, **kwargs):
        # None retains ChatClient's normal default and remains compatible with
        # clients that only support the original tools/system signature.
        options = {key: value for key, value in kwargs.items() if key != "tool_choice" or value is not None}
        token = self.forward.options.set(options)
        try:
            async with aclosing(self.diagnostic.stream(messages, tools=tools, system=system)) as stream:
                async for chunk in stream:
                    yield chunk
        except (asyncio.CancelledError, GeneratorExit):
            self.session.interrupted = True
            raise
        finally:
            self.forward.options.reset(token)
            # Collector.next_attempt already split every physical HTTP retry.
            # Storage is awaited outside the event loop, including cancellation.
            await self.session.flush()


class DashboardDiagnosticSession:
    def __init__(self, client, runs=None, run_id=None, scope=None):
        self.client, self.runs, self.run_id = client, runs, run_id
        self.records, self.raw_records = [], []
        self.started = perf_counter()
        self.finished = False
        self.interrupted = False
        self.scope = scope

    async def flush(self):
        if self.runs is None or not (self.records or self.raw_records):
            return
        records, raw_records = self.records[:], self.raw_records[:]
        self.records.clear()
        self.raw_records.clear()

        def save():
            for record in records:
                self.runs._save_diagnostic(record)
            for record in raw_records:
                self.runs._save_raw_diagnostic(record)

        await save_in_pool(save)

    async def finish(self, success: bool, *, recovery: dict | None = None):
        if self.runs is None or self.finished:
            return
        status = "done" if success and not self.interrupted else "failed"
        try:
            await self.flush()
        except BaseException:
            status = "failed"
            raise
        finally:
            elapsed = max(0, round((perf_counter() - self.started) * 1000))
            if recovery is None:
                await save_in_pool(self.runs.db.execute,
                    "UPDATE runs SET status=?,finished_at=?,elapsed_ms=? WHERE id=?",
                    (status, now_iso(), elapsed, self.run_id))
            else:
                await save_in_pool(self.runs.db.execute,
                    "UPDATE runs SET status=?,finished_at=?,elapsed_ms=?,scope_json=? WHERE id=?",
                    (status, now_iso(), elapsed, dumps({**(self.scope or {}), "planning_recovery": recovery}), self.run_id))
            self.finished = True


async def start_diagnostics(services, request, model, client, *, operation: str, run_id: str | None = None):
    """Create metadata for this real dashboard operation, never a web Q&A run.

    Callers close their model stream and await finish(success) in finally. The
    enabled session records each actual model exchange with shared Collector
    retry semantics; disabled sessions neither access services nor wrap clients.
    """
    if request.get("diagnostics") is not True:
        return DashboardDiagnosticSession(client)
    runs = services.runs
    identity = run_id or f"dashboard-{uuid4().hex}"
    reference = request.get("client_ref") or identity
    scope = {"source_ids": list(request.get("source_ids") or []), "operation": operation, "diagnostics": True}
    if request.get("owner_key"):
        scope["owner"] = request["owner_key"]
    created = now_iso()
    session = DashboardDiagnosticSession(client, runs, identity, scope)
    try:
        await save_in_pool(
            runs.db.execute,
            "INSERT INTO runs(id,project_id,scope_json,chat_model_id,question,history_json,status,created_at,started_at,client_ref,served_model) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (identity, request.get("project_id") or "", dumps(scope), model.id,
             request.get("question") or request.get("instruction") or "", "[]", "running", created, created, reference, None),
        )
    except asyncio.CancelledError:
        # save_in_pool joins an already-submitted insert before raising. Finish
        # its metadata even when cancellation prevents returning this session.
        await session.finish(success=False)
        raise
    session.client = _DashboardDiagnosticClient(session)
    return session
