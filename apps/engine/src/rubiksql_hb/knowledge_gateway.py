"""Stable MCP transport with generation-pinned, naturally drained workers.

Every question owns one worker from begin through end. Activation routes new
questions to the new release immediately; existing questions retain their own
release until completion or configured timeout. A transport alone never pins a
generation. Idle provider clients are never retained after a question ends.

Before one logical question, send ``rubiksql/question/open`` with ``session_id``
and ``db_id``; the result contains ``release: {slot, version}`` and the remaining
``question_timeout_seconds``. Supply the same session ID in
every subsequent request's ``_meta["rubiksql.io/knowledge-session"]`` (including
``tools/list``), then send ``rubiksql/question/close`` with the original IDs.
Open/close are MCP protocol methods, not model-visible tools. A successful close
acknowledges child teardown and lease release. The front connection stays open.
Use a unique session ID for each question. Await OPEN before sending CLOSE;
the application adapter preserves that ordering even when its caller cancels.

Untagged knowledge requests are rejected. ``rubiksql/questions/status`` reports
this gateway's live questions without source names, question text or credentials.
The question timeout requests cancellation, but leases are retained until actual
child exit; a cancellation-resistant process is observable, never silently freed.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
from uuid import uuid4

from mcp import ClientSession, types
from mcp.client.stdio import StdioServerParameters
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.shared.message import SessionMessage
import anyio
from pydantic import ConfigDict, Field

from .publication import Release
from .publication_runtime import PublicationConfig

CONFIG_ENV = "RUBIKSQL_PUBLICATION_CONFIG"
SESSION_META = "rubiksql.io/knowledge-session"
OPEN_METHOD = "rubiksql/question/open"
CLOSE_METHOD = "rubiksql/question/close"
STATUS_METHOD = "rubiksql/questions/status"


class _QuestionParams(types.RequestParams):
    session_id: str = Field(alias="session_id", min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")
    db_id: str = Field(alias="db_id", min_length=1, max_length=1024)


class _WireResult(types.Result):
    """Retain the complete native result instead of dropping protocol fields."""

    model_config = ConfigDict(extra="allow")


@dataclass(frozen=True)
class _Question:
    session: QuestionSession
    db_id: str
    fingerprint: str


_QUESTION: ContextVar[_Question | None] = ContextVar("rubiksql_online_question", default=None)


class QuestionSession:
    """Inject one runtime-owned question pin without changing tool arguments.

    Args:
        session (ClientSession): Stable outer MCP connection.
        session_id (str): Id returned/accepted by the gateway begin operation.

    Notes:
        Instances are owned by `online_question`; do not retain one after that
        context exits or use it to begin a different business question.
    """

    def __init__(self, session: ClientSession, session_id: str) -> None:
        self.session = session
        self.session_id = session_id
        self._listed = False

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        """Call any tool with this question's protocol-level pin.

        Args:
            name (str): Unmodified MCP tool name.
            arguments (dict[str, Any] | None): Unmodified tool arguments.
            **kwargs (Any): Native MCP call options, including `_meta` via `meta`.

        Returns:
            Any: The native MCP result without content conversion.

        Raises:
            ValueError: Caller metadata tries to replace the question pin.
        """
        metadata = dict(kwargs.pop("meta", None) or {})
        if metadata.get(SESSION_META, self.session_id) != self.session_id:
            raise ValueError("MCP metadata cannot replace the active question pin")
        metadata[SESSION_META] = self.session_id
        # Native ClientSession lazily lists unknown tool output schemas after a
        # call. Prime that cache through this adapter, so its implicit fallback
        # cannot issue an untagged catalog request after the question ends.
        if not self._listed:
            await self.list_tools()
        return await self.session.call_tool(name, arguments, meta=metadata, **kwargs)

    async def list_tools(self, *, params: types.PaginatedRequestParams | None = None) -> types.ListToolsResult:
        """List the same generation's tools while preserving cursor and metadata.

        Args:
            params (PaginatedRequestParams | None): Native pagination options.

        Returns:
            ListToolsResult: Native tool schemas, unchanged.
        """
        params = types.PaginatedRequestParams() if params is None else params.model_copy(deep=True)
        metadata = dict(params.meta or {})
        if metadata.get(SESSION_META, self.session_id) != self.session_id:
            raise ValueError("MCP metadata cannot replace the active question pin")
        params.meta = {**metadata, SESSION_META: self.session_id}
        result = await self.session.list_tools(params=params)
        self._listed = True
        return result


def online_fingerprint(db_id: str) -> str | None:
    """Return this question's immutable release identity, never ambient ACTIVE.

    Args:
        db_id (str): Source whose question is currently running.

    Returns:
        str | None: Pinned identity, or `None` outside online question scope.

    Raises:
        ValueError: A nested operation changes the question's source.
    """
    question = _QUESTION.get()
    if question is None:
        return None
    if question.db_id != db_id:
        raise ValueError("one online question cannot change its source")
    return question.fingerprint


@asynccontextmanager
async def online_question(session: ClientSession | QuestionSession, db_id: str) -> AsyncIterator[ClientSession | QuestionSession]:
    """Pin one complete business question, including nested candidates and judge.

    Args:
        session (ClientSession | QuestionSession): Stable gateway connection.
        db_id (str): Source shared by every step of this question.

    Yields:
        ClientSession | QuestionSession: Generation-bound adapter in online mode;
            the unchanged session when online publication is not configured.

    Raises:
        ValueError: A nested question changes its source or MCP connection.
        RuntimeError: The gateway returns an invalid publication identity.

    Notes:
        The finalizer closes the backend worker before returning. A newer active
        release does not change this question. No model or embedding call occurs here.
    """
    current = _QUESTION.get()
    if current is not None:
        if current.db_id != db_id or session not in (current.session, current.session.session):
            raise ValueError("nested online work must reuse the same source and MCP connection")
        yield current.session
        return
    if CONFIG_ENV not in os.environ:
        yield session
        return
    if isinstance(session, QuestionSession):
        raise ValueError("question session is no longer owned by an active context")
    session_id = uuid4().hex
    params = _QuestionParams(session_id=session_id, db_id=db_id)
    budget = float(os.environ.get("RUBIKSQL_SESSION_START_TIMEOUT_SEC", "180"))
    if not 0 < budget < float("inf"):
        raise ValueError("gateway session startup timeout must be finite and positive")
    opening = asyncio.create_task(session.send_request(
        types.Request(method=OPEN_METHOD, params=params), _WireResult,
        request_read_timeout_seconds=budget,
    ))
    token = None
    try:
        response = await asyncio.shield(opening)
        payload = response.model_dump(by_alias=True, exclude_none=True)
        release = payload.get("release")
        try:
            if not isinstance(release, dict) or set(release) != {"slot", "version"}:
                raise ValueError("invalid release fields")
            Release(**release)
        except (ValueError, TypeError) as error:
            raise RuntimeError("gateway returned an invalid pinned release") from error
        adapter = QuestionSession(session, session_id)
        identity = {"release": release, "source_id": db_id, "publication": str(Path(os.environ[CONFIG_ENV]).resolve())}
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        token = _QUESTION.set(_Question(adapter, db_id, fingerprint))
        timeout = payload.get("question_timeout_seconds")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout < float("inf"):
            raise RuntimeError("gateway returned an invalid question timeout")
        timer = asyncio.timeout(timeout)
        try:
            async with timer:
                yield adapter
        except TimeoutError:
            if timer.expired():
                raise TimeoutError("knowledge question exceeded its configured total timeout") from None
            raise
    finally:
        # OPEN may have reached the gateway even if its response was cancelled
        # or lost. Its owned request must settle before CLOSE, so teardown cannot
        # race a delayed OPEN and requires no unbounded closed-ID history.
        async def finish() -> None:
            try:
                await opening
            except (Exception, asyncio.CancelledError):
                pass  # An uncertain OPEN still requires an idempotent CLOSE.
            await session.send_request(types.Request(method=CLOSE_METHOD, params=params), _WireResult)

        cleanup = asyncio.create_task(finish())
        try:
            await asyncio.shield(cleanup)
        finally:
            if token is not None:
                _QUESTION.reset(token)


@asynccontextmanager
async def _worker_stdio(parameters: StdioServerParameters, owner: _Worker) -> AsyncIterator[Any]:
    """Relay this owned worker's MCP lines and confirm exit without SDK auto-kill."""
    process = await asyncio.create_subprocess_exec(
        parameters.command, *parameters.args, env=parameters.env, cwd=parameters.cwd,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        limit=128 * 1024 * 1024,
    )
    owner.process = process
    incoming, read = anyio.create_memory_object_stream[SessionMessage | Exception](0)
    write, outgoing = anyio.create_memory_object_stream[SessionMessage](0)

    async def receive() -> None:
        async with incoming:
            while line := await process.stdout.readline():
                try:
                    message = SessionMessage(types.jsonrpc_message_adapter.validate_json(line, by_name=False))
                except ValueError as error:
                    message = error
                try:
                    await incoming.send(message)
                except (anyio.ClosedResourceError, anyio.BrokenResourceError):
                    # Continue draining stdout until the child really exits.
                    pass

    async def send() -> None:
        try:
            async with outgoing:
                async for message in outgoing:
                    process.stdin.write((message.message.model_dump_json(by_alias=True, exclude_unset=True) + "\n").encode())
                    await process.stdin.drain()
        except (BrokenPipeError, ConnectionError):
            await incoming.aclose()

    reader = asyncio.create_task(receive())
    writer = asyncio.create_task(send())
    try:
        yield read, write
    finally:
        write.close()
        read.close()
        await writer
        process.stdin.close()
        try:
            await process.stdin.wait_closed()
        except (BrokenPipeError, ConnectionError):
            pass
        await process.wait()
        await reader


class _Worker:
    """Own a child session and the shared slot lock until transport teardown."""

    def __init__(self, config: PublicationConfig, config_path: Path) -> None:
        self.config = config
        self.config_path = config_path
        self.release: Release | None = None
        self.session: ClientSession | None = None
        self.process: asyncio.subprocess.Process | None = None
        self.started = time.monotonic()
        self.deadline = self.started + config.lifecycle.question_timeout_seconds
        self.draining_since: float | None = None
        self.warning_sent = False
        self.expired = False
        self.termination_requested = False
        self.requests: set[asyncio.Task[Any]] = set()
        self.ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self.stop = asyncio.Event()
        self.idle = asyncio.Event()
        self.idle.set()
        self.calls = 0
        self.closing = False
        self.failure: Exception | None = None
        self.teardown: asyncio.Task[None] | None = None
        self.timeout_task: asyncio.Task[None] | None = None
        self.task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        try:
            with self.config.publication().pin() as release:
                self.release = release
                command = [
                    sys.executable, "-m", "rubiksql_hb.knowledge_gateway", "worker",
                    "--config", str(self.config_path), "--slot", release.slot, "--version", release.version,
                ]
                try:
                    async with _worker_stdio(StdioServerParameters(
                        command=command[0], args=command[1:], env=self.config.environment(release),
                    ), self) as streams:
                        async with ClientSession(*streams) as session:
                            self.session = session
                            budget = float(os.environ.get("RUBIKSQL_SESSION_START_TIMEOUT_SEC", "180"))
                            if not 0 < budget < float("inf"):
                                raise ValueError("gateway session startup timeout must be finite and positive")
                            await asyncio.wait_for(session.initialize(), timeout=budget)
                            self.ready.set_result(None)
                            await self.stop.wait()
                except Exception as error:
                    self.failure = error
                    if not self.ready.done():
                        self.ready.set_exception(error)
                    # A dead child does not end a logical question: its model may
                    # still be reasoning over A. Keep the parent pin until end.
                    await self.stop.wait()
                    raise
        except BaseException as error:
            if not self.ready.done():
                self.ready.set_exception(error)
            raise

    @asynccontextmanager
    async def calling(self) -> AsyncIterator[ClientSession]:
        if self.closing:
            raise RuntimeError("knowledge session is closing")
        await asyncio.shield(self.ready)
        if self.closing or self.session is None:
            raise RuntimeError("knowledge session is closing")
        if self.failure is not None:
            raise RuntimeError("knowledge session worker failed; end this question") from self.failure
        self.calls += 1
        task = asyncio.current_task()
        self.requests.add(task)
        self.idle.clear()
        try:
            yield self.session
        finally:
            self.calls -= 1
            self.requests.discard(task)
            if not self.calls:
                self.idle.set()

    async def close(self) -> None:
        self.closing = True
        await self.idle.wait()
        self.stop.set()
        await self.task


class KnowledgeGateway:
    """Serve a stable MCP connection backed by explicitly pinned worker lifetimes.

    Args:
        config (PublicationConfig): Validated publication deployment and lifecycle limits.
        config_path (str | Path): Absolute config path passed to child workers.
    """

    def __init__(self, config: PublicationConfig, config_path: str | Path) -> None:
        self.config = config
        self.config_path = Path(config_path).resolve()
        self.workers: dict[str, _Worker] = {}
        self.sources: dict[str, str] = {}
        self.maintenance_stop = asyncio.Event()
        self.cleanup_lock = asyncio.Lock()
        self.cleanup_task: asyncio.Task[None] | None = None
        self.last_cleanup: dict[str, Any] | None = None
        self.warned_retired: set[str] = set()
        self.stale_warning_sent = False

    async def _open(self, session_id: str, db_id: str = "") -> _Worker:
        worker = self.workers.get(session_id)
        if worker is not None and self.sources[session_id] != db_id:
            raise ValueError("knowledge session cannot change its source")
        if worker is not None and worker.closing:
            raise ValueError("knowledge session is closing")
        if worker is None:
            worker = _Worker(self.config, self.config_path)
            self.workers[session_id] = worker
            self.sources[session_id] = db_id
            worker.timeout_task = asyncio.create_task(self._expire_after(session_id, worker))
        try:
            await asyncio.shield(worker.ready)
            if worker.expired:
                raise TimeoutError("knowledge question timed out during startup")
        except BaseException:
            await self._close(session_id)
            raise
        return worker

    @staticmethod
    def _event(event: str, **fields: Any) -> None:
        print(json.dumps({"event": event, **fields}, sort_keys=True), file=sys.stderr, flush=True)

    async def _expire_after(self, session_id: str, worker: _Worker) -> None:
        await asyncio.sleep(max(0, worker.deadline - time.monotonic()))
        worker.expired = True
        worker.closing = True
        self._event("knowledge_question_timeout", question_id=hashlib.sha256(session_id.encode()).hexdigest()[:16])
        for task in tuple(worker.requests):
            task.cancel()
        closing = asyncio.create_task(self._close(session_id))
        try:
            try:
                await asyncio.wait_for(asyncio.shield(closing), self.config.lifecycle.cancel_grace_seconds)
            except TimeoutError:
                process = worker.process
                if process is not None and process.returncode is None:
                    worker.termination_requested = True
                    try:
                        process.terminate()
                    except ProcessLookupError:
                        pass
                # SIGTERM is only timeout escalation. A resistant child remains
                # observable and leased until wait() confirms its actual exit.
                await asyncio.shield(closing)
        except Exception as error:
            self._event("knowledge_timeout_teardown_failed", error_type=type(error).__name__)

    async def _close(self, session_id: str) -> None:
        worker = self.workers.get(session_id)
        if worker is None:
            return
        if worker.teardown is None:
            # A cancelled close request must not abandon an accepted tool call
            # or lose the only handle that can finish this worker's lifetime.
            worker.closing = True
            worker.teardown = asyncio.create_task(self._finish_close(session_id, worker))
        await asyncio.shield(worker.teardown)

    async def _finish_close(self, session_id: str, worker: _Worker) -> None:
        try:
            await worker.close()
        finally:
            exited = worker.task.done() and (worker.process is None or worker.process.returncode is not None)
            if exited:
                if self.workers.get(session_id) is worker:
                    self.workers.pop(session_id, None)
                    self.sources.pop(session_id, None)
                if worker.timeout_task is not None and not worker.expired:
                    worker.timeout_task.cancel()
                # Reclamation does not delay the completed question's response.
                self._request_cleanup()

    async def _close_all(self) -> None:
        outcomes = await asyncio.gather(*(self._close(key) for key in list(self.workers)), return_exceptions=True)
        failures = [outcome for outcome in outcomes if isinstance(outcome, BaseException)]
        if failures:
            raise BaseExceptionGroup("knowledge worker teardown failed", failures)

    async def _forward(self, ctx: Any, params: types.RequestParams | None) -> types.Result:
        session_id = (ctx.meta or {}).get(SESSION_META)
        if not isinstance(session_id, str) or session_id not in self.workers:
            raise ValueError("open a complete question with rubiksql/question/open, then supply _meta['rubiksql.io/knowledge-session'] on every knowledge request")
        worker = self.workers[session_id]
        try:
            async with worker.calling() as session:
                return await session.send_request(
                    types.Request(method=ctx.method, params=params), _WireResult,
                    progress_callback=ctx.session.report_progress,
                )
        except asyncio.CancelledError:
            if worker.expired:
                raise TimeoutError("knowledge question timed out; begin a new complete question") from None
            raise

    async def _begin(self, _ctx: Any, params: _QuestionParams) -> dict[str, Any]:
        worker = await self._open(params.session_id, params.db_id)
        return {"release": {"slot": worker.release.slot, "version": worker.release.version},
                "question_timeout_seconds": max(0.001, worker.deadline - time.monotonic())}

    async def _end(self, _ctx: Any, params: _QuestionParams) -> dict[str, bool]:
        if params.session_id in self.sources and params.db_id != self.sources[params.session_id]:
            raise ValueError("knowledge session cannot change its source")
        await self._close(params.session_id)
        return {"closed": True}

    def status(self) -> dict[str, Any]:
        """Report local question routing/drain state without business inputs.

        Returns:
            dict[str, Any]: Active release, local questions, globally observed
                retired leases and last successful update age. Provider paths,
                credentials, source identifiers and question text are excluded.
        """
        from .publication_status import OperationLog

        publication = self.config.publication().status()
        active = None if publication["active"] is None else Release(**publication["active"])
        now = time.monotonic()
        utc = datetime.now(timezone.utc)
        retired = [
            {"slot": slot, "version": record["version"], "state": record["status"],
             "lease": publication["leases"][slot], "retired_at": record["retired_at"],
             "retired_seconds": max(0, (utc - datetime.fromisoformat(record["retired_at"])).total_seconds())}
            for slot, record in publication["records"].items() if record["retired_at"] is not None
        ]
        operation_error = None
        last_success = None
        try:
            value = OperationLog(self.config.state_file).read()["last_success_at"]
            if value is None:
                stale = True
            else:
                observed = datetime.fromisoformat(value)
                if observed.tzinfo is None:
                    raise ValueError("operation success timestamp requires a timezone")
                last_success = observed.astimezone(timezone.utc).isoformat()
                stale = (utc - observed).total_seconds() >= self.config.lifecycle.stale_knowledge_seconds
        except Exception as error:
            operation_error = type(error).__name__
            stale = True
        questions = []
        for session_id, worker in tuple(self.workers.items()):
            old = worker.release is not None and worker.release != active
            if (old or worker.closing) and worker.draining_since is None:
                worker.draining_since = now
            elif not old and not worker.closing:
                worker.draining_since = None
                worker.warning_sent = False
            state = "starting" if not worker.ready.done() else "serving"
            if old:
                state = "draining"
            if worker.closing:
                state = "closing"
            if worker.expired:
                state = "timeout-draining"
            if worker.failure is not None and not worker.closing:
                state = "worker-failed"
            elif worker.process is not None and worker.process.returncode is not None and not worker.closing:
                state = "worker-exited"
            questions.append({
                "question_id": hashlib.sha256(session_id.encode()).hexdigest()[:16],
                "release": None if worker.release is None else {"slot": worker.release.slot, "version": worker.release.version},
                "pid": None if worker.process is None else worker.process.pid,
                "exit_code": None if worker.process is None else worker.process.returncode,
                "age_seconds": round(now - worker.started, 3),
                "draining_seconds": None if worker.draining_since is None else round(now - worker.draining_since, 3),
                "state": state, "active_requests": worker.calls,
                "termination_requested": worker.termination_requested,
            })
        return {"active": None if active is None else {"slot": active.slot, "version": active.version},
                "health_pending": publication.get("health_pending"),
                "questions": questions, "retired": retired, "knowledge_stale": stale,
                "last_success_at": last_success, "operation_status_error": operation_error,
                "cleanup": self.last_cleanup}

    async def _status(self, _ctx: Any, _params: types.RequestParams | None) -> dict[str, Any]:
        return self.status()

    async def _cleanup(self) -> None:
        from .publication import Busy
        from .publication_runtime import maintain_publication

        async with self.cleanup_lock:
            try:
                result = await asyncio.to_thread(maintain_publication, self.config)
                if isinstance(result, dict):
                    state = result.get("status")
                    cleanup = result.get("cleanup", result)
                    self.last_cleanup = {"status": state if state in {"idle", "blocked", "complete", "failed", "recovered", "rolled-back", "health-failed"} else "unknown",
                                         "deleted_count": len(cleanup.get("deleted", []))}
                    evidence_error = result.get("evidence_error_type", cleanup.get("evidence_error_type"))
                    if evidence_error is not None:
                        # Only bounded class identifiers may cross the diagnostic
                        # boundary; never replay a provider message or payload.
                        safe_error = evidence_error if (
                            isinstance(evidence_error, str) and len(evidence_error) <= 128
                            and evidence_error.isascii() and evidence_error.isidentifier()
                        ) else "UnknownEvidenceError"
                        self.last_cleanup["evidence_error_type"] = safe_error
                        self._event("knowledge_operation_evidence_failed", status=self.last_cleanup["status"], error_type=safe_error)
                    if state == "health-failed":
                        self._event("knowledge_recovery_health_failed")
                    if state == "failed" or cleanup.get("status") == "failed":
                        self._event("knowledge_cleanup_failed")
            except Busy:
                self.last_cleanup = {"status": "blocked", "deleted_count": 0}
            except Exception as error:
                self.last_cleanup = {"status": "failed", "deleted_count": 0}
                self._event("knowledge_cleanup_failed", error_type=type(error).__name__)

    def _request_cleanup(self) -> None:
        if self.cleanup_task is None or self.cleanup_task.done():
            self.cleanup_task = asyncio.create_task(self._cleanup())

    async def _maintain(self) -> None:
        interval = min(self.config.lifecycle.cleanup_interval_seconds, self.config.lifecycle.drain_warning_seconds)
        next_cleanup = time.monotonic() + self.config.lifecycle.cleanup_interval_seconds
        while not self.maintenance_stop.is_set():
            try:
                snapshot = self.status()
            except Exception as error:
                self._event("knowledge_status_failed", error_type=type(error).__name__)
                snapshot = {"questions": []}
            retired = snapshot.get("retired", [])
            self.warned_retired.intersection_update(item["version"] for item in retired)
            for item in retired:
                if item["lease"] == "leased" and item["retired_seconds"] >= self.config.lifecycle.drain_warning_seconds and item["version"] not in self.warned_retired:
                    self.warned_retired.add(item["version"])
                    self._event("knowledge_retired_lease_warning", **item)
            if snapshot.get("knowledge_stale"):
                if not self.stale_warning_sent:
                    self.stale_warning_sent = True
                    self._event("knowledge_stale_warning", active=snapshot.get("active"), last_success_at=snapshot.get("last_success_at"))
            else:
                self.stale_warning_sent = False
            by_id = {item["question_id"]: item for item in snapshot["questions"]}
            for session_id, worker in tuple(self.workers.items()):
                item = by_id.get(hashlib.sha256(session_id.encode()).hexdigest()[:16])
                if item is None:
                    continue
                stalled = item["draining_seconds"]
                if stalled is not None and stalled >= self.config.lifecycle.drain_warning_seconds and not worker.warning_sent:
                    worker.warning_sent = True
                    self._event("knowledge_question_drain_warning", **item)
            if time.monotonic() >= next_cleanup:
                self._request_cleanup()
                next_cleanup = time.monotonic() + self.config.lifecycle.cleanup_interval_seconds
            try:
                await asyncio.wait_for(self.maintenance_stop.wait(), interval)
            except TimeoutError:
                pass

    def server(self) -> Server:
        """Build the public MCP adapter without opening any database or child.

        Args:
            None.

        Returns:
            Server: Standard MCP tools/resources/prompts adapter with explicit
                runtime begin/end methods; tool schemas remain the worker's own.
        """
        @asynccontextmanager
        async def lifespan(_server: Server) -> AsyncIterator[None]:
            self._request_cleanup()
            maintenance = asyncio.create_task(self._maintain())
            try:
                yield None
            finally:
                try:
                    await asyncio.shield(self._close_all())
                finally:
                    self.maintenance_stop.set()
                    await maintenance
                    if self.cleanup_task is not None:
                        await asyncio.shield(self.cleanup_task)

        server = Server("rubiksql-hb", lifespan=lifespan)
        for method, params_type in (
            ("tools/list", types.PaginatedRequestParams),
            ("tools/call", types.CallToolRequestParams),
            ("resources/list", types.PaginatedRequestParams),
            ("resources/templates/list", types.PaginatedRequestParams),
            ("resources/read", types.ReadResourceRequestParams),
            ("prompts/list", types.PaginatedRequestParams),
            ("prompts/get", types.GetPromptRequestParams),
            ("completion/complete", types.CompleteRequestParams),
        ):
            server.add_request_handler(method, params_type, self._forward)
        server.add_request_handler(OPEN_METHOD, _QuestionParams, self._begin)
        server.add_request_handler(CLOSE_METHOD, _QuestionParams, self._end)
        server.add_request_handler(STATUS_METHOD, types.RequestParams, self._status)
        return server


def main(argv: Sequence[str] | None = None) -> int:
    """Serve the stable gateway or an owned generation-pinned child process.

    Args:
        argv (Sequence[str] | None): Optional CLI arguments. `worker` is an
            internal subprocess entry, not a deployment server command.

    Returns:
        int: Zero after clean gateway shutdown, one on a safely rendered error.
            The internal worker mode exits its dedicated process while holding
            its lease, after explicitly closing owned provider contexts.
    """
    try:
        return _main(argv)
    except Exception as error:
        from .redaction import public_error_envelope

        print(public_error_envelope(error, code="KNOWLEDGE_GATEWAY_FAILED", stage="KNOWLEDGE_GATEWAY"), file=sys.stderr)
        return 1


def _close_worker_resources(server: Any) -> None:
    """Dispose this dedicated process's provider contexts without deleting data."""
    import heavenbase as hb
    from .profile_runtime import close_profile_repository

    contexts = {id(hb.DEFAULT_CONTEXT): hb.DEFAULT_CONTEXT}
    workspace = getattr(server, "_WS", None)
    if workspace is not None:
        contexts[id(workspace.context)] = workspace.context
    failures = []
    try:
        close_profile_repository()
        if workspace is not None:
            workspace.release()
    except Exception as error:
        failures.append(error)
    finally:
        for context in contexts.values():
            try:
                context.close()
            except Exception as error:
                failures.append(error)
    if failures:
        raise ExceptionGroup("knowledge worker resource cleanup failed", failures)


def _main(argv: Sequence[str] | None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("serve", "worker"), nargs="?", default="serve")
    parser.add_argument("--config", default=os.environ.get(CONFIG_ENV))
    parser.add_argument("--question-sessions", action="store_true", help="accepted for compatibility; question boundaries are always required")
    parser.add_argument("--slot")
    parser.add_argument("--version")
    parser.add_argument("--candidate", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not args.config:
        parser.error(f"--config or {CONFIG_ENV} is required")
    config = PublicationConfig.load(args.config)
    if args.mode == "worker":
        if not args.slot or not args.version:
            parser.error("worker requires --slot and --version")
        release = Release(slot=args.slot, version=args.version)
        # This additional child-held pin survives a killed gateway. An orphaned
        # provider process therefore cannot race the next reuse of its slot.
        publication = config.publication()
        lease = publication.pin_candidate(expected=release) if args.candidate else publication.pin(expected=release)
        with lease:
            from .redaction import public_error_envelope

            exit_code = 1
            server = None
            try:
                environment = config.environment(release)
                os.environ.clear()
                os.environ.update(environment)
                from . import server

                os.environ.clear()
                os.environ.update(environment)
                exit_code = int(server.main() or 0)
            except BaseException as error:
                print(public_error_envelope(error, code="KNOWLEDGE_WORKER_FAILED", stage="KNOWLEDGE_WORKER"), file=sys.stderr)
            finally:
                try:
                    try:
                        _close_worker_resources(server)
                    except BaseException as error:
                        exit_code = 1
                        print(public_error_envelope(error, code="KNOWLEDGE_WORKER_CLEANUP_FAILED", stage="KNOWLEDGE_WORKER"), file=sys.stderr)
                finally:
                    try:
                        sys.stdout.flush()
                        sys.stderr.flush()
                    finally:
                        # This dedicated worker has stopped serving and closed its
                        # contexts. Keep its independent lock through actual OS
                        # exit, even if a parent died or provider cleanup failed;
                        # interpreter/atexit ordering must not open a lease gap.
                        os._exit(exit_code)
    gateway = KnowledgeGateway(config, args.config)

    async def serve() -> None:
        server = gateway.server()
        async with stdio_server() as streams:
            await server.run(*streams, server.create_initialization_options())

    asyncio.run(serve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
