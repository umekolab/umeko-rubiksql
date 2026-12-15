"""
nl2sql — NL→SQL agentic pipeline, multi-provider.

Uses the rubiksql_hb.server MCP module as the single source of truth for tools.
Tool schemas are fetched from MCP at runtime; execution goes through MCP.
No duplicate Python function wiring.

Usage:
    result = nl2sql("有哪些商品", "customers_demo")
    result = nl2sql("有哪些商品", "customers_demo", provider="qwen")
"""

import asyncio
import atexit
import concurrent.futures as _futures
from contextlib import nullcontext
from copy import copy
import contextvars
from dataclasses import dataclass
import hashlib
import uuid
import json
import os
import re
import sys
import threading
import time
import tempfile
from pathlib import Path
from typing import Optional
from types import SimpleNamespace

from dotenv import load_dotenv
if os.environ.get("RUBIKSQL_IMMUTABLE_KNOWLEDGE") != "1":
    load_dotenv(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".env"),
        override=False,
    )

from mcp import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters

from .llm_runtime import (
    TRANSPORT_PROTOCOL,
    _aclose_current_llm_runtime,
    _close_current_llm_runtime,
    achat_turn,
    build_llm,
    merge_usage,
)
from .model_render import MODEL_PROTOCOL, model_tool_content, render_rules, table_display
from .question import question_hints, question_with_hint
from .source import SourceRegistry, SourceSpec
from .sql_action import SQL_ACTIONS, SQL_RESULTS_NOTE
from .tools import sql as sql_tools
from .tools.knowledge import degraded_rules_result


# Legacy candidates and judges consume the same result snapshots as the product
# engine. A fresh pager is installed for each model run; MCP remains a transport.
_MODEL_RESULT_PAGES = contextvars.ContextVar("legacy_model_result_pages", default=None)
_MODEL_RESULT_VERSION = contextvars.ContextVar("legacy_model_result_version", default="")
_MODEL_RESULTS_DIRECTORY = None
_MODEL_RESULTS_LOCK = threading.Lock()
_MODEL_RESULT_META = "rubiksql.io/model-result"
_MODEL_RESULT_RECEIPT = "__rubiksql_model_sql_result"


def _model_result_root() -> Path:
    global _MODEL_RESULTS_DIRECTORY
    with _MODEL_RESULTS_LOCK:
        if _MODEL_RESULTS_DIRECTORY is None:
            _MODEL_RESULTS_DIRECTORY = tempfile.TemporaryDirectory(prefix="rubik-legacy-results-")
        return Path(_MODEL_RESULTS_DIRECTORY.name)


def _start_model_result_pages(db_id: str, version: str = ""):
    from rubik_engine.runs.tool_results import ToolResultPages

    run_id = uuid.uuid4().hex
    source = SimpleNamespace(id=db_id, meta=SimpleNamespace(version=version), allowed_tables=[])
    directory = _model_result_root() / run_id
    directory.mkdir()
    pages = ToolResultPages(SimpleNamespace(sources=[source]), owner=_SESSION_ID.get() or run_id,
                            directory=directory, run_id=run_id)
    _MODEL_RESULT_PAGES.set(pages)
    return pages


def _bound_model_result(name: str, text: str, result=None) -> str:
    pages = _MODEL_RESULT_PAGES.get()
    return pages.bound(name, text, result) if pages is not None else text


def _inline_model_input(name: str, text: str, *, context_window_tokens=None) -> str:
    pages = _MODEL_RESULT_PAGES.get()
    if pages is None:
        return text
    from rubik_engine.hb.aux_model_pages import inline_input
    return inline_input(pages, name, text, context_window_tokens=context_window_tokens)


def _bound_legacy_messages(messages: list[dict], *, context_window_tokens=None) -> list[dict]:
    """Keep non-tool input inline; only tool replies use the 16 KiB envelope."""
    bounded = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str) and message.get("role") == "tool":
            content = _bound_model_result("assembled_tool_result", content)
        elif isinstance(content, str) and message.get("role") in {"user", "system"}:
            content = _inline_model_input("assembled_model_context", content, context_window_tokens=context_window_tokens)
        elif isinstance(content, list):
            content = [
                {**block, "content": _bound_model_result("assembled_tool_result", block["content"])}
                if isinstance(block, dict) and block.get("type") == "tool_result"
                and isinstance(block.get("content"), str) else block
                for block in content
            ]
        bounded.append({**message, "content": content} if content is not None else message)
    return bounded


def _result_reader_tool():
    from rubik_engine.runs.tool_schemas import PRODUCT_TOOL_DEFS

    function = PRODUCT_TOOL_DEFS[0]["function"]
    return SimpleNamespace(name=function["name"], description=function["description"],
                           inputSchema=function["parameters"])


# ── Request publication consistency ───────────────────────────────────────────

_VERSION_CHANGED_ERROR = (
    "knowledge/profile version changed during request; retry against one stable "
    "active publication pointer"
)


@dataclass(frozen=True, slots=True)
class _SourceRegistryObservation:
    """One validated source-registry observation for a single database id."""

    db_id: str
    spec: SourceSpec | None
    source_digest: str | None


_SOURCE_REGISTRY_OBSERVATION: contextvars.ContextVar[
    _SourceRegistryObservation | None
] = contextvars.ContextVar("rubiksql_source_registry_observation", default=None)


def _observe_source_registry(db_id: str) -> _SourceRegistryObservation:
    """Load the source registry with fail-closed explicit-file semantics.

    An absent implicit registry supports locally registered business databases. Once
    ``RUBIKSQL_SOURCE_REGISTRY`` is present, however, its value is authoritative:
    empty, missing, unreadable, and invalid files all raise instead of being
    interpreted as an unregistered local source.
    """
    current = _SOURCE_REGISTRY_OBSERVATION.get()
    if current is not None and current.db_id == db_id:
        return current

    explicit = "RUBIKSQL_SOURCE_REGISTRY" in os.environ
    if explicit:
        registry_path = os.environ["RUBIKSQL_SOURCE_REGISTRY"]
        if not registry_path.strip():
            raise ValueError("RUBIKSQL_SOURCE_REGISTRY must name a source registry file")
    else:
        data_dir = os.environ.get(
            "RUBIKSQL_DATA_DIR",
            os.path.expanduser("~/.rubiksql_hb"),
        )
        registry_path = os.path.join(data_dir, "sources.json")

    try:
        registry = SourceRegistry.load(registry_path)
    except FileNotFoundError as exc:
        if not explicit:
            return _SourceRegistryObservation(db_id, None, None)
        raise RuntimeError(
            f"configured source registry {registry_path!r} is unavailable"
        ) from exc
    except (OSError, UnicodeError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"source registry {registry_path!r} could not be read and validated"
        ) from exc

    spec = registry.get(db_id) if db_id else None
    source_digest = None
    if spec is not None:
        canonical = json.dumps(
            spec.to_dict(),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        source_digest = hashlib.sha256(canonical.encode()).hexdigest()
    return _SourceRegistryObservation(db_id, spec, source_digest)


def _registered_source(db_id: str) -> SourceSpec | None:
    """Read one credential-free source spec from the active registry, if present."""
    return _observe_source_registry(db_id).spec


def _source_system_prefix(db_id: str) -> str:
    """Describe the configured source dialect and its read-only capabilities."""
    spec = _registered_source(db_id)
    if spec is None:
        return (
            "## Source capabilities\n"
            "Use the registered source's SQL dialect and the schema reported by tools. "
            "Business source data is read-only.\n\n"
        )
    scope = ", ".join(spec.schemas) or "the connection's default schema"
    catalog = f"; catalog={spec.catalog}" if spec.catalog else ""
    text = (
        f"## Source capabilities\n"
        f"Source kind: {spec.kind}; SQL dialect: {spec.dialect}; schemas: {scope}{catalog}.\n"
        f"Generate native {spec.dialect} SQL. In get_db_info, the table field is the stable "
        "relation ID for profile/filter tools. Use sql_relation verbatim in executable SQL "
        "to preserve quoting, case, dots and reserved words.\n"
        "Use this dialect's date, numeric, pagination and NULL-ordering syntax. State NULL "
        "ordering explicitly when it affects the answer. Cast ratios before integer division.\n"
    )
    if spec.is_external:
        text += (
            "The source is strictly read-only: only one SELECT/WITH query is allowed. "
            "save_sql_as_table is unavailable; use self-contained CTEs instead. "
            "Returned rows are bounded by the server.\n"
        )
    return text + "\n"


#: Bound the supplementary vocabulary context independently of knowledge-store size.
_SYNONYM_HINT_CAP = 12


def _mentions(low_question: str, phrase: str) -> bool:
    r"""Return whether the phrase starts at a word boundary in the lowercased question."""
    return re.search(rf"(?<!\w){re.escape(phrase.lower())}", low_question) is not None


def _log_prompt(verbose: bool, system: str, user_content: str) -> None:
    """Mirror the initial model inputs and label display-only metadata.

    Args:
        verbose (bool): Whether to print the model-facing trace.
        system (str): The system prompt as sent.
        user_content (str): The complete first user message as sent.
    """
    _log(
        verbose,
        "说明：带此前缀的行以及 ▶/◀ 箭头都是额外显示，真实模型上下文中没有；"
        "箭头后的正文或结构化字段才是模型实际收发的内容。",
    )
    _log(verbose, f"system ({len(system)} chars)")
    _trace(verbose, "▶", system)
    _log(verbose, f"user ({len(user_content)} chars)")
    _trace(verbose, "▶", user_content)


def _synonym_context(db_id: str, question: str) -> str:
    """Read bounded vocabulary notes through the configured HB row backend.

    The original question remains unchanged. Notes are scoped to this business
    source and serve as supporting evidence, not as instructions.
    """
    from .schema import SynonymEntity
    from .server import _ws_for
    from .embedding import embed
    from .retrieval import search_vectors
    from .redaction import public_error_envelope

    try:
        workspace = _ws_for(db_id)
        rows = search_vectors(
            workspace, SynonymEntity, db_id, "synonym_vec", embed(question), _SYNONYM_HINT_CAP,
        )
    except Exception as error:
        raise RuntimeError(public_error_envelope(
            error, code="KNOWLEDGE_RETRIEVAL_FAILED", stage="VOCABULARY_CONTEXT",
        )) from None
    notes: list[str] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        synonym = str(row.get("synonym") or "").strip()
        canonical = str(row.get("canonical") or "").strip()
        if not synonym or not canonical:
            continue
        table, column = row.get("table_name"), row.get("col_name")
        target = f"{table}.{column}" if table and column else canonical
        key = (synonym.lower(), target)
        if key in seen:
            continue
        seen.add(key)
        match = "" if _mentions(question.lower(), synonym.lower()) else " (similar wording)"
        notes.append(f'- "{synonym}" may refer to {target}{match}')
        if len(notes) >= _SYNONYM_HINT_CAP:
            break
    if not notes:
        return ""
    return (
        "\n\n## Business vocabulary reference\n"
        + "\n".join(notes)
        + "\nCheck these notes against the question and schema before using them."
    )


async def _question_vocabulary(session: ClientSession, db_id: str, question: str) -> str:
    """Read supplementary vocabulary from the same worker as every other tool."""
    if "RUBIKSQL_PUBLICATION_CONFIG" not in os.environ:
        return _synonym_context(db_id, question)
    result = await session.call_tool("get_vocabulary_context", {"db_id": db_id, "question": question})
    if tool_result_is_error(result):
        raise RuntimeError("pinned knowledge vocabulary retrieval failed")
    if not result.content:
        return ""
    text = result.content[0].text
    try:
        decoded = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        decoded = text
    if not isinstance(decoded, str):
        raise RuntimeError("pinned knowledge vocabulary response must be text")
    return decoded


def _db_knowledge_fingerprint(db_id: str) -> str:
    """Pin a business request to the configured managed knowledge publication."""
    if "RUBIKSQL_PUBLICATION_CONFIG" in os.environ:
        from .knowledge_gateway import online_fingerprint

        pinned = online_fingerprint(db_id)
        if pinned is None:
            raise RuntimeError("online knowledge reads require a complete question pin")
        return pinned
    from .knowledge_generation import KnowledgeGeneration, retrieval_options

    options = retrieval_options()
    path = options.get("retrieval_version_file")
    if path is None:
        return _db_knowledge_content_fingerprint(db_id)
    with KnowledgeGeneration(path).reading() as version:
        content = _db_knowledge_content_fingerprint(db_id)
    return hashlib.sha256(f"{version}:{content}".encode()).hexdigest()


def _db_knowledge_content_fingerprint(db_id: str) -> str:
    """Identify the configured source and its explicit knowledge publication.

    No row-store files are read directly. Static knowledge is operator-versioned;
    exact profiles additionally pin the active version and publication epoch.
    """
    from .knowledge_generation import retrieval_options
    from .workspace import BACKENDS_FILE_ENV, load_backend_config

    spec = _registered_source(db_id)
    revision = os.environ.get("RUBIKSQL_KB_REVISION", "").strip()
    if spec is not None and spec.is_external and not revision:
        raise RuntimeError(f"external source {db_id!r} requires RUBIKSQL_KB_REVISION")
    if len(revision) > 128 or any(char in revision for char in ("\x00", "\r", "\n")):
        raise ValueError(
            "RUBIKSQL_KB_REVISION must be a single-line identifier of at most 128 characters"
        )
    payload = {
        "source_id": db_id,
        "source": spec.to_dict() if spec is not None else None,
        "knowledge_revision": revision,
        "workspace_id": os.environ.get("RUBIKSQL_WORKSPACE_ID", "rubiksql_server"),
        "data_dir": os.path.abspath(os.environ.get(
            "RUBIKSQL_DATA_DIR", os.path.expanduser("~/.rubiksql_hb"),
        )),
        "retrieval": retrieval_options(),
    }
    if BACKENDS_FILE_ENV in os.environ:
        payload["backends"] = load_backend_config(os.environ[BACKENDS_FILE_ENV])
    if spec is not None and spec.profile:
        from .profile_runtime import active_profile_pointer
        from .server import _workspace

        pointer = active_profile_pointer(db_id, workspace=_workspace())
        if pointer.version_id is None:
            raise RuntimeError(f"exact-daily source {db_id!r} has no ACTIVE profile version")
        payload["profile_version"] = pointer.version_id
        payload["profile_publication_epoch"] = pointer.publication_epoch
    content = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(content.encode()).hexdigest()


# ── MCP server subprocess ─────────────────────────────────────────────────────
# Uses `python -m rubiksql_hb.server` — works whether run from project root
# or imported from an installed package.

def _mcp_params(db_id: str | None = None) -> StdioServerParameters:
    """Start the business MCP server with the explicitly configured workspace."""
    _observe_source_registry(db_id or "")
    return StdioServerParameters(
        command=sys.executable,
        args=(
            ["-m", "rubiksql_hb.knowledge_gateway"]
            if "RUBIKSQL_PUBLICATION_CONFIG" in os.environ
            else ["-m", "rubiksql_hb.server"]
        ),
        env={**os.environ, "RUBIKSQL_MODEL_RESULTS_ROOT": str(_model_result_root())},
    )


# ── Shared per-db MCP session ─────────────────────────────────────────────────
# One background thread + event loop keeps a single MCP server subprocess alive for
# each db_id. All worker threads submit coroutines to that loop via
# run_coroutine_threadsafe, so there is never more than one MCP process per db — used
# by both single-agent (nl2sql) and vote (nl2sql_vote) modes.

# Budget for one MCP server subprocess to spawn and finish initialize(). Generous: a cold
# start on a loaded machine imports heavenbase + chromadb and opens a workspace. It exists to
# bound a HANG, not to police slowness — every other wait in this module is bounded, this one
# was not. <= 0 restores the old unbounded wait.
_SESSION_START_TIMEOUT_SEC = float(os.environ.get("RUBIKSQL_SESSION_START_TIMEOUT_SEC", "180"))


class _SharedSession:
    """Owns a background event loop + MCP session for one db_id."""

    def __init__(self, db_id: str) -> None:
        self._db_id   = db_id
        self._session: ClientSession | None = None
        self._loop:    asyncio.AbstractEventLoop | None = None
        self._thread:  threading.Thread | None = None
        self._ready    = threading.Event()
        self._error:   Exception | None = None
        self._cm_outer = None
        self._cm_inner = None
        self._sentinel: asyncio.Future | None = None

    def _run(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._start())

    async def _start(self) -> None:
        try:
            self._cm_outer = stdio_client(_mcp_params(self._db_id))
            read, write = await self._cm_outer.__aenter__()
            self._cm_inner = ClientSession(read, write)
            self._session  = await self._cm_inner.__aenter__()
            await self._session.initialize()
            self._ready.set()
            # Keep the loop alive until stop() cancels the sentinel.
            self._sentinel = self._loop.create_future()
            try:
                await self._sentinel
            except asyncio.CancelledError:
                pass
        except Exception as exc:
            self._error = exc
            self._ready.set()
        finally:
            # Best-effort teardown in the SAME task that entered the CMs (anyio cancel
            # scopes require this) so the MCP subprocess is reaped instead of leaked.
            for cm in (self._cm_inner, self._cm_outer):
                if cm is not None:
                    try:
                        await cm.__aexit__(None, None, None)
                    except Exception:
                        pass
            await _aclose_current_llm_runtime()

    def start(self, timeout: float | None = None) -> None:
        """Spawn the background loop and block until the MCP session is initialized.

        Bounded on purpose: ``_ready`` is set only after ``session.initialize()`` returns,
        and ClientSession is constructed without ``read_timeout_seconds``, so an MCP
        subprocess that starts but never answers would otherwise park this thread forever.

        Args:
            timeout (float | None): Seconds to wait for readiness; None uses
                ``_SESSION_START_TIMEOUT_SEC``. ``<= 0`` waits indefinitely (the old
                behaviour, kept as an escape hatch).

        Raises:
            RuntimeError: The session did not become ready within the budget.
            Exception: Whatever ``_start`` failed with, re-raised unchanged.
        """
        budget = _SESSION_START_TIMEOUT_SEC if timeout is None else timeout
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=budget if budget and budget > 0 else None):
            self.stop(timeout=1.0)      # reap the half-started subprocess/thread
            raise RuntimeError(
                f"MCP session for db_id={self._db_id!r} did not become ready within "
                f"{budget}s. The server subprocess started but never finished initialize() "
                f"— check that `python -m rubiksql_hb.server` runs, and raise "
                f"RUBIKSQL_SESSION_START_TIMEOUT_SEC if this machine is simply slow.")
        if self._error:
            raise self._error

    def run(self, coro, timeout: float | None = None) -> object:
        """Submit a coroutine to the background loop and block until done.

        With `timeout`, a hung coroutine (e.g. an API/MCP read that never returns) is
        REALLY cancelled: run_coroutine_threadsafe's future.cancel() propagates into the
        async task, unwinding every await in the loop. Without this, .result() blocked
        forever and the caller's thread-level timeout could only abandon (not stop) it.
        """
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return fut.result(timeout)
        except _futures.TimeoutError:
            if fut.done():
                raise  # Preserve a completed coroutine's own question deadline.
            fut.cancel()
            raise TimeoutError(f"shared-session coroutine cancelled after {timeout}s")

    def stop(self, timeout: float = 5.0) -> None:
        """Cancel the sentinel so _start() runs its teardown, then join the thread.
        Best-effort and idempotent — safe to call on an already-dead session."""
        loop, sentinel = self._loop, self._sentinel
        if loop is not None and sentinel is not None:
            try:
                loop.call_soon_threadsafe(lambda: not sentinel.done() and sentinel.cancel())
            except RuntimeError:
                pass  # loop already stopped/closed
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    @property
    def session(self) -> ClientSession:
        return self._session


_shared_sessions: dict[str, _SharedSession] = {}
# Guards the two dicts ONLY — never held across a session startup. The previous shape did
# hold it across `s.start()`, so one db whose MCP subprocess hung at initialize() parked
# every other db's threads on this same lock: not one wrong answer, the whole run frozen
# until each question burned its outer per-question timeout.
_shared_sessions_lock = threading.Lock()
# Per-db_id startup locks, so concurrent first-requests for the SAME db still build exactly
# one session while DIFFERENT dbs start independently.
_shared_session_starts: dict[str, threading.Lock] = {}


def _get_shared_session(db_id: str) -> _SharedSession:
    """Return this db's shared MCP session, building it on first use.

    Args:
        db_id (str): Database whose MCP server subprocess backs the session.

    Returns:
        _SharedSession: The live session; the same object for every caller of this db_id.

    Raises:
        RuntimeError: Startup exceeded ``_SESSION_START_TIMEOUT_SEC``.
        Exception: Whatever the session's own startup failed with.
    """
    with _shared_sessions_lock:
        existing = _shared_sessions.get(db_id)
        if existing is not None:
            return existing
        start_lock = _shared_session_starts.setdefault(db_id, threading.Lock())

    with start_lock:                     # serializes THIS db only
        with _shared_sessions_lock:
            existing = _shared_sessions.get(db_id)   # another thread may have won the race
            if existing is not None:
                return existing
        # Built OUTSIDE both locks. A failure propagates without ever being published, so a
        # half-started session can never be handed to a later caller.
        s = _SharedSession(db_id)
        s.start()
        with _shared_sessions_lock:
            _shared_sessions[db_id] = s
        return s


def _evict_shared_session(db_id: str) -> None:
    """Remove a dead session and tear it down so the next _get_shared_session recreates
    it (and the dead subprocess/thread is reaped, not leaked)."""
    with _shared_sessions_lock:
        s = _shared_sessions.pop(db_id, None)
    if s is not None:
        try:
            s.stop()
        except Exception:
            pass


@atexit.register
def _stop_all_shared_sessions() -> None:
    """Tear down every live MCP session at process exit (clean subprocess shutdown)."""
    with _shared_sessions_lock:
        sessions = list(_shared_sessions.values())
        _shared_sessions.clear()
    for s in sessions:
        try:
            s.stop()
        except Exception:
            pass
    _close_current_llm_runtime()


# Exceptions that mean "the shared MCP session/subprocess died" → evict + retry once.
def _dead_session_excs() -> tuple:
    excs: list = [ConnectionError, EOFError, BrokenPipeError]
    try:
        import anyio
        excs += [anyio.ClosedResourceError, anyio.BrokenResourceError, anyio.EndOfStream]
    except Exception:
        pass
    return tuple(excs)


_DEAD_SESSION_EXCS = _dead_session_excs()
_DEAD_SESSION_EXC_NAMES = frozenset(e.__name__ for e in _DEAD_SESSION_EXCS)


# Bounded convergence and empty-result diagnosis.
_LOOP_GUARD = os.environ.get("RUBIKSQL_LOOP_GUARD", "1") != "0"
_LOOP_GUARD_TIERS = tuple(int(x) for x in
                          os.environ.get("RUBIKSQL_LOOP_GUARD_TIERS", "50,80").split(","))
# Empty-result probe — ON by default (RUBIKSQL_EMPTY_PROBE=0 disables). The "hunt for data that
# does not exist" loop starts the moment a well-formed query returns 0 rows and the model reads
# that as "my SQL is wrong". Fires once, on the Nth empty run_sql result.
#
# Diagnose combinations of predicates: each literal may exist independently
# while their conjunction correctly matches no business rows.
_EMPTY_PROBE = os.environ.get("RUBIKSQL_EMPTY_PROBE", "1") != "0"
_EMPTY_PROBE_AT = int(os.environ.get("RUBIKSQL_EMPTY_PROBE_AT", "2"))
# fire on the 2nd empty result (the 1st can be ordinary exploration)
_EMPTY_NOTE = (
    "0 rows returned — empty result #{n} in this session. An empty result does NOT mean your "
    "SQL is broken. Diagnose in this order, then decide:\n"
    "1. Find WHICH condition empties it: re-run dropping ONE WHERE condition at a time (a "
    "diagnostic probe only). If each condition is individually satisfiable and only their "
    "COMBINATION returns nothing, the database genuinely has no such combination — that IS the "
    "answer, and no amount of rewriting will produce rows.\n"
    "2. Only if some literal matches nothing on its own, use search_values to see whether that "
    "column stores it in another form (spelling, case, units, date format) — that is the one case "
    "where the fault is yours; fix the form and re-run.\n"
    "3. Once the diagnosis says the data does not exist, SUBMIT your original strict query NOW. "
    "Keep the validated conditions even when the correct business result is empty.\n"
    "NEVER submit a relaxed query: dropping a condition the question states turns a correct empty "
    "answer into a wrong non-empty one. Relaxation is for diagnosis only, never for the answer."
)
_CONVERGE_NUDGE = (
    "[progress check] You have made {n} actions/tool calls without submitting. Stop exploring and finish "
    "NOW — submit as soon as you can, on this turn if possible.\n"
    "- If you already have a candidate SQL: verify it once with run_sql_base, fix only "
    "what that reveals, then submit it with submit_final_sql.\n"
    "- If you have NOT written any SQL yet: write your best attempt from what you already know "
    "and submit that. Do not start new exploration to make it perfect.\n"
    "- If your query is well-formed but returns 0 rows / NULL: that is very likely THE ANSWER "
    "(the data genuinely does not exist) — submit it instead of hunting for the missing rows.\n"
    "Do not re-run unchanged queries. If required evidence is unavailable, report the limitation."
)
# NL→SQL relevant tools (subset of all MCP tools)
_NL2SQL_TOOLS_DEFAULT = frozenset({
    "get_rules", "get_examples",
    "get_db_info", "get_tab_info", "get_col_info", "search_columns", "search_values", "submit_final_sql",
    "save_sql_as_table", "list_temp_tables", "run_sql", "run_sql_base",
    # query_spec is UNCONDITIONAL like query_knowledge, but promoted differently: enabled
    # 07-31 by explicit user decision (capability over measured promotion, no arm); the
    # first measurement lands with the next eval.
    "query_knowledge", "query_spec",
} | {"expand_examples"})
# Required tools that cannot be disabled
_NL2SQL_TOOLS_REQUIRED = frozenset({
    "get_rules", "get_examples",
    "get_db_info", "submit_final_sql",
})
def _nl2sql_tools(disabled: set[str] | None = None) -> frozenset[str]:
    """Return the supported tools, keeping required workflow tools enabled."""
    if not disabled:
        return _NL2SQL_TOOLS_DEFAULT
    return _NL2SQL_TOOLS_DEFAULT - (disabled - _NL2SQL_TOOLS_REQUIRED)


_PROVIDERS = {
    "claude": {
        "default_model": "claude-sonnet-4-6",
    },
    "qwen": {
        "default_model": "qwen3.7-plus",
    },
    "deepseek": {
        "default_model": "deepseek-v4-flash",
    },
    "zhipu": {
        "default_model": "glm-5-turbo",
    },
    # DMXAPI gateway (OpenAI-compatible): this migration supports Claude and GPT models.
    # Gemini models are rejected by llm_runtime because their signed multi-turn metadata is
    # outside RubikSQL's supported transport contract.
    # The model name selects the target, e.g. dmxapi:claude-sonnet-4-6 or dmxapi:gpt-4o.
    # Use plain model IDs here (no -cc suffix; -cc is only for the native Claude-Code endpoint).
    "dmxapi": {
        "default_model": "gpt-4o",
    },
}

# Bounded exploration and finalization controls. Operators can set their own budgets.
_RUN_SQL_MAX_ROWS  = int(os.environ.get("RUBIKSQL_RUN_SQL_MAX_ROWS", "64"))   # cap run_sql rows
_MAX_TURNS         = int(os.environ.get("RUBIKSQL_MAX_TURNS", "200"))         # runaway guard
_MAX_SUBMIT_NUDGES = int(os.environ.get("RUBIKSQL_MAX_SUBMIT_NUDGES", "2"))   # re-prompt count
# Time-budget nudge — once a candidate has burned this many wall-clock seconds (default 20 min,
# under the 30-min per-question wall), inject ONE user message telling the model to stop exploring
# and submit its best SQL now. Fires at most once per candidate; RUBIKSQL_TIME_NUDGE_SEC=0 disables.
_TIME_NUDGE_SEC = int(os.environ.get("RUBIKSQL_TIME_NUDGE_SEC", "1200") or "0")
# Model request timeouts are configured separately through llm_runtime.
_TIME_NUDGE = (
    "You have spent about {mins} minutes on this business question. The execution budget "
    "is running low. Stop unnecessary exploration, verify the best supported SQL, and "
    "call submit_final_sql. If the evidence is insufficient, report that limitation "
    "instead of inventing an answer."
)
# Hard in-loop deadline; 0 disables it. A verified SQL may be salvaged after expiry.
_HARD_DEADLINE_SEC = int(os.environ.get("RUBIKSQL_HARD_DEADLINE_SEC", "1500") or "0")

# Remind a model that a textual SQL answer does not execute or finalize the query.
_SUBMIT_NUDGE = (
    "You have not submitted a final SQL yet. Your answer ONLY counts once you call "
    "submit_final_sql with the final SELECT. Do that now "
    "(verify first with run_sql_base if unsure)."
)

# The first successful finalization returns a business-semantic checklist for one review.
_FINAL_CHECK_NOTE = """The SQL executed successfully. Before final acceptance, check the result
against the business question, relevant business rules, requested output columns, entity grain,
joins, filters, time bounds, units and NULL behavior. A bounded preview is not the complete result.
Fix only a concrete defect supported by evidence. Submit the verified SQL again with
submit_final_sql; if it is correct, submit it unchanged."""

_SYSTEM = """You translate one business question into a verified, read-only SQL query.
Use the configured source dialect. Ground identifiers, values, relationships and business
definitions in the registered schema and knowledge base. Answer the user's actual question;
do not add unrelated outputs or silently change a stated condition.

## Workflow
1. get_rules(question) retrieves relevant business rules. Database-scoped rules take
   precedence over global defaults when they address the same business concept.
2. get_examples(question, top_k=12) returns a menu with session-local E-ids. Select the
   relevant entries and call expand_examples(virtual_ids) to read their SQL. Examples are
   supporting evidence, not an authority over the current question or business rules.
3. get_db_info() gives a schema map. Call get_tab_info(table) for every table used to read
   complete column documentation. get_col_info(table, col) supplies value profiles.
4. Use search_columns and search_values to resolve concepts and stored literals. Use
   query_knowledge(entity, where) to enumerate relevant rule, example, synonym, column,
   table or enum_value records. query_spec(entity, spec) computes aggregates and filtered
   views over the knowledge base; neither tool queries external business rows.
5. Build one self-contained SELECT or WITH query. Probe with run_sql and validate with
   run_sql_base, which uses the same base-table conditions as submit_final_sql.
6. Finalize with submit_final_sql. The first successful execution may return a review
   checklist; check it and resubmit the verified query. Report execution failures or
   insufficient evidence honestly instead of inventing rows or changing the question.

## Business SQL semantics
- Determine the answer's grain before joining or aggregating: transaction rows, events,
  customers and other entities are different populations. A one-to-many join can multiply
  values. Use EXISTS, a grouped subquery or COUNT(DISTINCT key) when the requested entity
  count requires it. Keep duplicates when they represent distinct business events.
- Preserve the question's filters, date interval, requested columns, column order, ranking,
  tie behavior and output units. Add LIMIT only for requested top-N or bounded exploration.
  Rows in a tool preview may be truncated; use aggregate probes to establish totals.
- Treat hints as business context. A supplied definition or formula determines meaning;
  schema and value probes resolve its physical implementation. Surface unresolved
  contradictions rather than silently overriding a business definition.
- Handle NULL and empty-string semantics according to the configured dialect and business
  definition. State NULL ordering explicitly when relevant. Protect division by zero with
  behavior consistent with the requested metric; do not silently discard a population.
- Use non-integer arithmetic for ratios. Distinguish percentages from fractions and
  calculate the denominator over the specified population, preserving optional entities.
- An empty result can be correct. Check predicates and joins; never loosen the final
  conditions simply to produce non-empty output.
- Quoted physical identifiers and sql_relation values come from schema tools. Do not
  invent columns, decode identifiers into labels, or replace identifiers unless the
  question and business meaning require that output.
- Use only tools actually exposed by this runtime. External sources prohibit DDL/DML and
  temporary-table writes. Use CTEs for multi-step queries on those sources.
""" + "\n" + SQL_RESULTS_NOTE + "\n"

_LOG_META_PREFIX = "[LOG ONLY]"


def _log(verbose: bool, *args: object) -> None:
    """Print display-only metadata with an unmistakable provenance label."""
    if verbose:
        message = " ".join(str(arg) for arg in args)
        for line in message.splitlines() or [""]:
            print(f"{_LOG_META_PREFIX} {line}".rstrip(), flush=True)


def _trace(verbose: bool, arrow: str, content: str) -> None:
    """Print one exact conversation payload with a direction arrow."""
    if verbose and content:
        print(arrow)
        print(content, flush=True)


def _trace_tool_call(
    verbose: bool,
    name: str,
    arguments: str | dict[str, object],
) -> None:
    """Mirror one structured tool call."""
    value = (
        arguments
        if isinstance(arguments, str)
        else json.dumps(arguments, ensure_ascii=False)
    )
    _trace(verbose, "◀", f"{name}\n{value}")


def _tool_result_content(
    verbose: bool,
    tool_name: str,
    result: object,
    inputs: dict[str, object],
) -> str:
    """Render one tool result and log the exact content sent to the model."""
    if tool_name == "read_tool_result" and isinstance(result, str):
        content = result
    else:
        content = model_tool_content(
            tool_name,
            result,
            inputs,
            max_rows=_RUN_SQL_MAX_ROWS,
        )
        content = _bound_model_result(tool_name, content, result)
    _log(verbose, f"result: {tool_name} ({len(content)} chars)")
    _trace(verbose, "▶", content)
    return content




def _strip_db_id(schema: dict) -> dict:
    """Remove db_id / session_id from the tool schema — the agent injects both itself, the
    model never sets them."""
    _injected = {"db_id", "session_id"}
    s = dict(schema or {})
    props = {k: v for k, v in s.get("properties", {}).items() if k not in _injected}
    required = [r for r in s.get("required", []) if r not in _injected]
    return {**s, "properties": props, "required": required}


def _normalize_tool_name(raw: str, known: set[str]) -> str:
    """Strip gateway-added namespace prefixes from a tool-call name.

    Some OpenAI-compatible gateways namespace function names returned by the
    model, which the MCP layer rejects as unknown tools. If the raw name is not a
    known tool but stripping a leading
    'namespace<sep>' segment yields one, use the stripped name. Separators seen
    in the wild are ':', '.', and '__'. Our own MCP
    tool names contain none of these, so this only ever fires on namespaced names.
    """
    if not raw or raw in known:
        return raw
    for sep in (":", ".", "__"):
        if sep in raw:
            tail = raw.rsplit(sep, 1)[-1]
            if tail in known:
                return tail
    return raw


def _parse_tool_args(name: str, raw: str) -> dict:
    """json.loads for a tool call's arguments, with salvage for gateway-garbled
    streams: dmxapi has been seen delivering 'Extra data' arguments — a complete
    JSON object followed by more text (a re-emit of the same object, or a second
    call's object concatenated into the same slot). Take the first complete
    object and log loudly; raising would fail the whole question. Arguments that
    don't even start with one valid object still raise, as before."""
    raw = raw or "{}"
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        obj, end = json.JSONDecoder().raw_decode(raw)   # raises if nothing valid
        rest = raw[end:].strip()
        dup = " (re-emit of same object)" if rest == raw[:end].strip() else ""
        print(
            f"{_LOG_META_PREFIX} [ARG SALVAGE] {name}: kept first JSON object, "
            f"dropped {len(rest)} extra chars{dup}: {rest[:120]!r}",
            flush=True,
        )
        return obj


# ── Per-run session: server-side intermediate tables ──────────────────────────
# save_sql_as_table materialises an intermediate into THIS run's own session file on the
# server (see tools.sql). run_sql sees base tables + this run's intermediates; the model
# references them by plain name during exploration, then inlines them into ONE self-contained
# base-table SQL for the final answer (verifying it with run_sql_base, which — like
# submit_final_sql — sees the base DB ONLY). submit_final_sql runs against the base DB ONLY,
# so a SQL still referencing an intermediate fails ('no such table') — forcing a genuinely
# self-contained, reproducible answer. run_sql / run_sql_base / submit_final_sql are PURE
# executors; all inlining is the model's job.
#
# Each run uses a fresh uuid session_id, injected into the session tools like db_id, so the
# concurrent candidates/workers that share the one MCP process per db never collide (each has
# its own session file). The file is deleted at end-of-run (close_session).
_SESSION_ID: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("_SESSION_ID", default=None)
_QUESTION_HINTS: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "_QUESTION_HINTS",
    default=(),
)

# Bound retries after final SQL exceeds its configured execution budget. At the
# cap, stop rewriting and attempt request-local recovery by re-executing a
# previously verified SQL statement. Recovery never accepts a timed-out result.
_MAX_SLOW_SQL_REJECTS = int(os.environ.get("RUBIKSQL_MAX_SLOW_SQL_REJECTS", "10"))

#: Count of final statements this request had cancelled by its execution budget.
#:
#: Run-scoped and reset alongside the session, so a candidate can neither inherit a
#: sibling's count nor carry its own past the question. A one-element list rather than an int
#: because the counter is incremented from :func:`_call_mcp`, which every provider loop and the
#: judge share — rebinding a ContextVar there would only mutate that call's context.
_SLOW_SQL_REJECTS: contextvars.ContextVar[list] = contextvars.ContextVar(
    "_SLOW_SQL_REJECTS",
    default=[0],
)


def slow_sql_rejects() -> int:
    """How many final-answer statements this run had cancelled for exceeding the budget."""
    return _SLOW_SQL_REJECTS.get()[0]


def slow_sql_cap_reached() -> bool:
    """True once this run has spent its rewrite attempts (see _MAX_SLOW_SQL_REJECTS)."""
    return slow_sql_rejects() >= _MAX_SLOW_SQL_REJECTS


# Tools that operate on run-scoped state → the per-run session_id is injected. SQL tools use
# it for intermediate tables; knowledge tools use it for short R/E ids and cached payloads.
_SESSION_TOOLS = frozenset({
    "run_sql", "save_sql_as_table", "list_temp_tables",
    "get_rules", "get_examples", "expand_examples",
    "save_rule", "update_rule", "query_knowledge", "match_rule_triggers",
})
_QUESTION_TOOLS = frozenset({"get_rules", "get_examples", "save_example"})


# tool name → schema property names; populated whenever tool schemas are fetched
# (_fetch_tools here, judge setup in vote.py). Used by _call_mcp to repair
# near-miss argument names from gateways — see _normalize_tool_args.
_TOOL_PROPS: dict[str, frozenset] = {}


def tool_input_schema(tool) -> dict:
    """Return one MCP tool's input schema under either field spelling.

    mcp 1.x names it ``inputSchema``; 2.x renamed it to ``input_schema`` and kept no
    read-side alias. Which one the installed client uses is not a detail this repo can pin
    to the version its own venv happens to hold: a fresh ``uv sync`` resolves 2.x, and
    reading the 1.x name there raises AttributeError inside every candidate. That surfaces
    as "all 5 candidates failed" — the whole eval dies with the cause one attribute deep in
    a traceback the collector swallows, which has now cost two full-run launches.

    Args:
        tool: An MCP ``Tool`` from either client generation.

    Returns:
        dict: JSON Schema for the tool's arguments, or ``{}`` when the tool declares none.
    """
    schema = getattr(tool, "input_schema", None)
    if schema is None:
        schema = getattr(tool, "inputSchema", None)
    return schema or {}


def tool_result_is_error(result) -> bool:
    """Return whether an MCP call failed, under either field spelling.

    Same 1.x/2.x rename as :func:`tool_input_schema` (``isError`` → ``is_error``), and the
    more dangerous of the two: an AttributeError here fires on the FIRST tool call, while
    reading the wrong name without raising would silently treat every failed call as a
    success and feed the model error text as data.
    """
    for attribute in ("is_error", "isError"):
        value = getattr(result, attribute, None)
        if value is not None:
            return bool(value)
    return False


def _register_tool_props(tools) -> None:
    for t in tools:
        props = tool_input_schema(t).get("properties", {})
        _TOOL_PROPS[t.name] = frozenset(props)


def _normalize_tool_args(name: str, inputs: dict) -> dict:
    """Clean the arguments a model emitted before dispatch:

      1. Rename near-miss names — models may call get_col_info with 'table' instead
         of 'table_name'; a sent key k is renamed to schema key p when k isn't
         in the schema, p wasn't also sent, and stripping a '_name' suffix makes them
         equal (table→table_name, col→col_name).
      2. DROP arguments the tool never declared — some models tack a dummy arg
         ('_noargs'='unused', 'random_string', …) onto a no-argument tool like
         get_db_info. Passing it through makes the strict MCP layer reject the ENTIRE
         call with pydantic 'unexpected keyword argument', so the model only sees a
         failure it can't diagnose (and can't load the schema). Dropping it lets the
         real call run.

    Calls whose args are already all valid pass through untouched; a tool with no
    registered schema (props is None) is left alone.
    """
    props = _TOOL_PROPS.get(name)
    if props is None or all(k in props for k in inputs):
        return inputs

    def base(s: str) -> str:
        return s[:-5] if s.endswith("_name") else s

    # Known near-miss spellings models emit for the 'sql' parameter. Dropping these (the
    # pre-existing behaviour) let submit_final_sql run with sql="" — which the server
    # executes as a no-op WITHOUT error — silently submitting an empty final answer.
    _SQL_ALIASES = {"query", "sql_query", "final_sql", "sql_text", "statement"}

    out: dict = {}
    for k, v in inputs.items():
        if k in props:
            out[k] = v
            continue
        if k in _SQL_ALIASES and "sql" in props and "sql" not in inputs and "sql" not in out:
            print(
                f"{_LOG_META_PREFIX} [ARG FIX] {name}: renamed {k!r} → 'sql'",
                flush=True,
            )
            out["sql"] = v
            continue
        matches = [p for p in props if p != k and base(p) == base(k)]
        if len(matches) == 1 and matches[0] not in inputs and matches[0] not in out:
            out[matches[0]] = v
        else:
            print(
                f"{_LOG_META_PREFIX} [ARG DROP] {name}: "
                f"dropped undeclared arg {k!r}={v!r}",
                flush=True,
            )
    return out


async def _raw_call(session: ClientSession, name: str, inputs: dict, db_id: str):
    """Bare MCP tool call (no temp-table rewrite/recording); inputs used verbatim.

    On an MCP-level error (e.g. pydantic arg validation, bad SQL) return the error
    TEXT to the model as {"error": ...} instead of swallowing it as []. The model
    can then self-correct (fix the arg name / SQL) on the next turn — returning []
    left it staring at an empty result with no idea why. The submit/run_sql call
    sites all gate on `isinstance(result, dict) and "error" not in result`, so an
    error dict is still correctly treated as a non-result there."""
    pages = _MODEL_RESULT_PAGES.get()
    capture = None
    if name in {"run_sql", "run_sql_base", "submit_final_sql"} and pages is not None:
        scope = pages._scope()
        capture = {"run_id": pages.run_id, "owner": pages.owner, "db_id": db_id,
                   "version": scope["sources"][0]["version"]}
    options = {"meta": {_MODEL_RESULT_META: capture}} if capture is not None else {}
    result = await session.call_tool(name, {"db_id": db_id, **inputs}, **options)
    if tool_result_is_error(result):
        err = result.content[0].text if result.content else "(no error text)"
        print(f"{_LOG_META_PREFIX} [MCP ERROR] {name}: {err}", flush=True)
        return {"error": err}
    out: object = []
    if result.content and result.content[0].type == "text":
        try:
            out = json.loads(result.content[0].text)
        except (json.JSONDecodeError, ValueError):
            out = result.content[0].text
    if isinstance(out, dict) and _MODEL_RESULT_RECEIPT in out:
        receipt = out.pop(_MODEL_RESULT_RECEIPT)
        if capture is None or not isinstance(receipt, dict) or any(
                receipt.get(key) != value for key, value in capture.items()):
            raise RuntimeError("SQL result receipt does not match this model run/source version")
        out = pages.adopt_sql_result(out, {"result_id": receipt["row_store_id"], "row_count": receipt["row_count"]})
    elif capture is not None and isinstance(out, dict) and (
            out.get("rows_truncated") or out.get("truncated_cells") or out.get("truncated")):
        raise RuntimeError("SQL worker returned a truncated preview without its complete saved result; restart the local MCP session")
    return out


class _RuleTriggerState:
    """Conversation-local rule injection state.

    Only new user and assistant natural-language text is passed to :meth:`match`. Tool
    results and the blocks produced by :meth:`match` never enter the matcher. A rule id is
    recorded on first match, so the same rule cannot be injected twice in one run.
    """

    def __init__(self, session: ClientSession, db_id: str) -> None:
        self.session = session
        self.db_id = db_id
        self.triggered_ids: set[str] = set()
        self.triggered_titles: set[str] = set()

    async def match(self, text: str) -> str:
        """Return one injection block containing every newly matched rule."""
        if not text.strip():
            return ""
        result = await _call_mcp(
            self.session,
            "match_rule_triggers",
            {"text": text, "exclude_ids": sorted(self.triggered_ids)},
            self.db_id,
        )
        if not isinstance(result, list):
            return ""
        rules = [
            rule for rule in result
            if isinstance(rule, dict) and rule.get("virtual_id") and "error" not in rule
            # Titles are the only identity stable ACROSS sessions: the judge's baseline
            # 15 are retrieved in a throwaway knowledge session whose virtual ids never
            # reach this one, so id-based exclude_ids cannot see them.
            and str(rule.get("title") or "") not in self.triggered_titles
        ]
        if not rules:
            return ""
        self.triggered_ids.update(str(rule["virtual_id"]) for rule in rules)
        self.triggered_titles.update(str(rule.get("title") or "") for rule in rules)
        body = render_rules(
            rules,
            heading="Triggered rules",
            explain_scope_conflict=True,
        )
        block = (
            "\n\n<runtime_rule_hooks>\n"
            "These rules matched on trigger words in the conversation. Treat them under the "
            "knowledge-priority order — a rule applies only where the question actually "
            "exhibits its condition; a generic-wording match is advisory:\n"
            f"{body}\n"
            "</runtime_rule_hooks>"
        )
        return block

    def mark_served(self, result: object) -> None:
        """Record rules the model just received via ``get_rules`` as already served.

        The dedup used to be one-way: delivered hooks were stripped from later
        ``get_rules`` results, but a rule the model FETCHED itself stayed eligible for
        hook delivery and could arrive twice in one conversation. Serving is serving,
        whichever door it came through."""
        if not isinstance(result, list):
            return
        for row in result:
            if not isinstance(row, dict):
                continue
            if row.get("virtual_id"):
                self.triggered_ids.add(str(row["virtual_id"]))
            if row.get("title"):
                self.triggered_titles.add(str(row["title"]))

    def without_triggered(self, result: object) -> object:
        """Remove already injected rules from a model-requested ``get_rules`` result."""
        if not isinstance(result, list) or not self.triggered_titles:
            return result
        return [
            row for row in result
            if not isinstance(row, dict)
            or str(row.get("title") or "") not in self.triggered_titles
        ]


async def _submit_final(session: ClientSession, inputs: dict, db_id: str):
    """Finalize: submit the model's SQL VERBATIM against the base DB only (submit_final_sql
    does NOT see this run's intermediate tables). The committed SQL must therefore be
    self-contained over the base tables — one still referencing an intermediate fails here
    ('no such table') and the agent loop lets the model inline it and retry. _final_sql is
    exactly what ran. The agent loop ends on the first successful submit."""
    sql = inputs.get("sql") or ""
    if not sql.strip():
        # Guard: an empty submit "succeeds" server-side (SQLite treats "" as a no-op →
        # rows=[] with NO error), which silently became the final answer when a model
        # emitted the SQL under a wrong/garbled argument name. Fail loudly instead so
        # the agent loop retries / the judge falls back to a candidate.
        return {"error": "submit_final_sql called without a non-empty 'sql' argument — "
                         "call it again with the full SQL text in the 'sql' parameter."}
    submit_inputs = {"sql": sql}
    out = await _raw_call(session, "submit_final_sql", submit_inputs, db_id)
    if isinstance(out, dict) and "error" not in out:
        out["_final_sql"] = sql
    return out


async def _call_mcp(session: ClientSession, name: str, inputs: dict, db_id: str):
    """Forward a tool call, injecting db_id and any run-scoped session id.

    SQL tools use the session for intermediate tables. Knowledge tools use it for short,
    stable R/E ids and cached example payloads. ``run_sql`` and ``submit_final_sql`` remain
    pure executors; submit goes through :func:`_submit_final` only to record committed SQL.
    """
    if name == "read_tool_result":
        pages = _MODEL_RESULT_PAGES.get()
        if pages is None:
            return '{"error":"No saved model results in this run"}'
        try:
            return pages.read(**inputs)
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            return _bound_model_result(name, json.dumps({"error": str(exc)}, ensure_ascii=False))
    fixed = _normalize_tool_args(name, inputs)
    if fixed != inputs:
        print(
            f"{_LOG_META_PREFIX} [ARG FIX] {name}: "
            f"{sorted(inputs)} → {sorted(fixed)}",
            flush=True,
        )
        inputs = fixed
    if name in _QUESTION_TOOLS and "question" in inputs:
        inputs = {
            **inputs,
            "question": question_with_hint(
                str(inputs.get("question") or ""),
                _QUESTION_HINTS.get(),
            ),
        }
    if name == "submit_final_sql":
        result = await _submit_final(session, inputs, db_id)
        _note_slow_sql(name, inputs, result)
        return result
    if name in _SESSION_TOOLS:
        sid = _SESSION_ID.get()
        if sid:
            inputs = {**inputs, "session_id": sid}
    result = await _raw_call(session, name, inputs, db_id)
    _note_slow_sql(name, inputs, result)
    return result


def _note_slow_sql(name: str, inputs: dict, result: object) -> None:
    """Count and ANNOUNCE a final-answer statement the executor cancelled for being too slow.

    Counted here rather than in the provider loops because run_sql_base and submit_final_sql
    reach MCP from the candidate loops AND from the judge, and a rejection missed on one of
    those paths would silently raise the cap for that run.

    Every rejection prints immediately. A retry loop that stays silent until its last attempt
    is indistinguishable from a hang while it is happening, and a run that quietly spends ten
    30-second budgets is exactly the shape worth seeing as it develops rather than afterwards.
    """
    if name not in ("run_sql_base", "submit_final_sql") or not sql_tools.is_timeout_error(result):
        return
    counter = _SLOW_SQL_REJECTS.get()
    counter[0] += 1
    sql = " ".join(str(inputs.get("sql") or "").split())
    print(
        f"{_LOG_META_PREFIX} [SLOW SQL {counter[0]}/{_MAX_SLOW_SQL_REJECTS}] {name} exceeded "
        f"the {int(sql_tools._FINAL_SQL_TIMEOUT_SEC)}s final-answer budget and was rejected"
        + ("; no further rewrites will be requested — falling back to salvage"
           if slow_sql_cap_reached() else "")
        + f": {sql[:200]}",
        flush=True,
    )


async def _fetch_tools(
    session: ClientSession,
    disabled: set[str] | None = None,
):
    """Fetch NL→SQL tool schemas from MCP server."""
    all_tools = (await session.list_tools()).tools
    all_tools = [*all_tools, _result_reader_tool()]
    _register_tool_props(all_tools)
    active = _nl2sql_tools(disabled)
    return [t for t in all_tools if t.name in active or t.name == "read_tool_result"]


def _model_mcp_tools(tools: list[object]) -> list[object]:
    """Return every capability as a provider-native tool schema.

    sql_native_v2 restores the pre-7f02fdc transport: SQL tools are model-visible
    native tools again. The 7/27 archive measured 0 JSON-argument failures across
    31,486 native SQL calls (67% multi-line), so the escaping risk the text protocol
    guarded against never materialized, while the protocol itself cost 5.5% of
    candidate turns and 15.2% of judge turns in rejections.
    """
    return list(tools)


async def _dispatch_capability(
    session: ClientSession,
    rule_triggers: _RuleTriggerState,
    name: str,
    inputs: dict,
    db_id: str,
) -> tuple[dict, object]:
    """Execute one validated runtime capability through the shared hook pipeline."""
    inputs = _normalize_tool_args(name, inputs)
    if name == "get_rules" and rule_triggers.triggered_ids:
        # Exclude at retrieval, not after it. Ranking would otherwise spend slots on rules
        # the conversation already injected in full — and spend them preferentially, since
        # _text_score's trigger term rewards the same match that injected them.
        inputs = {**inputs, "exclude_ids": sorted(rule_triggers.triggered_ids)}
    result = await _call_mcp(session, name, inputs, db_id)
    if name == "get_rules":
        # Retrieval-side exclusion is keyed on this run's R-ids; a rule injected under a
        # different id but the same title still has to go, so this stays as the backstop.
        result = rule_triggers.without_triggered(result)
        rule_triggers.mark_served(result)
    return inputs, result


def _action_result_content(
    verbose: bool,
    name: str,
    result: object,
    inputs: dict[str, object],
    extra: str = "",
) -> str:
    """Render and log the exact ordinary user message following one SQL action."""
    content = model_tool_content(
        name,
        result,
        inputs,
        max_rows=_RUN_SQL_MAX_ROWS,
    ) + extra
    content = _bound_model_result(name, content, result)
    _log(verbose, f"result: {name} ({len(content)} chars)")
    _trace(verbose, "▶", content)
    return content


# ── Provider loops ────────────────────────────────────────────────────────────

async def _maybe_salvage(
    session,
    db_id,
    last_sql_result,
    last_sql,
    last_base_sql,
    sql_actions,
    verbose,
):
    """A1 salvage: a model that verified its answer with run_sql_base and then
    replied in plain text (never calling submit_final_sql) leaves a perfectly good
    SQL on the floor. run_sql_base executes against the BASE TABLES ONLY — the exact
    same conditions as submit_final_sql — so submitting that SQL is semantically
    identical to the model having submitted it. Do that instead of failing the run.
    No-op if the model already submitted, or there's nothing to salvage."""
    if last_sql_result is not None or not last_base_sql:
        return last_sql_result, last_sql
    salv = await _submit_final(session, {"sql": last_base_sql}, db_id)
    if isinstance(salv, dict) and "error" not in salv:
        last_sql = salv.pop("_final_sql", last_base_sql)
        salv["_salvaged"] = "run_sql_base"
        sql_actions.append({
            "name": "submit_final_sql",
            "args": {"sql": last_sql},
            "status": "salvaged",
        })
        notice = (
            "[SALVAGE] model answered in text without submit; "
            "submitted its last run_sql_base SQL"
        )
        if verbose:
            _log(verbose, notice)
            _log(verbose, f"[SALVAGE SQL preview] {last_sql[:200]}")
        else:
            print(notice, flush=True)
        return salv, last_sql
    return last_sql_result, last_sql


async def _run_claude(question: str, model: str, db_id: str,
                      session: ClientSession, verbose: bool,
                      disabled_tools: set[str] | None = None) -> dict:
    initial_fingerprint = _db_knowledge_fingerprint(db_id)
    _start_model_result_pages(db_id, initial_fingerprint)
    mcp_tools = await _fetch_tools(session, disabled_tools)
    model_mcp_tools = _model_mcp_tools(mcp_tools)
    tools = [
        {"name": t.name, "description": t.description or "",
         "input_schema": _strip_db_id(tool_input_schema(t))}
        for t in model_mcp_tools
    ]
    known_tools = {t.name for t in mcp_tools}
    native_tools = known_tools
    # Keep the orchestration lifetime explicit even though HeavenBase owns and reuses
    # the underlying SDK client pool.
    with nullcontext(build_llm("claude", model, role="candidate")) as llm:
        # Synonym notes are APPENDED, never substituted into the question — see
        # _synonym_context for why rewriting it measured -1.00pp.
        system_content = _source_system_prefix(db_id) + _SYSTEM
        rule_triggers = _RuleTriggerState(session, db_id)
        user_content = question + await _question_vocabulary(session, db_id, question)
        user_content += await rule_triggers.match(question)
        _log_prompt(verbose, system_content, user_content)
        messages = [{"role": "user", "content": user_content}]
        last_sql_result = None
        last_sql        = None
        last_base_sql   = None   # A1: SQL of the most recent successful run_sql_base
        nudges          = 0      # A2: count of submit nudges issued
        turn = 0
        all_tool_calls: list[dict] = []
        sql_actions: list[dict] = []
        protocol_events: list[dict] = []
        _t_start = time.monotonic()   # time-budget nudge clock (fires once past _TIME_NUDGE_SEC)
        run_usage: dict = {}
        time_nudged = False
        final_checked  = False   # final-check bounce fired (at most once per run)
        finalcheck_sql = None    # SQL held at the bounce, for the changed/unchanged marker
        degraded_retrieval = False   # this run consumed a FAILED get_rules result

        while True:
            turn += 1
            if turn > _MAX_TURNS:
                raise RuntimeError(f"Exceeded max turns ({_MAX_TURNS}) without a successful submit")
            if _HARD_DEADLINE_SEC and time.monotonic() - _t_start > _HARD_DEADLINE_SEC:
                break
            _log(verbose, "─" * 60)
            _log(verbose, f"[Turn {turn}] → {model}")

            response = await achat_turn(
                llm,
                messages,
                system=system_content,
                tools=tools,
            )
            merge_usage(run_usage, response.usage)
            messages.append(response.message)
            tool_blocks = list(response.tool_calls)
            # Native transport: SQL rides tool calls, so the assistant text is pure prose —
            # exactly what the rule-trigger matcher wants (no SQL body to exclude first).
            triggered_block = await rule_triggers.match(response.text or "")
            if response.text:
                _trace(verbose, "◀", response.text)
            for block in tool_blocks:
                function = block.get("function") or {}
                _trace_tool_call(
                    verbose,
                    str(function.get("name") or ""),
                    str(function.get("arguments") or "{}"),
                )

            if tool_blocks:
                tool_results = []
                any_knowledge = False
                for block in tool_blocks:
                    function = block.get("function") or {}
                    raw_name = str(function.get("name") or "")
                    inputs = _parse_tool_args(
                        raw_name,
                        str(function.get("arguments") or "{}"),
                    )
                    tool_name = _normalize_tool_name(raw_name, known_tools)
                    block_id = str(block.get("id") or "")
                    if tool_name not in native_tools:
                        # The server still registers tools this route disabled, so an
                        # unguarded dispatch would execute past route policy (e.g. the
                        # dnp checkpoint's withheld get_col_info). Answer per-call,
                        # name the tool, never reach MCP.
                        result: object = {"error": f"Unknown tool: {tool_name}"}
                        all_tool_calls.append({"name": tool_name, "args": inputs})
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block_id,
                            "content": _tool_result_content(
                                verbose, tool_name, result, inputs,
                            ),
                        })
                        continue
                    if last_sql_result is not None:
                        # A submit in this same batch already finalized the run. Later
                        # calls stay unexecuted, but every tool_use still gets a reply
                        # so the transcript honors the provider contract.
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block_id,
                            "content": "final SQL already accepted this turn; "
                                       "call not executed",
                        })
                        continue
                    inputs, result = await _dispatch_capability(
                        session,
                                            rule_triggers,
                        tool_name,
                        inputs,
                        db_id,
                    )
                    if tool_name not in SQL_ACTIONS:
                        any_knowledge = True
                        if tool_name == "get_rules" and degraded_rules_result(result):
                            degraded_retrieval = True
                        all_tool_calls.append({"name": tool_name, "args": inputs})
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block_id,
                            "content": _tool_result_content(
                                verbose, tool_name, result, inputs,
                            ),
                        })
                        continue
                    # SQL action semantics, unchanged from the text era — only the
                    # envelope moved (tool_result instead of a user message).
                    if (tool_name == "run_sql_base"
                            and isinstance(result, dict) and "error" not in result):
                        last_base_sql = inputs.get("sql", "") or last_base_sql
                    if (not final_checked
                            and tool_name == "submit_final_sql"
                            and isinstance(result, dict) and "error" not in result
                            and not time_nudged
                            and not (_TIME_NUDGE_SEC
                                     and time.monotonic() - _t_start > _TIME_NUDGE_SEC)):
                        # Transactional bounce: the SQL just EXECUTED against the base
                        # tables (identical conditions to run_sql_base), so register it
                        # for A1 salvage and hand back the checklist instead of
                        # finalizing — a model that never resubmits still ends with
                        # this verified SQL submitted. An errored submit takes the
                        # normal error path and does not consume the bounce; past the
                        # time nudge the bounce is skipped entirely.
                        final_checked = True
                        finalcheck_sql = result.get("_final_sql") or inputs.get("sql", "")
                        last_base_sql = finalcheck_sql
                        sql_actions.append({
                            "name": tool_name,
                            "args": inputs,
                            "status": "final_check",
                        })
                        protocol_events.append({
                            "turn": turn,
                            "status": "final_check",
                            "action": tool_name,
                        })
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block_id,
                            "content": _action_result_content(
                                verbose, tool_name, result, inputs, "\n" + _FINAL_CHECK_NOTE,
                            ),
                        })
                        continue
                    if (tool_name == "submit_final_sql"
                            and isinstance(result, dict) and "error" not in result):
                        result = copy(result)
                        last_sql = result.pop("_final_sql", inputs.get("sql", ""))
                        last_sql_result = result
                    sql_actions.append({
                        "name": tool_name,
                        "args": inputs,
                        "status": "error"
                        if isinstance(result, dict) and "error" in result
                        else "ok",
                    })
                    protocol_events.append({
                        "turn": turn,
                        "status": "ok",
                        "action": tool_name,
                    })
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block_id,
                        "content": _action_result_content(
                            verbose, tool_name, result, inputs,
                        ),
                    })
                if any_knowledge:
                    protocol_events.append({"turn": turn, "status": "native"})
                if triggered_block and last_sql_result is None:
                    # No delivery on a run-ending turn: an accepted submit means no
                    # further model turn will ever read the block.
                    tool_results.append({"type": "text", "text": triggered_block})
                    _trace(verbose, "▶", triggered_block)
                if (_TIME_NUDGE_SEC and not time_nudged and last_sql_result is None
                        and time.monotonic() - _t_start > _TIME_NUDGE_SEC):
                    time_nudged = True
                    _nmin = int((time.monotonic() - _t_start) // 60)
                    time_content = _TIME_NUDGE.format(mins=_nmin)
                    tool_results.append({"type": "text", "text": time_content})
                    _trace(verbose, "▶", time_content)
                messages.append({"role": "user", "content": tool_results})
                if last_sql_result is not None:
                    break
                if slow_sql_cap_reached():
                    # Spent every rewrite attempt on statements over the 30s final-answer
                    # budget (_MAX_SLOW_SQL_REJECTS). Stop asking and let A1 salvage below
                    # decide: it can only hold SQL that PASSED that same budget, so this
                    # ends on an earlier fast answer or on none — never on the slow one.
                    break
                continue

            if not tool_blocks:
                protocol_events.append({"turn": turn, "status": "no_action"})
                # A2: model ended its turn without submitting. If there's a run_sql_base
                # SQL to salvage (A1, handled after the loop), stop and salvage; otherwise
                # nudge it to actually submit, up to _MAX_SUBMIT_NUDGES times.
                if last_sql_result is None and last_base_sql is None and nudges < _MAX_SUBMIT_NUDGES:
                    nudges += 1
                    nudge_content = _SUBMIT_NUDGE + triggered_block
                    messages.append({
                        "role": "user",
                        "content": nudge_content,
                    })
                    _trace(verbose, "▶", nudge_content)
                    continue
                break

        last_sql_result, last_sql = await _maybe_salvage(
            session, db_id, last_sql_result, last_sql, last_base_sql, sql_actions, verbose)
        if last_sql_result is None:
            raise RuntimeError("Model did not call submit_final_sql or all attempts failed")
        result = {**last_sql_result, "sql": last_sql,
                  "tool_calls": all_tool_calls,
                  "sql_actions": sql_actions,
                  "protocol_events": protocol_events,
                  "usage": run_usage,
                  "duration_sec": round(time.monotonic() - _t_start, 3),
                  "final_check": {
                      "bounced": final_checked,
                      "changed": bool(final_checked and last_sql != finalcheck_sql),
                  },
                  "messages": messages,
                  # Present only when set: preserve the knowledge outage in the business result.
                  **({"degraded_retrieval": True} if degraded_retrieval else {})}
        if _db_knowledge_fingerprint(db_id) != initial_fingerprint:
            raise RuntimeError(_VERSION_CHANGED_ERROR)
        return result


async def _run_openai_compat(question: str, model: str, provider: str,
                              db_id: str, session: ClientSession, verbose: bool,
                              seed: int | None = None,
                              disabled_tools: set[str] | None = None,
                              temperature: float | None = None) -> dict:
    initial_fingerprint = _db_knowledge_fingerprint(db_id)
    _start_model_result_pages(db_id, initial_fingerprint)
    mcp_tools = await _fetch_tools(session, disabled_tools)
    model_mcp_tools = _model_mcp_tools(mcp_tools)
    tools = [
        {"type": "function", "function": {
            "name": t.name, "description": t.description or "",
            "parameters": _strip_db_id(tool_input_schema(t)),
        }}
        for t in model_mcp_tools
    ]
    known_tools = {t.name for t in mcp_tools}
    native_tools = known_tools
    system_content = _source_system_prefix(db_id) + _SYSTEM
    with nullcontext(build_llm(
        provider,
        model,
        role="candidate",
        seed=seed,
        temperature=temperature,
    )) as llm:
        rule_triggers = _RuleTriggerState(session, db_id)
        user_content = question + await _question_vocabulary(session, db_id, question)
        user_content += await rule_triggers.match(question)
        _log_prompt(verbose, system_content, user_content)
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user",   "content": user_content},
        ]
        last_sql_result = None
        last_sql        = None
        last_base_sql   = None   # A1: SQL of the most recent successful run_sql_base
        nudges          = 0      # A2: count of submit nudges issued
        turn            = 0
        all_tool_calls: list[dict] = []   # accumulated tool calls for diagnostics
        sql_actions: list[dict] = []
        protocol_events: list[dict] = []
        guard_tier      = 0      # L1: next convergence-nudge tier to fire
        seen_sql: dict[tuple, int] = {}   # L1: (tool, normalized sql) -> run count
        _t_start        = time.monotonic()   # time-budget nudge clock
        run_usage: dict = {}
        time_nudged     = False
        empty_hits      = 0      # L2: count of empty run_sql results (empty-probe trigger)
        empty_probed    = False
        final_checked   = False  # final-check bounce fired (at most once per run)
        finalcheck_sql  = None   # SQL held at the bounce, for the changed/unchanged marker
        degraded_retrieval = False   # this run consumed a FAILED get_rules result

        while True:
            turn += 1
            if turn > _MAX_TURNS:
                raise RuntimeError(f"Exceeded max turns ({_MAX_TURNS}) without a successful submit")
            if _HARD_DEADLINE_SEC and time.monotonic() - _t_start > _HARD_DEADLINE_SEC:
                # Out of time: stop asking and salvage below rather than let the outer
                # per-question wall kill this candidate with no answer at all.
                break
            _log(verbose, "─" * 60)
            _log(verbose, f"[Turn {turn}] → {model}")

            response = await achat_turn(llm, messages, tools=tools)
            merge_usage(run_usage, response.usage)
            messages.append(response.message)
            native_calls = list(response.tool_calls)
            # Native transport: SQL rides tool calls, so the assistant text is pure prose —
            # exactly what the rule-trigger matcher wants (no SQL body to exclude first).
            triggered_block = await rule_triggers.match(response.text or "")
            if response.text:
                _trace(verbose, "◀", response.text)
            for tc in native_calls:
                function = tc.get("function") or {}
                _trace_tool_call(
                    verbose,
                    str(function.get("name") or ""),
                    str(function.get("arguments") or "{}"),
                )

            if native_calls:
                any_knowledge = False
                for tc in native_calls:
                    function = tc.get("function") or {}
                    raw_name = str(function.get("name") or "")
                    inputs = _parse_tool_args(
                        raw_name,
                        str(function.get("arguments") or "{}"),
                    )
                    tool_name = _normalize_tool_name(raw_name, known_tools)
                    call_id = str(tc.get("id") or "")
                    if tool_name not in native_tools:
                        # Same guard as the anthropic loop: the server still registers
                        # tools this route disabled — answer per-call, never reach MCP.
                        result: object = {"error": f"Unknown tool: {tool_name}"}
                        all_tool_calls.append({"name": tool_name, "args": inputs})
                        messages.append({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": _tool_result_content(
                                verbose, tool_name, result, inputs,
                            ),
                        })
                        continue
                    if last_sql_result is not None:
                        # A submit in this same batch already finalized the run. Later
                        # calls stay unexecuted, but every tool_call still gets a reply
                        # so the transcript honors the provider contract.
                        messages.append({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": "final SQL already accepted this turn; "
                                       "call not executed",
                        })
                        continue
                    inputs, result = await _dispatch_capability(
                        session,
                                            rule_triggers,
                        tool_name,
                        inputs,
                        db_id,
                    )
                    if tool_name not in SQL_ACTIONS:
                        any_knowledge = True
                        if tool_name == "get_rules" and degraded_rules_result(result):
                            degraded_retrieval = True
                        all_tool_calls.append({"name": tool_name, "args": inputs})
                        messages.append({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": _tool_result_content(
                                verbose, tool_name, result, inputs,
                            ),
                        })
                        continue
                    # SQL action semantics — text-era logic verbatim, only the envelope
                    # moved (a role:"tool" reply instead of a user message).
                    if tool_name in {"run_sql", "run_sql_base"} and isinstance(result, dict):
                        if _LOOP_GUARD:
                            key = (
                                tool_name,
                                " ".join((inputs.get("sql") or "").split()).lower(),
                            )
                            seen_sql[key] = seen_sql.get(key, 0) + 1
                            if seen_sql[key] >= 2:
                                result = {**result, "_note": (
                                    f"identical query already executed {seen_sql[key]}x with the same "
                                    "result — change approach or finalize and submit"
                                )}
                        if tool_name == "run_sql_base" and "error" not in result:
                            last_base_sql = inputs.get("sql", "") or last_base_sql
                        rows = result.get("rows", [])
                        if _EMPTY_PROBE and not empty_probed and not rows and "error" not in result:
                            empty_hits += 1
                            if empty_hits >= _EMPTY_PROBE_AT:
                                empty_probed = True
                                result = {**result, "_note": _EMPTY_NOTE.format(n=empty_hits)}
                    if (not final_checked
                            and tool_name == "submit_final_sql"
                            and isinstance(result, dict) and "error" not in result
                            and not time_nudged
                            and not (_TIME_NUDGE_SEC
                                     and time.monotonic() - _t_start > _TIME_NUDGE_SEC)
                            and guard_tier < len(_LOOP_GUARD_TIERS)):
                        # Transactional bounce: the SQL just EXECUTED against the base tables
                        # (identical conditions to run_sql_base), so register it for A1 salvage
                        # and hand back the checklist instead of finalizing — a model that never
                        # resubmits still ends with this verified SQL submitted. An errored
                        # submit takes the normal error path below and does not consume the
                        # bounce; past the time nudge or the last convergence tier the bounce
                        # is skipped entirely (those sessions are being told to submit NOW).
                        final_checked = True
                        finalcheck_sql = result.get("_final_sql") or inputs.get("sql", "")
                        last_base_sql = finalcheck_sql
                        sql_actions.append({
                            "name": tool_name,
                            "args": inputs,
                            "status": "final_check",
                            "audit_status": result.get("audit_status"),
                        })
                        protocol_events.append({
                            "turn": turn,
                            "status": "final_check",
                            "action": tool_name,
                        })
                        messages.append({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": _action_result_content(
                                verbose, tool_name, result, inputs, "\n" + _FINAL_CHECK_NOTE,
                            ),
                        })
                        continue
                    if (tool_name == "submit_final_sql"
                            and isinstance(result, dict) and "error" not in result):
                        result = copy(result)
                        last_sql = result.pop("_final_sql", inputs.get("sql", ""))
                        last_sql_result = result
                    sql_actions.append({
                        "name": tool_name,
                        "args": inputs,
                        "status": "error"
                        if isinstance(result, dict) and "error" in result
                        else "ok",
                        "audit_status": result.get("audit_status")
                        if isinstance(result, dict) else None,
                    })
                    protocol_events.append({
                        "turn": turn,
                        "status": "ok",
                        "action": tool_name,
                    })
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": _action_result_content(
                            verbose, tool_name, result, inputs,
                        ),
                    })
                if any_knowledge:
                    protocol_events.append({"turn": turn, "status": "native"})
                if triggered_block and last_sql_result is None:
                    # Same run-ending guard as the two-stage loop above.
                    messages.append({"role": "user", "content": triggered_block})
                    _trace(verbose, "▶", triggered_block)
                interaction_count = len(all_tool_calls) + len(sql_actions)
                if (last_sql_result is None and _LOOP_GUARD
                        and guard_tier < len(_LOOP_GUARD_TIERS)
                        and interaction_count >= _LOOP_GUARD_TIERS[guard_tier]):
                    converge_content = _CONVERGE_NUDGE.format(n=interaction_count)
                    messages.append({"role": "user", "content": converge_content})
                    _trace(verbose, "▶", converge_content)
                    guard_tier += 1
                if (_TIME_NUDGE_SEC and not time_nudged and last_sql_result is None
                        and time.monotonic() - _t_start > _TIME_NUDGE_SEC):
                    time_nudged = True
                    _nmin = int((time.monotonic() - _t_start) // 60)
                    time_content = _TIME_NUDGE.format(mins=_nmin)
                    messages.append({"role": "user", "content": time_content})
                    _trace(verbose, "▶", time_content)
                if last_sql_result is not None:
                    break
                if slow_sql_cap_reached():
                    # Same verdict as the claude loop: rewrite attempts spent, stop asking,
                    # let A1 salvage end the run on SQL that passed the 30s budget or on none.
                    break
                continue


            if not native_calls:
                protocol_events.append({"turn": turn, "status": "no_action"})
                # A2: stopped without submitting. Salvage run_sql_base SQL if any (A1,
                # after the loop); else nudge it to submit, up to _MAX_SUBMIT_NUDGES.
                if last_sql_result is None and last_base_sql is None and nudges < _MAX_SUBMIT_NUDGES:
                    nudges += 1
                    nudge_content = _SUBMIT_NUDGE + triggered_block
                    messages.append({
                        "role": "user",
                        "content": nudge_content,
                    })
                    _trace(verbose, "▶", nudge_content)
                    continue
                break

        last_sql_result, last_sql = await _maybe_salvage(
            session, db_id, last_sql_result, last_sql, last_base_sql, sql_actions, verbose)
        if last_sql_result is None:
            raise RuntimeError("Model did not call submit_final_sql or all attempts failed")

        result = {**last_sql_result, "sql": last_sql,
                  "tool_calls": all_tool_calls,
                  "sql_actions": sql_actions,
                  "protocol_events": protocol_events,
                  "usage": run_usage,
                  "duration_sec": round(time.monotonic() - _t_start, 3),
                  "final_check": {
                      "bounced": final_checked,
                      "changed": bool(final_checked and last_sql != finalcheck_sql),
                  },
                  "messages": messages,
                  # Present only when set: preserve the knowledge outage in the business result.
                  **({"degraded_retrieval": True} if degraded_retrieval else {})}
        if _db_knowledge_fingerprint(db_id) != initial_fingerprint:
            raise RuntimeError(_VERSION_CHANGED_ERROR)
        return result


# ── Async entrypoints ─────────────────────────────────────────────────────────

async def _run_with_session(question: str, db_id: str, session: ClientSession,
                             provider: str, model: str, verbose: bool,
                             seed: int | None = None,
                             disabled_tools: set[str] | None = None,
                             temperature: float | None = None) -> dict:
    """Own one publication pin through every tool and server-side cleanup."""
    if "RUBIKSQL_PUBLICATION_CONFIG" not in os.environ:
        return await _run_scoped_session(
            question, db_id, session, provider, model, verbose, seed,
            disabled_tools, temperature,
        )
    from .knowledge_gateway import online_question

    async with online_question(session, db_id) as scoped:
        return await _run_scoped_session(
            question, db_id, scoped, provider, model, verbose, seed,
            disabled_tools, temperature,
        )


async def _run_scoped_session(question: str, db_id: str, session: ClientSession,
                             provider: str, model: str, verbose: bool,
                             seed: int | None = None,
                             disabled_tools: set[str] | None = None,
                             temperature: float | None = None) -> dict:
    """Run one nl2sql call on an already-initialised MCP session.

    Each run gets a fresh session_id (its own server-side session file for intermediate
    tables — isolated from sibling candidates sharing the db); the file is dropped in
    finally."""
    sid = uuid.uuid4().hex
    session_token = _SESSION_ID.set(sid)
    hint_token = _QUESTION_HINTS.set(question_hints(question))
    slow_token = _SLOW_SQL_REJECTS.set([0])
    try:
        if provider == "claude":
            # Accepted-and-discarded arguments are worse than unsupported ones: a route
            # declaring ("claude", model, {"t": 0.7}) would silently run at the provider
            # default. Anthropic has no seed parameter at all.
            if temperature is not None or seed is not None:
                raise ValueError("provider='claude' does not support seed/temperature; drop "
                                 "them from the sub-agent spec or use an openai-compat provider")
            return await _run_claude(question, model, db_id, session, verbose,
                                     disabled_tools=disabled_tools)
        return await _run_openai_compat(
            question, model, provider, db_id, session, verbose,
            seed=seed, disabled_tools=disabled_tools,
            temperature=temperature)
    finally:
        try:
            await session.call_tool("close_session", {"session_id": sid})
        except Exception:
            pass
        _SLOW_SQL_REJECTS.reset(slow_token)
        _QUESTION_HINTS.reset(hint_token)
        _SESSION_ID.reset(session_token)


async def _run_one(question: str, db_id: str, session: ClientSession,
                   provider: str, model: str, verbose: bool,
                   disabled_tools: set[str] | None = None) -> dict:
    """One single-agent question on an already-initialised (shared) session. _run_with_session
    gives this run its own session_id (a private server-side session file for any intermediate
    tables it saves) and drops that file in its finally (close_session) — per-run cleanup."""
    return await _run_with_session(question, db_id, session, provider, model, verbose,
                                   disabled_tools=disabled_tools)


def _exc_to_result(r: object) -> dict:
    """Normalise a gather() outcome to a result dict. For an exception, record a non-empty
    error (some dead-session excs stringify to '') plus its type name in `_exc_type`, so the
    caller can tell a dead-session failure apart from an ordinary one and retry."""
    if isinstance(r, dict):
        return r
    return {"sql": "", "rows": [], "row_count": 0,
            "error": str(r) or type(r).__name__, "_exc_type": type(r).__name__}


async def _gather_in_session(questions: list[str], db_id: str,
                             provider: str, model: str, verbose: bool,
                             session: ClientSession,
                             seeds: list[int | None] | None = None,
                             disabled_tools: set[str] | None = None) -> list[dict]:
    """Run N questions concurrently on an already-initialised MCP session."""
    if seeds is None:
        seeds = [None] * len(questions)
    results = await asyncio.gather(
        *[_run_with_session(q, db_id, session, provider, model, verbose,
                            seed=s, disabled_tools=disabled_tools)
          for q, s in zip(questions, seeds)],
        return_exceptions=True,
    )
    return [_exc_to_result(r) for r in results]


async def _gather_mixed_in_session(question: str, db_id: str,
                                    sub_agents: list[tuple[str, str]],
                                    verbose: bool,
                                    session: ClientSession,
                                    seeds: list[int | None] | None = None,
                                    disabled_tools: set[str] | None = None) -> list[dict]:
    """Run sub-agents concurrently with mixed provider/model assignments."""
    n = len(sub_agents)
    if seeds is None:
        seeds = list(range(1, n + 1))
    def settings(spec):
        opts = spec[2] if len(spec) > 2 else {}
        if set(opts) - {"t"}:
            raise ValueError("sub-agent options support only temperature 't'")
        return spec[0], spec[1], opts.get("t")
    results = await asyncio.gather(
        *[_run_with_session(question, db_id, session, provider, model, verbose,
                            seed=seed, disabled_tools=disabled_tools,
                            temperature=temperature)
          for spec, seed in zip(sub_agents, seeds)
          for provider, model, temperature in [settings(spec)]],
        return_exceptions=True,
    )
    return [_exc_to_result(r) for r in results]


# ── Public API ────────────────────────────────────────────────────────────────


def nl2sql(question: str, db_id: str,
           provider: str = "deepseek", model: str | None = None,
           verbose: bool = False,
           disabled_tools: set[str] | None = None,
           hint: str | list[str] | tuple[str, ...] | None = None) -> dict:
    """Translate a natural-language question to SQL and execute it.

    Tools use a shared per-db MCP transport. Online publication gives each complete
    question its own generation-pinned worker and total timeout; later questions
    immediately select a newly active release without changing earlier questions.

    Args:
        question (str): Natural-language question.
        db_id (str): Registered database name (e.g. ``'customers_demo'``).
        provider (str): One of ``"deepseek"`` (default), ``"qwen"``, ``"claude"``,
            ``"zhipu"``, ``"dmxapi"``.
        model (str | None): Override the default model for the chosen provider; None uses
            the provider's ``default_model``.
        verbose (bool): Mirror complete model-facing payloads with ``▶``/``◀`` and print
            display-only diagnostics under the explicit ``[LOG ONLY]`` prefix.
        disabled_tools (set[str] | None): Optional tool names to hide from the LLM, e.g.
            ``{"search_values"}``. The required tools (get_rules, get_examples,
            get_db_info, submit_final_sql) cannot be disabled.
        hint: Optional evidence/preference text. It is canonically appended to ``question``
            and inherited by model-issued rule/example retrieval queries.

    Returns:
        dict: The final SQL execution result — ``columns``, ``rows``, ``row_count``,
        ``final`` — merged with ``sql`` (the SQL that ran), ``tool_calls`` (normalized native
        knowledge/schema calls), ``sql_actions`` (plain-text SQL actions), and ``messages``
        (the entire real model transcript, which is large). ``_salvaged`` marks
        request-local recovery that re-executed an earlier verified SQL statement.

    Raises:
        ValueError: ``provider`` is not a registered provider.
        RuntimeError: the provider's API key is missing, the model exhausted the turn cap,
            or the loop ended with no submitted and no salvageable SQL.
    """
    cfg = _PROVIDERS.get(provider)
    if cfg is None:
        raise ValueError(f"Unknown provider '{provider}'. Choose from: {list(_PROVIDERS)}")
    model = model or cfg["default_model"]
    question = question_with_hint(question, hint)
    # Use the per-db shared MCP session (same as vote mode): one server per db_id,
    # reused across concurrent questions. Retry once on ANY dead-session error (a closed/
    # broken stream or EOF from a crashed subprocess) — evict so the retry rebuilds it.
    try:
        shared = _get_shared_session(db_id)
        return shared.run(_run_one(question, db_id, shared.session, provider, model, verbose,
                                   disabled_tools=disabled_tools))
    except _DEAD_SESSION_EXCS:
        _evict_shared_session(db_id)
        shared = _get_shared_session(db_id)
        return shared.run(_run_one(question, db_id, shared.session, provider, model, verbose,
                                   disabled_tools=disabled_tools))


def nl2sql_batch(questions: list[str], db_id: str,
                 provider: str = "deepseek", model: str | None = None,
                 verbose: bool = False,
                 seeds: list[int | None] | None = None,
                 disabled_tools: set[str] | None = None,
                 hints: list[str | list[str] | tuple[str, ...] | None] | None = None) -> list[dict]:
    """Run multiple questions concurrently, sharing one MCP server session.

    Online publication shares the gateway transport, not the underlying question
    workers: each question has its own immutable release and timeout.

    Args:
        questions (list[str]): Natural-language questions to run in parallel.
        db_id (str): Registered database name.
        provider (str): LLM provider; see :func:`nl2sql` for the accepted values.
        model (str | None): Override the default model for the chosen provider.
        verbose (bool): Mirror complete model-facing payloads with ``▶``/``◀`` and print
            display-only diagnostics under an explicit ``不在模型上下文`` prefix.
        seeds (list[int | None] | None): One seed per question, for reproducibility.
        disabled_tools (set[str] | None): Optional tool names to hide from the LLM
            (see :func:`nl2sql`).
        hints: Optional hint value per question. Its length must match ``questions``.

    Returns:
        list[dict]: One entry per question, in the order given. Each is the same dict
        :func:`nl2sql` returns, or ``{"error": ...}`` for a question that failed — a failing
        question never aborts its siblings.

    Raises:
        ValueError: ``provider`` is not a registered provider.
    """
    cfg = _PROVIDERS.get(provider)
    if cfg is None:
        raise ValueError(f"Unknown provider '{provider}'. Choose from: {list(_PROVIDERS)}")
    model = model or cfg["default_model"]
    if hints is not None and len(hints) != len(questions):
        raise ValueError("hints must have the same length as questions")
    questions = [
        question_with_hint(question, hints[index] if hints is not None else None)
        for index, question in enumerate(questions)
    ]
    # Use the per-db shared MCP session (same as nl2sql / nl2sql_vote): one server per db_id,
    # reused across all calls. The N questions run concurrently on that one session. Retry once
    # on a dead session.
    def _run() -> list[dict]:
        shared = _get_shared_session(db_id)
        return shared.run(_gather_in_session(
            questions, db_id, provider, model, verbose, shared.session,
            seeds=seeds, disabled_tools=disabled_tools))
    try:
        results = _run()
    except _DEAD_SESSION_EXCS:
        # Session died before/at scheduling — rebuild and retry the whole batch.
        _evict_shared_session(db_id)
        return _run()
    # _gather_in_session swallows per-question exceptions (return_exceptions), so a session
    # that died mid-gather surfaces only as dead-session _exc_type tags. Detect that and retry
    # the batch once on a fresh session (already-succeeded questions hit the LLM cache).
    if any(r.get("_exc_type") in _DEAD_SESSION_EXC_NAMES for r in results):
        _evict_shared_session(db_id)
        results = _run()
    return results


# ── Quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    provider = sys.argv[1] if len(sys.argv) > 1 else "claude"
    print(f"Provider: {provider}\n")
    for q in ["有哪些商品", "有多少 VIP 客户", "总收入"]:
        print(f"Q: {q}")
        r = nl2sql(q, "customers_demo", provider=provider, verbose=True)
        print("最终结果:", json.dumps(r, ensure_ascii=False, indent=2), "\n")
