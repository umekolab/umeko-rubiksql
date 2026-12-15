"""RubikSQL-HB MCP server — installable package entry point."""
import os
os.environ.setdefault("LOG_LEVEL", "WARNING")

try:
    from dotenv import load_dotenv
    if os.environ.get("RUBIKSQL_IMMUTABLE_KNOWLEDGE") != "1":
        load_dotenv(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".env"),
            override=False,
        )
except ImportError:
    pass

import json
import re
import sys
import tempfile
import threading
from functools import wraps
from inspect import signature
from pathlib import Path
from types import SimpleNamespace
from collections.abc import Mapping

import heavenbase as hb
import sqlalchemy as sa

from rubiksql_hb.knowledge_session import knowledge_sessions
from rubiksql_hb.knowledge_generation import retrieval_options
from rubiksql_hb.identifiers import RelationIdentifier
from rubiksql_hb.profile_runtime import (
    ActiveProfileView,
    assert_profile_control_capabilities,
    require_active_profile,
    require_queryable_active_profile,
    search_active_profile_vectors,
)
from rubiksql_hb.redaction import (
    isolated_process_output,
    public_error_envelope,
    public_error_text,
)
from rubiksql_hb.schema import normalize_rule_scope
from rubiksql_hb.source import SourceRegistry, SourceSpec
from rubiksql_hb.workspace import (
    ALL_ENTITIES,
    BACKENDS_FILE_ENV,
    PROFILE_ENTITIES,
    assert_profile_capabilities,
    backend_environment_references,
    load_backend_config,
    open_workspace,
)
from rubiksql_hb.register import register_db as _register_db
from rubiksql_hb.tools.schema import db_info, tab_info, col_info, fuzzy_enum, fuzzy_enum_values, fd_check as _fd_check
from rubiksql_hb.tools.grain import audit_measure_grain as _audit_measure_grain
from rubiksql_hb.tools.sql import (
    ExternalRelationScope,
    exec_sql,
    exec_session,
    save_temp,
    list_session_tables,
    close_session as _close_session,
    sweep_sessions,
    submit_sql as _submit_sql,
)
from rubiksql_hb.tools.knowledge import (
    read_examples, add_example, add_synonym, resolve_synonyms,
    get_rules as _get_rules, match_rule_triggers as _match_rule_triggers,
    save_rule as _save_rule, update_rule as _update_rule,
    query_knowledge as _query_knowledge, QUERY_LIMIT_MAX as _QUERY_LIMIT_MAX,
    QUERY_ENTITIES as _QUERY_ENTITIES, query_frame as _query_frame,
    _frame_vocab as _normalize_knowledge_spec,
    _normalize_where as _normalize_knowledge_where,
)
from rubiksql_hb.tools.template import render_sql_template

# ── Data directory ────────────────────────────────────────────────────────────
# Set RUBIKSQL_DATA_DIR to control where db, chroma, and registry are stored.
# Default: ~/.rubiksql_hb/
_DATA_DIR = os.environ.get("RUBIKSQL_DATA_DIR", os.path.expanduser("~/.rubiksql_hb"))
os.makedirs(_DATA_DIR, exist_ok=True)
_WORKSPACE_ID = os.environ.get("RUBIKSQL_WORKSPACE_ID", "rubiksql_server")

# HeavenBase applies sqlite pragmas natively (per-engine, from backend config)
# since 0.1.1.x — the old global SQLAlchemy connect-event hack is retired. The pragmas
# list REPLACES the provider defaults, so restate them all; busy_timeout is
# raised from the 6 s default to the 120 s value tuned for concurrent eval.
_SQLITE_PRAGMAS = [
    "PRAGMA foreign_keys = ON;",
    "PRAGMA journal_mode = WAL;",
    "PRAGMA synchronous = NORMAL;",
    "PRAGMA busy_timeout = 120000;",
]

_POOL = {"connect_args": {"timeout": 60}}


def _workspace_open_kwargs() -> dict[str, object]:
    """Resolve one authoritative HeavenBase backend configuration.

    Omitting :data:`RUBIKSQL_BACKENDS_FILE` preserves the persistent SQLite and
    Chroma defaults for a local deployment. Once the variable is present, even as an empty
    string, its JSON file is authoritative and any invalid or incomplete mapping
    fails closed in :func:`load_backend_config`.
    """
    if BACKENDS_FILE_ENV not in os.environ:
        return {"pragmas": _SQLITE_PRAGMAS, "pool": _POOL}
    return {"backends": load_backend_config(os.environ[BACKENDS_FILE_ENV])}

#: The process-wide workspace and the toolkit built from it, created on first use.
#: Building them cost 16.5 s of the 17 s that ``import rubiksql_hb.server`` used to take (the
#: import chain itself is 1.3 s): ``HeavenBase(...)`` is 8.8 s and each of the six
#: ``register()`` calls ~1.1 s — flat per entity, not per vector field. Paying that at *import*
#: time meant anything that merely wanted a name out of this module built a whole SQLite +
#: Chroma workspace as a side effect; two subprocess tests only needed ``_db_url`` and were
#: timing out at 120 s under load. Nothing here needs the workspace to exist at import time —
#: the tool functions are plain functions and reach it through :func:`_workspace`.
_WS: hb.HeavenBase | None = None
_TOOLKIT = None
#: Deferring construction reintroduces a race the module-level version could not have: nl2sql
#: runs tool calls from threads (``threading.Thread`` for the agent loop, ``concurrent.futures``
#: for the candidates), so two first-callers could each see ``None`` and build a second
#: workspace over the same SQLite + Chroma directory. One lock covers both getters because the
#: toolkit is built from the workspace.
_BOOT_LOCK = threading.RLock()   # 可重入:_mcp_toolkit 持锁时会调 _workspace


def _open_server_workspace(
    *,
    backends: Mapping[str, object] | None,
) -> hb.HeavenBase:
    """Build the process workspace from one already-resolved backend snapshot."""
    entities = (
        PROFILE_ENTITIES
        if any(
            _SOURCE_REGISTRY[source_id].is_external
            and _SOURCE_REGISTRY[source_id].profile
            for source_id in _SOURCE_REGISTRY
        )
        else ALL_ENTITIES
    )
    open_kwargs = (
        _workspace_open_kwargs()
        if backends is None
        else {"backends": backends}
    )
    open_kwargs.update(retrieval_options())
    return open_workspace(
        _DATA_DIR,
        entities=entities,
        workspace_id_value=_WORKSPACE_ID,
        toolkit=True,
        retrieval_exact=True,
        **open_kwargs,
    )


def _workspace(
    *,
    backends: Mapping[str, object] | None = None,
) -> hb.HeavenBase:
    """The workspace this module serves from, opened on first use.

    An explicit ``backends`` mapping is accepted only for the first
    initialization. It is passed through by identity so a readiness caller can
    resolve deployment configuration once and reuse that exact snapshot. Any
    later override fails closed instead of pretending to replace live process
    state.

    Args:
        backends (Mapping[str, object] | None): Optional already-resolved native
            HeavenBase backend mapping for first initialization only.

    Returns:
        heavenbase.HeavenBase: The process-wide workspace, built at most once per process.
        ``toolkit=True`` only here — this is the one whose ``to_mcp()`` builds the served toolkit.

    Raises:
        RuntimeError: An override is supplied after workspace initialization.
    """
    global _WS
    if backends is not None:
        with _BOOT_LOCK:
            if _WS is not None:
                raise RuntimeError(
                    "RubikSQL server workspace is already initialized; "
                    "backend override rejected"
                )
            _WS = _open_server_workspace(backends=backends)
            return _WS
    if _WS is None:                                   # 无锁快路径:建好之后每次调用都走这里
        with _BOOT_LOCK:
            if _WS is None:                           # 拿到锁后重查 —— 可能已被别的线程建好
                _WS = _open_server_workspace(backends=None)
    return _WS

# ── Business workspace aliases ─────────────────────────────────────────────────

_WS_CACHE: dict[str, hb.HeavenBase] = {}
#: Serialize alias creation per source. _workspace separately serializes shared backend initialization.
_WS_LOCKS: dict[str, threading.RLock] = {}
_WS_LOCKS_GUARD = threading.Lock()


def _ws_lock(db_id: str) -> threading.RLock:
    """The lock for one database's workspace, created on first ask.

    Args:
        db_id (str): Database identifier.

    Returns:
        threading.RLock: The same lock object for the same ``db_id``, always.
    """
    with _WS_LOCKS_GUARD:
        return _WS_LOCKS.setdefault(db_id, threading.RLock())


def _ws_for(db_id: str) -> hb.HeavenBase:
    """The workspace serving one database, opened once per process.

    Args:
        db_id (str): Database identifier.

    Returns:
        heavenbase.HeavenBase: The explicitly configured shared business workspace.
    """
    hit = _WS_CACHE.get(db_id)
    if hit is not None:                       # 无锁快路径:开过之后每次调用都走这里
        return hit
    with _ws_lock(db_id):
        hit = _WS_CACHE.get(db_id)
        if hit is not None:                   # 拿到锁后重查 —— 可能已被别的线程开好
            return hit
        return _open_ws_for(db_id)


def _open_ws_for(db_id: str) -> hb.HeavenBase:
    """Use the explicitly configured HB workspace for every business source."""
    _WS_CACHE[db_id] = _workspace()
    return _WS_CACHE[db_id]


# ── DB registry ───────────────────────────────────────────────────────────────
_DB_REGISTRY: dict[str, str] = {}
_REGISTRY_FILE = os.path.join(_DATA_DIR, "db_registry.json")
_SOURCE_REGISTRY_FILE = os.environ.get(
    "RUBIKSQL_SOURCE_REGISTRY",
    os.path.join(_DATA_DIR, "sources.json"),
)


def _load_source_registry(path: str, *, explicit: bool) -> SourceRegistry:
    """Load an authoritative registry or create only the implicit local default."""
    if os.path.exists(path):
        return SourceRegistry.load(path)
    if explicit:
        raise FileNotFoundError(
            "RUBIKSQL_SOURCE_REGISTRY points to a missing registry file"
        )
    return SourceRegistry()


_SOURCE_REGISTRY = _load_source_registry(
    _SOURCE_REGISTRY_FILE,
    explicit="RUBIKSQL_SOURCE_REGISTRY" in os.environ,
)
_SOURCE_DATABASES: dict[str, hb.Database] = {}
_SOURCE_LOCK = threading.RLock()


def _runtime_secret_values() -> tuple[str, ...]:
    """Return live connection values that model-visible errors must never echo."""
    names = {
        spec.credential_env
        for source_id in _SOURCE_REGISTRY
        if (spec := _SOURCE_REGISTRY[source_id]).credential_env is not None
    }
    backend_path = os.environ.get(BACKENDS_FILE_ENV)
    if backend_path:
        try:
            with open(backend_path, encoding="utf-8") as stream:
                backend_data = json.load(stream)
            names.update(backend_environment_references(backend_data))
        except (OSError, TypeError, ValueError):
            # Startup parses the same authoritative file and will fail closed.
            # Error rendering itself must stay total and must not mask that cause.
            pass
    return tuple(os.environ.get(name, "") for name in names)


def _public_error(
    error: object,
    *,
    code: str = "BACKEND_OPERATION_FAILED",
    stage: str = "MCP_TOOL",
) -> str:
    """Render an untrusted provider failure without inspecting its message."""
    return public_error_envelope(error, code=code, stage=stage)


def _public_input_error(error: object) -> str:
    """Render text only at a boundary proven to contain caller input diagnostics."""
    return public_error_text(error, secrets=_runtime_secret_values())


_SAFE_EXTERNAL_SQL_ERRORS = frozenset(
    {
        "sql must be a non-empty read-only statement",
        "external query requires a configured relation allowlist",
        "only read-only SELECT/WITH statements are allowed for external sources",
        "external query table functions and dynamic relations are not allowed",
        "external query relation identifiers must be simple and unquoted",
        "external query physical relations must use schema.table qualification",
        "Oracle external queries cannot use catalog-qualified relations",
        "external query relation is outside configured relation allowlist",
        "external query catalog is outside configured catalog",
        "external query relation scope could not be verified",
        "external result contains duplicate column names; assign a unique SQL alias "
        "to every projected column",
    }
)
_SAFE_EXTERNAL_SQL_ERROR_PATTERNS = (
    (
        re.compile(
            r"external query relation '[A-Za-z_][A-Za-z0-9_$#]*\."
            r"[A-Za-z_][A-Za-z0-9_$#]*' is outside configured relation allowlist"
        ),
        "external query relation is outside configured relation allowlist",
    ),
    (
        re.compile(
            r"external query catalog '[A-Za-z_][A-Za-z0-9_$#]*' is outside configured "
            r"catalog '(?:[A-Za-z_][A-Za-z0-9_$#]*)?'"
        ),
        "external query catalog is outside configured catalog",
    ),
    (
        re.compile(r"external result has [0-9]+ columns; maximum is [0-9]+"),
        "external result exceeds configured column limit",
    ),
    (
        re.compile(
            r"external result column metadata exceeds the serialized payload maximum of "
            r"[0-9]+ bytes"
        ),
        "external result column metadata exceeds configured payload limit",
    ),
)


def _safe_external_sql_error(error: object) -> str | None:
    """Return an internally generated input/limit diagnostic, never provider text."""
    if not isinstance(error, str):
        return None
    if error in _SAFE_EXTERNAL_SQL_ERRORS:
        return error
    for pattern, public_text in _SAFE_EXTERNAL_SQL_ERROR_PATTERNS:
        if pattern.fullmatch(error):
            return public_text
    return None


def _sanitize_sql_result(result: dict, *, external: bool) -> dict:
    """Separate safe SQL-input diagnostics from untrusted provider failures."""
    if "error" not in result:
        return result
    if not external:
        # The local SQLite executor is SQLite-only and its diagnostics are needed for
        # iterative SQL repair. This path cannot contain an enterprise provider DSN.
        return {**result, "error": public_error_text(result["error"], secrets=_runtime_secret_values(),
                                                   max_chars=max(2000, len(str(result["error"]))))}
    safe_error = _safe_external_sql_error(result["error"])
    if safe_error is not None:
        return {**result, "error": safe_error}
    return {
        **result,
        "error": _public_error(
            result["error"],
            code="SOURCE_QUERY_FAILED",
            stage="SOURCE_EXECUTE",
        ),
    }


def _source_target_error(db_id: str, error: Exception) -> dict[str, str]:
    """Return a useful source-open failure while keeping live DSNs out of the result."""
    spec = _SOURCE_REGISTRY.get(db_id)
    envelope = _public_error(
        error,
        code="SOURCE_OPEN_FAILED",
        stage="SOURCE_OPEN",
    )
    if spec is None:
        return {"error": f"source '{db_id}' configuration failed: {envelope}"}
    return {
        "error": (
            f"{envelope}; source '{db_id}' is unavailable; verify runtime "
            f"environment variable {spec.credential_env!r}, driver, TLS, and connectivity"
        )
    }


def _url_to_relative(url: str) -> str:
    if url.lower().startswith("sqlite:///"):
        path = url[len("sqlite:///"):]
        if os.path.isabs(path):
            try:
                return "sqlite:///" + os.path.relpath(path, _DATA_DIR)
            except ValueError:
                pass
    return url


def _url_to_absolute(url: str) -> str:
    if url.lower().startswith("sqlite:///"):
        path = url[len("sqlite:///"):]
        if not os.path.isabs(path):
            return "sqlite:///" + os.path.normpath(os.path.join(_DATA_DIR, path))
    return url


def _load_registry() -> None:
    if not os.path.exists(_REGISTRY_FILE):
        return
    with open(_REGISTRY_FILE, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not all(
        isinstance(db_id, str) and isinstance(url, str)
        for db_id, url in data.items()
    ):
        raise TypeError("db_registry.json must map string db_ids to string SQLite URLs")
    validated: dict[str, str] = {}
    for db_id, url in data.items():
        absolute = _url_to_absolute(url)
        SourceSpec(source_id=db_id, provider="sqlite", url=absolute)
        validated[db_id] = absolute
    _DB_REGISTRY.update(validated)


def _persist_registry() -> None:
    data = {db_id: _url_to_relative(url) for db_id, url in _DB_REGISTRY.items()}
    target_dir = os.path.dirname(os.path.abspath(_REGISTRY_FILE))
    os.makedirs(target_dir, exist_ok=True)
    temporary = ""
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=target_dir,
            prefix=f".{os.path.basename(_REGISTRY_FILE)}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = stream.name
            json.dump(data, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, _REGISTRY_FILE)
    finally:
        if temporary and os.path.exists(temporary):
            os.remove(temporary)


def _assert_registry_disjoint(
    db_registry: dict[str, str],
    source_registry: SourceRegistry,
) -> None:
    """Reject identifiers whose execution and prompt metadata would use different sources."""
    collisions = sorted(set(db_registry) & set(source_registry))
    if collisions:
        names = ", ".join(collisions)
        raise RuntimeError(
            "source identifiers occur in both db_registry.json and sources.json: " + names
        )


_load_registry()
_assert_registry_disjoint(_DB_REGISTRY, _SOURCE_REGISTRY)


def _db_url(db_id: str) -> str | None:
    """Return an explicitly registered local SQLite execution URL, if any."""
    spec = _SOURCE_REGISTRY.get(db_id)
    if spec is not None and spec.is_external:
        return None
    return _DB_REGISTRY.get(db_id)


def _db_target(db_id: str) -> str | hb.Database | None:
    """Resolve a local SQLite URL or one runtime-only external database facade.

    Source registry loading is credential-free.  The environment variable holding an Oracle
    or Trino DSN is dereferenced only here, on first execution, and the resulting facade is
    cached for the process lifetime.
    """
    spec = _SOURCE_REGISTRY.get(db_id)
    url = _db_url(db_id)
    if url is not None:
        return url
    if spec is None:
        return None
    database = _SOURCE_DATABASES.get(db_id)
    if database is not None and not bool(getattr(database, "disposed", False)):
        return database
    with _SOURCE_LOCK:
        database = _SOURCE_DATABASES.get(db_id)
        if database is None or bool(getattr(database, "disposed", False)):
            _SOURCE_DATABASES.pop(db_id, None)
            database = spec.database()
            _SOURCE_DATABASES[db_id] = database
        return database


def _external_sql_scope(db_id: str) -> ExternalRelationScope | None:
    """Return the explicit relation policy for an external SQL execution."""
    spec = _SOURCE_REGISTRY.get(db_id)
    if spec is None or not spec.is_external:
        return None
    return ExternalRelationScope(
        provider=spec.provider,
        relations=spec.relation_refs,
        catalog=spec.catalog,
    )


def _active_profile_for(db_id: str) -> ActiveProfileView | None:
    """Pin one active profile whose row scope still matches the source allowlist."""
    spec = _SOURCE_REGISTRY.get(db_id)
    if spec is None or not spec.is_external or not spec.profile:
        return None
    view = require_active_profile(db_id, workspace=_ws_for(db_id))
    active_relations = {record.relation_id for record in view.records}
    if active_relations != set(spec.relations):
        raise RuntimeError(
            f"active profile scope for source {db_id!r} does not match its configured relation"
        )
    return view


def _assert_external_profiles_ready(workspace: hb.HeavenBase) -> None:
    """Fail startup unless every configured exact-daily publication is usable."""
    for source_id in _SOURCE_REGISTRY:
        spec = _SOURCE_REGISTRY[source_id]
        if not spec.is_external or not spec.profile:
            continue
        try:
            require_queryable_active_profile(
                workspace,
                source_id,
                expected_relations=spec.relations,
            )
        except Exception:
            raise RuntimeError(
                "active profile is unavailable for "
                f"external source {source_id!r}; verify publication state, logical "
                "main/vec rows, grants, and connectivity"
            ) from None


def _external_relation_probe_sql(
    spec: SourceSpec,
    relation: RelationIdentifier,
) -> str:
    """Build a zero-row SELECT that proves access to one allowlisted relation."""
    return f"SELECT 1 FROM {relation.to_sql(spec.dialect)} WHERE 1 = 0"


def _assert_external_sources_ready() -> None:
    """Fail startup unless every external source and allowlisted relation is readable."""
    for source_id in _SOURCE_REGISTRY:
        spec = _SOURCE_REGISTRY[source_id]
        if not spec.is_external:
            continue
        database: hb.Database | None = None
        failed = False
        try:
            target = _db_target(source_id)
            if target is None or isinstance(target, str):
                raise RuntimeError("external source did not resolve to a database facade")
            database = target
            statements = [
                sa.select(sa.literal(1)),
                *(
                    sa.text(_external_relation_probe_sql(spec, relation))
                    for relation in spec.relation_refs
                ),
            ]
            for index, statement in enumerate(statements):
                response = database.execute(
                    statement,
                    readonly=True,
                    safe=True,
                )
                try:
                    if not response.ok:
                        raise RuntimeError(
                            response.error_type or "read-only source probe failed"
                        )
                    if index == 0:
                        try:
                            next(iter(response))
                        except StopIteration:
                            raise RuntimeError(
                                "read-only liveness query returned no row"
                            ) from None
                finally:
                    response.close()
        except Exception:
            failed = True
        finally:
            if failed and database is not None:
                with _SOURCE_LOCK:
                    if _SOURCE_DATABASES.get(source_id) is database:
                        del _SOURCE_DATABASES[source_id]
                try:
                    database.dispose()
                except Exception:
                    failed = True
        if failed:
            raise RuntimeError(
                "external read-only source is unavailable for "
                f"source {source_id!r}; verify runtime environment variable "
                f"{spec.credential_env!r}, driver, TLS, grants, and connectivity"
            ) from None


# ── MCP tool functions ────────────────────────────────────────────────────────

def _serial(tool):
    """Mark a tool whose calls must not overlap within one model round.

    HeavenBase runs a round's independent tool calls concurrently. Tools that
    write knowledge or depend on session state (intermediate tables, retained
    virtual ids) carry ``__tool_serial__`` so the loop keeps their round in
    call order; read-only tools stay unmarked and may run in parallel.

    Args:
        tool: Tool function to mark in place.

    Returns:
        The same function, marked.
    """
    tool.__tool_serial__ = True
    return tool


def _with_model_sql_capture(tool):
    """Keep complete SQL rows in the locally launched consumer's existing pager.

    No model-visible parameter or extra tool is added. Only this process's
    trusted launch environment selects the writable root; request metadata can
    identify an already-created run directory beneath that root.
    """
    @wraps(tool)
    def call(*args, **kwargs):
        from fastmcp.server.dependencies import get_context
        try:
            context = get_context().request_context
        except RuntimeError:
            context = None
        metadata = (getattr(context, "meta", None) or {}).get("rubiksql.io/model-result")
        root = os.environ.get("RUBIKSQL_MODEL_RESULTS_ROOT")
        if metadata is None or not root:
            return tool(*args, **kwargs)
        if not isinstance(metadata, dict) or set(metadata) != {"run_id", "owner", "db_id", "version"}:
            raise ValueError("invalid model SQL result scope")
        run_id = metadata["run_id"]
        if not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise ValueError("invalid model SQL result run")
        arguments = signature(tool).bind(*args, **kwargs).arguments
        if arguments.get("db_id") != metadata["db_id"]:
            raise ValueError("model SQL result source does not match tool source")
        directory = Path(root).resolve() / run_id
        if directory.resolve().parent != Path(root).resolve() or not directory.is_dir():
            raise ValueError("model SQL result run is not owned by this local transport")
        from rubik_engine.runs.tool_results import ToolResultPages
        from rubiksql_hb.tools.sql import capture_sql_result
        source = SimpleNamespace(id=metadata["db_id"], meta=SimpleNamespace(version=metadata["version"]), allowed_tables=[])
        pages = ToolResultPages(SimpleNamespace(sources=[source]), metadata["owner"], directory, run_id=run_id)
        with capture_sql_result(lambda columns, rows: pages.capture_sql_rows(tool.__name__, columns, rows)):
            result = tool(*args, **kwargs)
        receipt = pages.sql_result_receipt(result)
        if receipt is None:
            return result
        return {**result, "__rubiksql_model_sql_result": {
            **metadata, "row_store_id": receipt["result_id"], "row_count": receipt["row_count"]}}

    return call


@_serial
def register_database(db_id: str, url: str, desc: str = "") -> str:
    """Register one local SQLite business database and its knowledge metadata."""
    spec = SourceSpec(source_id=db_id, provider="sqlite", url=url)
    validated_url = spec.url
    if validated_url is None:  # Defensive type narrowing; SourceSpec requires this branch.
        raise RuntimeError("validated SQLite source unexpectedly has no URL")
    with _SOURCE_LOCK:
        if db_id in _DB_REGISTRY or _SOURCE_REGISTRY.get(db_id) is not None:
            raise ValueError(f"db_id '{db_id}' is already registered")
        result = _register_db(
            db_id=db_id,
            url=validated_url,
            workspace=_ws_for(db_id),
            desc=desc,
        )
        _DB_REGISTRY[db_id] = validated_url
        try:
            _persist_registry()
        except Exception:
            del _DB_REGISTRY[db_id]
            raise
    return f"Registered '{db_id}': {result['tables']} tables, {result['columns']} columns, {result['enum_values']} enum values."


@_serial
def register_business_source(spec: SourceSpec, desc: str = "") -> str:
    """Register an Oracle or Trino-Hive source without persisting its credentials.

    This is an operator-facing Python API rather than an LLM tool.  The supplied specification
    persists only a credential environment-variable name; schema reflection uses the runtime
    secret and is metadata-only.  Business rows are never copied into the knowledge base.
    """
    global _SOURCE_REGISTRY
    if not isinstance(spec, SourceSpec):
        raise TypeError(f"spec must be SourceSpec, got {type(spec).__name__}")
    if not spec.is_external:
        raise ValueError("register_business_source accepts Oracle or Trino-Hive sources only")
    if not spec.relations:
        raise ValueError(
            "register_business_source requires a non-empty relation allowlist"
        )
    if any(relation.schema is None for relation in spec.relation_refs):
        raise ValueError(
            "register_business_source relations must be schema-qualified"
        )
    with _SOURCE_LOCK:
        if spec.source_id in _DB_REGISTRY or _SOURCE_REGISTRY.get(spec.source_id) is not None:
            raise ValueError(f"db_id '{spec.source_id}' is already registered")
        next_registry = SourceRegistry(
            [_SOURCE_REGISTRY[source_id] for source_id in _SOURCE_REGISTRY]
        )
        next_registry.register(spec)
        _assert_registry_disjoint(_DB_REGISTRY, next_registry)
        # Workspace creation is the explicit HeavenBase package-setup boundary.
        # Establish it before constructing a standalone source facade so a fresh
        # machine does not depend on an earlier process having indexed dialects.
        workspace = _workspace()
        database = spec.database()
        try:
            if spec.profile:
                for entity in PROFILE_ENTITIES:
                    workspace.register(entity)
                assert_profile_control_capabilities(workspace)
                assert_profile_capabilities(workspace)
            result = _register_db(
                db_id=spec.source_id,
                url=database,
                workspace=workspace,
                desc=desc,
                schemas=spec.schemas,
                relations=spec.relation_refs,
                include_statistics=False,
            )
            next_registry.dump(_SOURCE_REGISTRY_FILE)
        except Exception:
            database.dispose()
            raise
        _SOURCE_REGISTRY = next_registry
        _SOURCE_DATABASES[spec.source_id] = database
    return (
        f"Registered read-only {spec.kind} source '{spec.source_id}': "
        f"{result['tables']} tables, {result['columns']} columns; data profiling deferred."
    )


def get_db_info(db_id: str) -> dict:
    """Return the full schema (all tables and columns) for a registered database.

    External table rows keep ``table`` as the stable source-scoped relation ID
    used by profile/filter tools and add ``sql_relation`` as the fully quoted
    provider SQL name that query-generation clients should use verbatim.
    """
    try:
        result = db_info(_ws_for(db_id), db_id)
        spec = _SOURCE_REGISTRY.get(db_id)
        if spec is not None and "error" not in result:
            if spec.is_external:
                relations = {
                    relation.stable_id: relation for relation in spec.relation_refs
                }
                tables = result.get("tables")
                if not isinstance(tables, list):
                    raise RuntimeError(
                        "external schema result did not contain a table list"
                    )
                for table in tables:
                    if not isinstance(table, dict):
                        raise RuntimeError(
                            "external schema result contained an invalid table row"
                        )
                    relation = relations.get(table.get("table"))
                    if relation is None:
                        raise RuntimeError(
                            "external schema result was outside the registered relation scope"
                        )
                    table["sql_relation"] = relation.to_sql(spec.dialect)
            result["source"] = {
                "kind": spec.kind,
                "dialect": spec.dialect,
                "readonly": True,
                "catalog": spec.catalog,
                "schemas": list(spec.schemas),
            }
        return result
    except Exception as e:
        return {"error": f"get_db_info failed: {_public_error(e)}"}


def get_tab_info(db_id: str, table_name: str) -> dict:
    """Return metadata and columns for a single table."""
    try:
        return tab_info(_ws_for(db_id), db_id, table_name)
    except Exception as e:
        return {"error": f"get_tab_info failed: {_public_error(e)}"}


def get_col_info(db_id: str, table_name: str, col_name: str = "") -> dict:
    """Return profile_desc for columns (value formats, nulls, ranges, sentinels). Structural info
    (type, PK/FK, desc) is already in get_db_info — this tool adds the statistical layer only.
    Measured lines (Values / Range / NULL / Rows / Docs-vs-data) are executed facts — where the
    documented text disagrees with them, trust the measurement.
    col_name omitted: return profile_desc for all columns in the table.
    col_name provided: return profile_desc for that single column (fuzzy name correction built in)."""
    try:
        return col_info(
            _ws_for(db_id),
            db_id,
            table_name,
            col_name,
            active_profile=_active_profile_for(db_id),
        )
    except Exception as e:
        return {"error": f"get_col_info failed: {_public_error(e)}"}


# `[]` / `None` 作默认值是按契约选的,不是随手写的:这几个签名会被序列化进发给候选模型的
# JSON schema。写成 `list[str] | None = None` 时 heavenbase 表达不出这个 union,会把
# type/items 一起丢掉,只剩 {"default": null} —— 模型就看不出这是字符串数组了。
# 共享可变默认在此安全:两处拿到后立刻 `... or None`,从不就地修改那个 list。
# 修改这些签名前,用 tests/test_mcp_contract.py 验证模型可见工具契约。
def search_columns(db_id: str, keyword: str, table_names: list[str] = [], top_k: int = 10) -> list:
    """Vector-search columns by keyword to find enum/categorical matches."""
    try:
        active_profile = _active_profile_for(db_id)
        if active_profile is not None:
            return search_active_profile_vectors(
                _ws_for(db_id),
                active_profile,
                keyword,
                table_names=table_names or None,
                top_k=top_k,
            )
        return fuzzy_enum(_ws_for(db_id), db_id, keyword, table_names=table_names or None,
                          top_k=top_k, include_profile=True)
    except Exception as e:
        return [{"error": f"search_columns failed: {_public_error(e)}"}]


def search_values(db_id: str, keyword: str, table_names: list[str] = [], col_names: list[str] = [], top_k: int = 10) -> dict:
    """Vector-search actual cell values to find enum values matching a keyword.
    Use this when you know the concept (e.g. '已发货') but need to find the exact stored value
    (e.g. 'shipped'). `score` is the ranking key; `semantic_score` (meaning closeness) and
    `spelling_score` (character overlap) are its two components. The model-facing result
    uses strict JSON with positional rows;
    interpret values with normal JSON types and decode JSON string escapes before copying
    a stored value into SQL."""
    try:
        return fuzzy_enum_values(_ws_for(db_id), db_id, keyword, table_names=table_names or None, col_names=col_names or None, top_k=top_k, url=_db_url(db_id))
    except Exception as e:
        return {"error": f"search_values failed: {_public_error(e)}"}


@_serial
def run_sql(db_id: str, sql: str, session_id: str = "") -> dict:
    """Execute a SQL query and return results. Sees the base tables plus any intermediate
    tables saved this run via save_sql_as_table (session_id is injected by the agent)."""
    try:
        scope = _external_sql_scope(db_id)
        target = _db_target(db_id)
    except Exception as exc:
        return _source_target_error(db_id, exc)
    if target is None:
        return {"error": f"db_id '{db_id}' not registered. Call register_database first."}
    return _sanitize_sql_result(
        exec_session(target, sql, session_id, external_scope=scope),
        external=scope is not None or not isinstance(target, str),
    )


def run_sql_base(db_id: str, sql: str, session_id: str = "") -> dict:
    """Execute a SQL query against the BASE TABLES ONLY — the SAME conditions as
    submit_final_sql (your run's intermediate tables are NOT visible). Use this to verify a
    self-contained final answer before submitting: if it passes here it will pass submit."""
    try:
        scope = _external_sql_scope(db_id)
        target = _db_target(db_id)
    except Exception as exc:
        return _source_target_error(db_id, exc)
    if target is None:
        return {"error": f"db_id '{db_id}' not registered. Call register_database first."}
    return _sanitize_sql_result(
        exec_sql(target, sql, external_scope=scope),
        external=scope is not None or not isinstance(target, str),
    )


@_serial
def save_sql_as_table(db_id: str, sql: str, table_name: str, session_id: str = "") -> dict:
    """Run SQL and save the result as a named intermediate table for THIS run, reusable by
    name in later run_sql. It is private to this run and never touches the base DB.
    submit_final_sql runs WITHOUT these intermediates, so inline them into a self-contained
    base-table SQL before submitting."""
    try:
        target = _db_target(db_id)
    except Exception as exc:
        return _source_target_error(db_id, exc)
    if target is None:
        return {"error": f"db_id '{db_id}' not registered."}
    return save_temp(target, sql, table_name, session_id)


@_serial
def list_temp_tables(db_id: str, session_id: str = "") -> list:
    """List the intermediate tables saved this run via save_sql_as_table."""
    return list_session_tables(session_id)


@_serial
def close_session(session_id: str, db_id: str = "") -> dict:
    """Drop this run's intermediates and retained virtual knowledge ids."""
    _close_session(session_id)
    knowledge_sessions.close(session_id)
    return {"closed": session_id}


def get_examples(
    db_id: str,
    question: str,
    top_k: int = 12,
    session_id: str = "",
) -> list:
    """Retrieve similar NL→SQL examples or a session-retained three-column menu.

    In the default two-stage flow the model-facing menu contains only ``id``, ``question``,
    and ``sql_length``; ``id`` is backed by the structured row's session-local ``virtual_id``.
    The full SQL and retrieval metadata remain in the session payload for
    :func:`expand_examples`.
    """
    if not session_id:
        return [{"error": "get_examples failed: session_id is required for virtual example ids"}]
    try:
        rows = read_examples(
            _ws_for(db_id), db_id, question, top_k=top_k, menu=True,
        )
        out = []
        for row in rows:
            if row.get("error"):
                out.append(row)
                continue
            source_id = str(row.get("entity_id") or row.get("object_id") or "")
            virtual_id = knowledge_sessions.retain(
                session_id, "example", db_id, source_id, row,
            )
            public = {
                "virtual_id": virtual_id,
                "question": row.get("question"),
                "sql_length": len(row.get("sql") or ""),
            }
            out.append(public)
        return out
    except Exception as e:
        return [{"error": f"get_examples failed: {_public_error(e)}"}]


def expand_examples(
    db_id: str,
    virtual_ids: list[str],
    session_id: str = "",
) -> list:
    """Read cached question + SQL payloads for virtual ids from the current session."""
    if not session_id:
        return [{"error": "expand_examples failed: session_id is required for virtual example ids"}]
    try:
        out = []
        for virtual_id in list(virtual_ids or []):
            payload = knowledge_sessions.resolve(
                session_id, "example", db_id, virtual_id,
            )
            if payload is None:
                out.append({
                    "virtual_id": virtual_id,
                    "error": "unknown example virtual id for this session and database",
                })
                continue
            out.append({
                "virtual_id": str(virtual_id).strip().upper(),
                "question": payload.get("question"),
                "sql": payload.get("sql"),
            })
        return out
    except Exception as e:
        return [{"error": f"expand_examples failed: {_public_error(e)}"}]


get_examples.__doc__ = (
    "Retrieve a MENU of similar historical questions with exactly id, question, and sql_length "
    "(Python Unicode character count), WITHOUT SQL or persistent ids. Each id is a session-local "
    "E-id. Full question + SQL payloads and retrieval metadata are already retained in this "
    "session. Pick the few most relevant and call expand_examples(virtual_ids) with their E-ids."
)


@_serial
def save_example(db_id: str, question: str, sql: str, tables: list[str] = None, difficulty: str = "medium") -> str:
    """Save a validated NL→SQL pair to the knowledge base for future retrieval.

    Pass `question` exactly as it reached you, hint block included — retrieval compares the
    stored question's embedding against the next question's, so a stripped-down paraphrase is
    matched against text nobody will ask. Omit `tables` and it is read out of the SQL.
    """
    return add_example(_ws_for(db_id), db_id, question, sql, tables=tables, difficulty=difficulty)


@_serial
def save_synonym(db_id: str, table_name: str, synonym: str, canonical: str, col_name: str = "") -> str:
    """Store a synonym mapping so user terms are resolved to canonical schema names."""
    return add_synonym(_ws_for(db_id), db_id, table_name, synonym, canonical, col_name=col_name)


def expand_synonyms(db_id: str, question: str) -> str:
    """Replace known synonyms in a question with canonical schema names."""
    try:
        return resolve_synonyms(_ws_for(db_id), db_id, question)
    except Exception as exc:
        return f"expand_synonyms failed: {_public_error(exc)}"


def check_functional_dependency(db_id: str, table: str, x_cols: list[str], y_cols: list[str]) -> dict:
    """Check whether columns X functionally determine columns Y (X → Y) in a table."""
    spec = _SOURCE_REGISTRY.get(db_id)
    if spec is not None and spec.is_external:
        return {
            "error": (
                "check_functional_dependency is not yet available for external sources; "
                "run an explicitly bounded read-only diagnostic query instead"
            )
        }
    url = _db_url(db_id)
    if not url:
        return {"error": f"db_id '{db_id}' not registered."}
    return _fd_check(url, table, x_cols, y_cols)


def _split_outside_quotes(text: str) -> list[str]:
    """Split on commas that sit outside quoted identifiers, so `"a,b"` stays one alias."""
    items: list[str] = []
    current: list[str] = []
    closing = ""
    for char in text:
        if closing:
            current.append(char)
            if char == closing:
                closing = ""
        elif char in "\"`[":
            current.append(char)
            closing = "]" if char == "[" else char
        elif char == ",":
            items.append("".join(current))
            current = []
        else:
            current.append(char)
    items.append("".join(current))
    return items


def _grain_alias_list(value: object) -> list[str]:
    """Read aliases written as a JSON array, a bracketed or comma-separated string, or one name.

    This tool's served schema (pinned in tests/mcp_contract_baseline.json) advertises
    `entity_key` and `measure_aliases` as plain strings, so models hand lists over in
    string clothing — whichever shape their tool-call habit suggests. The comma split is
    quote-aware (an alias literally containing a comma survives when quoted); per-item
    quoting is otherwise left alone — `tools.grain` resolves each name against the actual
    projection and reports what it did.
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        items: list[str] = [str(item) for item in value]
    else:
        text = str(value).strip()
        if not text:
            return []
        items = None
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = None
            items = (
                [str(item) for item in parsed] if isinstance(parsed, list)
                else _split_outside_quotes(text[1:-1])
            )
        if items is None:
            items = _split_outside_quotes(text)
    return [item.strip() for item in items if str(item).strip()]


def audit_measure_grain(
    db_id: str,
    source_sql: str,
    entity_key: str,
    measure_aliases: str = "",
) -> dict:
    """Compare source rows with the logical entities they represent.

    Args:
        db_id: Registered database identifier, injected by the agent runtime.
        source_sql: Unaggregated single `SELECT`/`WITH` query that projects
            `answer_entity_id` and optional measures under unique aliases.
        entity_key: One projected output alias identifying the answer entity. Quoted
            or misspelled aliases are mapped back; a `table.column` spelling is NOT —
            pass the alias the projection defines.
        measure_aliases: Optional projected aliases, comma-separated or a JSON array.
            An alias missing from the projection is skipped and named in `notes`, not
            an error. For cohort conditions, project `CASE WHEN ... THEN 1 END`.

    Returns:
        dict: Exact row/entity contribution statistics, witnesses, and notes, or
        an `error` field when the database or input is invalid.
    """
    source = _SOURCE_REGISTRY.get(db_id)
    if source is not None and source.is_external:
        return {
            "error": (
                "audit_measure_grain is not yet available for external sources; "
                "run an explicitly bounded read-only diagnostic query instead"
            )
        }
    url = _db_url(db_id)
    if not url:
        return {"error": f"db_id '{db_id}' not registered."}
    return _audit_measure_grain(
        url, source_sql, _grain_alias_list(entity_key), _grain_alias_list(measure_aliases)
    )


@_serial
def submit_final_sql(db_id: str, sql: str, session_id: str = "") -> dict:
    """Validate SQL syntax then execute it as the confirmed final answer."""
    try:
        scope = _external_sql_scope(db_id)
        target = _db_target(db_id)
    except Exception as exc:
        return _source_target_error(db_id, exc)
    if target is None:
        return {"error": f"db_id '{db_id}' not registered."}
    return _sanitize_sql_result(
        _submit_sql(target, sql, external_scope=scope),
        external=scope is not None or not isinstance(target, str),
    )


@_serial
def update_rule(
    db_id: str,
    virtual_id: str,
    desc: str,
    scope: str = "",
    session_id: str = "",
) -> dict:
    """Update a retained rule by its session-local R-id. Non-empty scope must be global or database."""
    if not session_id:
        return {"error": "update_rule failed: session_id is required for virtual rule ids"}
    try:
        source_id = knowledge_sessions.source_id(
            session_id, "rule", db_id, virtual_id,
        )
        if source_id is None:
            return {
                "error": (
                    "update_rule failed: unknown rule virtual id for this session and database"
                )
            }
        updated = _update_rule(
            _ws_for(db_id),
            db_id,
            source_id,
            desc,
            scope=scope,
        )
        if "error" in updated:
            return updated
        normalized_id = knowledge_sessions.retain(
            session_id, "rule", db_id, source_id, updated,
        )
        return {
            "virtual_id": normalized_id,
            **{key: value for key, value in updated.items() if key != "entity_id"},
        }
    except Exception as e:
        return {"error": f"update_rule failed: {_public_error(e)}"}


@_serial
def save_rule(
    db_id: str,
    title: str,
    desc: str,
    scope: str = "global",
    tags: list[str] = [],
    triggers: list[str] = [],
    example: str = "",
    session_id: str = "",
) -> dict:
    """Store a rule with scope global or database and return its session-local R-id."""
    if not session_id:
        return {"error": "save_rule failed: session_id is required for virtual rule ids"}
    try:
        normalized_scope = normalize_rule_scope(scope)
        source_id = _save_rule(
            _ws_for(db_id),
            db_id,
            title,
            desc,
            scope=normalized_scope,
            tags=tags,
            triggers=triggers,
            example=example,
        )
        if not source_id:
            raise RuntimeError("rule writer returned no persistent id")
        payload = {
            "entity_id": source_id,
            "scope": normalized_scope,
            "title": title,
            "desc": desc,
            "tags": tags or [],
        }
        if example:
            payload["example"] = example
        virtual_id = knowledge_sessions.retain(
            session_id, "rule", db_id, source_id, payload,
        )
        return {
            "virtual_id": virtual_id,
            **{key: value for key, value in payload.items() if key != "entity_id"},
        }
    except Exception as e:
        return {"error": f"save_rule failed: {_public_error(e)}"}


def get_rules(
    db_id: str,
    question: str,
    k: int = 20,
    session_id: str = "",
    exclude_ids: list[str] = [],
) -> list:
    """Retrieve and rerank rules with session-local virtual ids.

    Includes all of the asking user's own rules plus at most k ranked public rules.
    Two vector branches each nominate k candidates; reranking does not enumerate all
    public rules. Use query_knowledge(entity="rule") and follow next_args for that.
    """
    if not session_id:
        return [{"error": "get_rules failed: session_id is required for virtual rule ids"}]
    try:
        # Same virtual-to-source resolution match_rule_triggers performs, for the same
        # reason: the caller holds this run's R-ids, while the store is keyed by entity id.
        persistent_excludes = [
            source_id
            for virtual_id in exclude_ids
            if (
                source_id := knowledge_sessions.source_id(
                    session_id, "rule", db_id, virtual_id,
                )
            ) is not None
        ]
        rows = _get_rules(
            _ws_for(db_id), db_id, question, k=k, exclude_ids=persistent_excludes,
        )
        out = []
        for row in rows:
            if row.get("error"):
                out.append(row)
                continue
            source_id = str(row.get("entity_id") or "")
            virtual_id = knowledge_sessions.retain(
                session_id, "rule", db_id, source_id, row,
            )
            out.append({
                "virtual_id": virtual_id,
                **{key: value for key, value in row.items() if key != "entity_id"},
            })
        return out
    except Exception as e:
        return [{"error": f"get_rules failed: {_public_error(e)}"}]


def match_rule_triggers(
    db_id: str,
    text: str,
    exclude_ids: list[str] = [],
    session_id: str = "",
) -> list:
    """Runtime-only exact trigger matcher; this tool is hidden from model allowlists."""
    if not session_id:
        return [
            {"error": "match_rule_triggers failed: session_id is required for virtual rule ids"}
        ]
    try:
        persistent_excludes = [
            source_id
            for virtual_id in exclude_ids
            if (
                source_id := knowledge_sessions.source_id(
                    session_id, "rule", db_id, virtual_id,
                )
            ) is not None
        ]
        rows = _match_rule_triggers(
            _ws_for(db_id), db_id, text, exclude_ids=persistent_excludes,
        )
        out = []
        for row in rows:
            source_id = str(row.get("entity_id") or "")
            virtual_id = knowledge_sessions.retain(
                session_id, "rule", db_id, source_id, row,
            )
            out.append({
                "virtual_id": virtual_id,
                **{key: value for key, value in row.items() if key != "entity_id"},
            })
        return out
    except Exception as e:
        return [{"error": f"match_rule_triggers failed: {_public_error(e)}"}]


# `where: dict = {}` is the same deliberate contract choice documented above search_columns,
# for the same measured reason: spelling it `dict | None = None` makes heavenbase emit
# `{"default": null}` with NO `"type": "object"`, so the model stops knowing the parameter is
# an object at all. Safe here — the value is only read (`where or None`), never mutated.
#
# Docstring SHAPE is load-bearing, not taste. heavenbase serves
# `description = doc["summary"] or raw_doc`, and its parser (capsule/docstring.py) ends the
# summary at the `Args:` line and drops everything after it — per-parameter text reaches
# neither the description nor input_schema (audit_measure_grain's whole Args block is
# invisible to the model in the pinned baseline, which is why its call contract is restated
# in the judge prompt). So everything the MODEL must know lives ABOVE `Args:`, and the Args
# block below documents the same contract for humans. Second constraint from the same parser:
# a continuation line inside Args that contains a colon is read as a new parameter and then
# raises KeyError on the following line — it hard-crashes tool registration. Keep Args entries
# to one line each, or colon-free.
def _knowledge_entity(entity: object) -> tuple[str, type[hb.Entity]]:
    """Resolve a caller-supplied knowledge entity before opening any backend."""
    normalized = str(entity or "").strip().lower()
    cls = _QUERY_ENTITIES.get(normalized)
    if cls is None:
        raise ValueError(
            f"unknown entity {entity!r} — valid names are: " + ", ".join(_QUERY_ENTITIES)
        )
    return normalized, cls


def query_knowledge(
    db_id: str,
    entity: str,
    where: dict = {},
    limit: int = 50,
    session_id: str = "",
    offset: int = 0,
) -> dict | list:
    """Query the KNOWLEDGE BASE with exact filters — the business rules, NL→SQL examples, synonyms and schema metadata curated for this database. It does NOT read the SQL database's data; run_sql does that.
    It complements ranked similarity tools by returning one exact-filter page (default 50, hard cap 200). Each page contains records (up to 200). A page is not all matching knowledge: inspect truncated/complete and follow next_args with offset until truncated is false. Counts must use query_spec aggregation over stored records; Enum indexes can be incomplete or sample-based: from_sample and coverage_note describe their scope. Missing indexed values can still exist in the source; use SQL for full distinct counts or complete value lists.
    `entity` selects what to read, and each carries these fields: "rule" — scope, title, desc, tags, triggers, example. "example" — question, sql, tables, difficulty. "synonym" — table_name, col_name, synonym, canonical. "column" — table_name, name, datatype_orig, datatype_anno, desc, profile_desc, is_pk, fk_ref, disabled. "table" — name, desc, n_rows, pks, disabled. "enum_value" — table_name, col_name, value. Rule/example results carry session-local `virtual_id`; other entities may carry `entity_id`.
    `where` filters those fields exactly; omit it to enumerate every record of that entity. Operators are $eq $ne $in $contains $like $ilike $starts_with $gt $gte $lt $lte, plus $and / $or / $not over nested filters; for the list-valued fields (tables, tags, triggers, pks) use $contains, not $in.
    Worked examples. Every rule specific to the current database, which get_rules may not contain: query_knowledge(entity="rule", where={"scope": {"$eq": "database"}}). Every synonym defined for this database, which NO other tool exposes (expand_synonyms only rewrites the question): query_knowledge(entity="synonym"). Every CATEGORICAL column: query_knowledge(entity="column", where={"datatype_anno": {"$eq": "CATEGORICAL"}}). Every stored example whose SQL touches a table: query_knowledge(entity="example", where={"tables": {"$contains": "cards"}}).
    The filter is always ANDed with this database, so another database's knowledge is never readable. An unknown entity name, or a filter naming a field the entity does not have, comes back as one `error` record listing the valid names.

    Args:
        db_id: Registered database identifier, injected by the agent runtime.
        entity: Knowledge type to read; one of the six names described above.
        where: Exact filter mapping over that entity's own fields, as described above.
        limit: Maximum records per page (default 50, hard cap 200).
        offset: Non-negative record offset, in stable entity-id order.

    Returns:
        dict: rows, returned, offset, limit, truncated, complete and next_args; invalid
        requests return a single-element error list.
    """
    try:
        normalized_entity, cls = _knowledge_entity(entity)
        if where:
            _normalize_knowledge_where(cls, where)
        int(limit)
        if int(offset) < 0:
            raise ValueError("offset must be non-negative")
    except (TypeError, ValueError) as error:
        return [{"error": f"query_knowledge failed: {_public_input_error(error)}"}]
    if normalized_entity in {"rule", "example"} and not session_id:
        return [
            {
                "error": (
                    "query_knowledge failed: session_id is required for virtual "
                    "rule/example ids"
                )
            }
        ]
    try:
        page = _query_knowledge(
            _ws_for(db_id), db_id, normalized_entity, where=where or None, limit=limit, offset=offset,
        )
        if normalized_entity not in {"rule", "example"}:
            return page
        out = []
        for row in page["rows"]:
            source_id = str(row.get("entity_id") or "")
            virtual_id = knowledge_sessions.retain(
                session_id, normalized_entity, db_id, source_id, row,
            )
            out.append({
                "virtual_id": virtual_id,
                **{key: value for key, value in row.items() if key != "entity_id"},
            })
        if page.get("next_args"):
            page["next_args"]["session_id"] = session_id
        return {**page, "rows": out}
    except Exception as e:
        return [{"error": f"query_knowledge failed: {_public_error(e)}"}]


# That docstring IS the tool description the model reads, and the cap it states is enforced
# elsewhere — so a raised QUERY_LIMIT_MAX would silently leave the model told the old number.
# Both spellings are checked: the summary's (the one the model actually receives) and the Args
# line's (the human-facing one).
for _stated in (f"(up to {_QUERY_LIMIT_MAX})", f"hard cap {_QUERY_LIMIT_MAX}"):
    if _stated not in (query_knowledge.__doc__ or ""):
        raise RuntimeError(f"query_knowledge docstring must state {_stated!r} to match "
                           f"tools.knowledge.QUERY_LIMIT_MAX")


#: Entities whose plain rows carry persistent ids that the session-local virtual-id flow
#: (see query_knowledge above) deliberately keeps out of transcripts. query_spec is an
#: aggregation surface, so it drops their id column instead of joining that bookkeeping.
_SPEC_HIDDEN_IDS = frozenset({"rule", "example"})


def query_spec(db_id: str, entity: str, spec: dict = {}) -> dict:
    """COMPUTE over the KNOWLEDGE BASE with a full query spec — aggregation, projection and ordering, where query_knowledge only filters and lists. Same six entities (rule | example | synonym | column | table | enum_value), same scope: this database's curated knowledge, never the SQL database's data (run_sql is for data).
    `spec` keys: filter (same operators as query_knowledge's where), select (list of fields to return), group_by (list of fields) with aggregate mapping each output name to {op: {"field": <field>}} where op is count | min | max | sum | avg, having, order (field names, "-" prefix for descending), offset, and limit (default 50, hard cap 200). Per-group counts are exact over ALL matching records, but the result lists at most `limit` rows or group rows (up to 200) — when more exist the result carries "truncated": true; raise limit or page with offset.
    Worked examples. How many enum values each column of a table carries: query_spec(entity="enum_value", spec={"filter": {"table_name": {"$eq": "cards"}}, "group_by": ["col_name"], "aggregate": {"n": {"count": {"field": "entity_id"}}}, "order": ["-n"]}). Every table's size at a glance: query_spec(entity="table", spec={"select": ["name", "n_rows"], "order": ["-n_rows"]}). Stored examples per difficulty: query_spec(entity="example", spec={"group_by": ["difficulty"], "aggregate": {"n": {"count": {"field": "entity_id"}}}}).
    Embedding fields are never returned. rule/example rows come back WITHOUT ids (and min/max/sum/avg over their entity_id is refused — count is fine) — aggregate them here, but read them through query_knowledge or get_rules/get_examples when you need ids for update_rule or expand_examples. The filter is always ANDed with this database, so another database's knowledge is never readable.

    Args:
        db_id: Registered database identifier, injected by the agent runtime.
        entity: Knowledge type to read; one of the six names described above.
        spec: Query specification as described above; {} scans with the default limit.

    Returns:
        dict: A {"columns", "rows", "n", "truncated"} result frame, or a mapping with
        an `error` field when the entity name or the spec is invalid.
    """
    try:
        normalized, cls = _knowledge_entity(entity)
        _normalize_knowledge_spec(cls, spec or {})
    except (TypeError, ValueError) as error:
        return {"error": f"query_spec failed: {_public_input_error(error)}"}
    try:
        aggregate = (spec or {}).get("aggregate")
        aggregate = aggregate if isinstance(aggregate, dict) else {}
        if normalized in _SPEC_HIDDEN_IDS:
            # min/max/sum/avg re-expose a persistent id under any output alias; count
            # yields an integer and stays safe.
            for metric in aggregate.values():
                for op, params in (metric.items() if isinstance(metric, dict) else ()):
                    field = params.get("field") if isinstance(params, dict) else None
                    if op != "count" and field in ("entity_id", "object_id"):
                        return {"error": f"query_spec failed: {op} over entity_id is not "
                                         f"available for {normalized} rows — count is; read "
                                         f"ids through query_knowledge"}
        frame = _query_frame(
            _ws_for(db_id), _QUERY_ENTITIES, normalized,
            spec=spec or None, scope=("db_id", db_id),
        )
        # Strip the persistent id column unless "entity_id" is an aggregate output alias
        # here — then the column is a caller-named metric (a count), not a row id.
        if normalized in _SPEC_HIDDEN_IDS and "entity_id" not in aggregate:
            frame["columns"] = [col for col in frame["columns"] if col != "entity_id"]
            for row in frame["rows"]:
                row.pop("entity_id", None)
        return frame
    except Exception as e:
        return {"error": f"query_spec failed: {_public_error(e)}"}


for _stated in (f"(up to {_QUERY_LIMIT_MAX})", f"hard cap {_QUERY_LIMIT_MAX}"):
    if _stated not in (query_spec.__doc__ or ""):
        raise RuntimeError(f"query_spec docstring must state {_stated!r} to match "
                           f"tools.knowledge.QUERY_LIMIT_MAX")


def render_template(template: str, params: dict) -> str:
    """Render a SQL template by substituting {param_name} placeholders."""
    try:
        return render_sql_template(template, params)
    except KeyError as e:
        return f"ERROR: {_public_input_error(e)}"


def get_vocabulary_context(db_id: str, question: str) -> str:
    """Read business vocabulary inside the question's immutable worker.

    Args:
        db_id (str): Registered source identity.
        question (str): Runtime-owned business question.

    Returns:
        str: Grounded vocabulary hints, or an empty string when none match.
    """
    from .nl2sql import _synonym_context

    return _synonym_context(db_id, question)


# Schema descriptions are enriched for every deployment.
get_db_info.__doc__ = (
    "Return the full schema map for a registered business source. Each column carries "
    "its documentation in desc: description, data format and value meanings. "
    "External tables expose a stable table identifier for metadata tools and a fully "
    "quoted sql_relation for executable SQL."
)
get_tab_info.__doc__ = (
    "Return metadata and full column documentation for one table: descriptions, "
    "data formats, value meanings and curated business definitions."
)
get_col_info.__doc__ = (
    "Return profile_desc for columns: attributed schema/business annotations or "
    "measured value profiles. Structural metadata is in get_tab_info. Read the "
    "attribution: generated annotations are not observations of business rows. "
    "Measured profiles may describe value formats, nulls, ranges and sentinels. "
    "Investigate conflicts between observed data and documented business intent. "
    "Omit col_name for all columns of the table."
)
search_columns.__doc__ = (
    "Search column documentation for a business concept. Returns table, column, type, "
    "documentation and profile_desc when available. Compare similarly named columns "
    "across tables before selecting a physical field. top_k defaults to 10."
)


# ── Build toolkit ─────────────────────────────────────────────────────────────

def _build_mcp_toolkit(
    *,
    backends: Mapping[str, object] | None,
):
    """Build and publish the toolkit while :data:`_BOOT_LOCK` is held."""
    global _TOOLKIT
    workspace = (
        _workspace()
        if backends is None
        else _workspace(backends=backends)
    )
    if any(
        _SOURCE_REGISTRY[source_id].is_external
        for source_id in _SOURCE_REGISTRY
    ):
        _assert_external_sources_ready()
        _assert_external_profiles_ready(workspace)
    immutable = os.environ.get("RUBIKSQL_IMMUTABLE_KNOWLEDGE") == "1"
    # Immutable published slots expose read operations only. Curated knowledge
    # changes belong in the next candidate; native writes must not bypass this.
    toolkit = workspace.to_mcp(name="rubiksql-hb", **({"tools": [
        "list_entities", "describe_entity", "get", "get_many", "exists", "exists_many",
        "count", "query", "explain",
    ]} if immutable else {}))
    project_tools = [
        register_database,
        get_db_info, get_tab_info, get_col_info, search_columns, search_values,
        run_sql, run_sql_base, save_sql_as_table, list_temp_tables, submit_final_sql,
        close_session,
        get_examples, save_example, save_synonym, expand_synonyms,
        expand_examples,
        query_knowledge, query_spec,
        save_rule, update_rule, get_rules, match_rule_triggers,
        check_functional_dependency, audit_measure_grain, render_template,
    ]
    if immutable:
        writers = {register_database, save_example, save_synonym, save_rule, update_rule}
        project_tools = [function for function in project_tools if function not in writers]
        project_tools.append(get_vocabulary_context)
    for fn in project_tools:
        if fn in {run_sql, run_sql_base, submit_final_sql}:
            fn = _with_model_sql_capture(fn)
        toolkit.add(fn)
    _TOOLKIT = toolkit
    return toolkit


def _mcp_toolkit(
    *,
    backends: Mapping[str, object] | None = None,
):
    """The served MCP toolkit, built on first use.

    Registration has to be deferred together with the workspace it is built from, which is why
    the tool list lives in here rather than at module level: ``to_mcp()`` needs the workspace,
    and building the workspace is the 16.5 s this defers. The list is otherwise unchanged, and
    the order is part of the served contract (``tests/mcp_contract_baseline.json``).

    Args:
        backends (Mapping[str, object] | None): Optional already-resolved native
            HeavenBase backend mapping for first initialization only.

    Returns:
        The toolkit with every project tool added. Cached — repeated calls return the same one.

    Raises:
        RuntimeError: An override is supplied after workspace or toolkit
            initialization.
    """
    global _TOOLKIT
    if backends is not None:
        with _BOOT_LOCK:
            if _TOOLKIT is not None:
                raise RuntimeError(
                    "RubikSQL server toolkit is already initialized; "
                    "backend override rejected"
                )
            return _build_mcp_toolkit(backends=backends)
    if _TOOLKIT is None:                              # 无锁快路径
        with _BOOT_LOCK:                              # RLock:体内的 _workspace() 会再取一次
            if _TOOLKIT is None:
                _build_mcp_toolkit(backends=None)
    return _TOOLKIT


def __getattr__(name: str):
    """Keep ``server.ws`` / ``server.toolkit`` working now that both are lazy (PEP 562).

    Module ``__getattr__`` fires on attribute access from outside — which is exactly how the
    contract tests reach ``server.toolkit`` — but NOT on a bare global lookup inside this file,
    so code in here must call :func:`_workspace` / :func:`_mcp_toolkit` directly.

    Args:
        name (str): Attribute being looked up.

    Returns:
        The workspace or the toolkit, built on demand.

    Raises:
        AttributeError: For any other name, so typos still fail loudly.
    """
    if name == "ws":
        return _workspace()
    if name == "toolkit":
        return _mcp_toolkit()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main():
    if "RUBIKSQL_PUBLICATION_CONFIG" in os.environ:
        from .knowledge_gateway import main as gateway

        return gateway()
    try:
        sweep_sessions()   # clear any session files left by a hard-killed previous run
    except Exception as exc:   # noqa: BLE001 — hygiene must NEVER kill server startup
        print(
            _public_error(
                exc,
                code="SESSION_SWEEP_SKIPPED",
                stage="MCP_STARTUP",
            ),
            file=sys.stderr,
            flush=True,
        )
    try:
        with isolated_process_output():
            toolkit = _mcp_toolkit()
        toolkit.serve(transport="stdio")
    except Exception as exc:  # noqa: BLE001 — the process boundary must not leak provider text
        print(
            _public_error(
                exc,
                code="SERVER_STARTUP_FAILED",
                stage="MCP_STARTUP",
            ),
            file=sys.stderr,
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
