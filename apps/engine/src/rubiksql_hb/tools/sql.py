"""SQL execution tools.

Three execution paths:
  • exec_session  — run_sql: execute against the base DB plus THIS run's per-session
                    intermediate tables (read path used during exploration).
  • save_temp     — save_sql_as_table: materialise an intermediate into the run's own
                    session file (real table, session-private).
  • submit_sql    — submit_final_sql: execute the final answer against the base DB ONLY
                    (no session file), so the committed SQL must be self-contained over the
                    base tables — a SQL still referencing an intermediate fails here.

Each run gets its own session file (sess_<uuid>.sqlite), so concurrent workers/candidates
sharing the same MCP process never collide, and intermediates never touch the base DB file.
"""
import json
import math
import os
import re
import shutil
import sqlite3
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, datetime, time as datetime_time
from decimal import Decimal
from enum import Enum
from typing import Any, Literal
from urllib.parse import quote
from uuid import UUID
import sqlalchemy as sa
from heavenbase import Database
from heavenbase.database.readonly import is_sql_readonly

from rubiksql_hb.identifiers import RelationIdentifier, normalize_identifier
from rubiksql_hb.redaction import public_error_text


# SQLite exploration budget uses per-thread CPU time; blocking and I/O waits do not
# consume this budget. It is not a wall-clock SLA. Values <= 0 disable the guard.
_SQL_TIMEOUT_SEC = float(os.environ.get("RUBIKSQL_SQL_TIMEOUT_SEC", "1200"))  # 20 min CPU-time

# Base verification and final SQL execution share this CPU-time budget. Set a
# deployment-specific value; this default does not certify a business latency SLA.
_FINAL_SQL_TIMEOUT_SEC = float(os.environ.get("RUBIKSQL_FINAL_SQL_TIMEOUT_SEC", "30"))

# External source result envelopes are bounded. Fetch one extra row to distinguish
# a complete result from a truncated preview without draining a large business table.
_EXTERNAL_QUERY_MAX_ROWS = max(
    1,
    int(os.environ.get("RUBIKSQL_EXTERNAL_QUERY_MAX_ROWS", "1000")),
)
_EXTERNAL_QUERY_MAX_COLUMNS = max(
    1,
    int(os.environ.get("RUBIKSQL_EXTERNAL_QUERY_MAX_COLUMNS", "256")),
)
_EXTERNAL_CELL_MAX_CHARS = max(
    64,
    int(os.environ.get("RUBIKSQL_EXTERNAL_CELL_MAX_CHARS", "4096")),
)
_EXTERNAL_RESULT_MAX_BYTES = max(
    1024,
    int(os.environ.get("RUBIKSQL_EXTERNAL_RESULT_MAX_BYTES", str(256 * 1024))),
)

SQLTarget = str | Database

# The product supplies its existing saved-result pager as a request-local sink.
# Core/MCP callers without it retain their bounded preview execution path.
_RESULT_CAPTURE = ContextVar("sql_result_capture", default=None)


@contextmanager
def capture_sql_result(consume, *, cancelled=None):
    """Save an original cursor through the host's single result paging mechanism."""
    token = _RESULT_CAPTURE.set((consume, cancelled))
    try:
        yield
    finally:
        _RESULT_CAPTURE.reset(token)

_EXTERNAL_UNQUOTED_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$#]*$")


def _external_identifier_key(
    provider: str,
    value: str | None,
) -> str | None:
    """Return one external provider's component-level identifier key."""
    if value is None:
        return None
    return value.casefold() if provider in {"trino", "hive"} else value


def _external_relation_key(
    provider: str,
    relation: RelationIdentifier,
) -> tuple[str | None, str | None, str]:
    """Return one structured relation identity under provider semantics."""
    relation_key = _external_identifier_key(provider, relation.relation)
    if relation_key is None:  # RelationIdentifier guarantees this is populated.
        raise RuntimeError("external relation lost its relation component")
    return (
        _external_identifier_key(provider, relation.catalog),
        _external_identifier_key(provider, relation.schema),
        relation_key,
    )


@dataclass(frozen=True, slots=True)
class ExternalRelationScope:
    """Declare the direct physical relations one external query may read.

    The source database role remains the hard security boundary. This narrower
    application policy prevents a model query from reading another relation that
    happens to be visible through the same Oracle or Trino account.

    Args:
        provider: External SQL provider: ``oracle``, ``trino``, or ``hive``.
        relations: Non-empty structured or canonical relation allowlist from
            ``SourceSpec``. Legacy strings remain accepted at this boundary.
        catalog: Required Trino catalog; forbidden for Oracle and Hive.

    Raises:
        TypeError: If a field has the wrong runtime type.
        ValueError: If the scope is empty or contains unsupported identifiers.
    """

    provider: Literal["oracle", "trino", "hive"]
    relations: tuple[
        RelationIdentifier | str | Mapping[str, object],
        ...,
    ]
    catalog: str | None = None
    #: SQL identifier semantics are independent of the structural provider.
    identifier_case: Literal["insensitive", "exact", "lower", "upper"] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.provider, str):
            raise TypeError("external relation scope provider must be a string")
        provider = self.provider.strip().lower()
        if provider not in {"oracle", "trino", "hive"}:
            raise ValueError("external relation scope provider must be oracle, trino, or hive")
        if not isinstance(self.relations, tuple):
            raise TypeError("external relation scope relations must be a tuple")
        if self.catalog is not None and not isinstance(self.catalog, str):
            raise TypeError("external relation scope catalog must be a string or None")
        catalog = (
            normalize_identifier(self.catalog, field="catalog")
            if self.catalog is not None
            else None
        )
        if provider == "trino":
            if catalog is None:
                raise ValueError(
                    "Trino external relation scope requires one catalog identifier"
                )
        elif catalog is not None:
            raise ValueError(f"{provider.title()} external relation scope cannot declare a catalog")

        relations: list[RelationIdentifier] = []
        for value in self.relations:
            if isinstance(value, RelationIdentifier):
                relation = value
            elif isinstance(value, Mapping):
                relation = RelationIdentifier.from_dict(value)
            else:
                relation = RelationIdentifier.from_stable_id(
                    value,
                    catalog=catalog if provider == "trino" else None,
                )
            if relation.schema is None:
                raise ValueError(
                    "external relation scope requires schema-qualified relations"
                )
            if provider in {"oracle", "hive"}:
                if relation.catalog is not None:
                    raise ValueError(
                        f"{provider.title()} external relation scope cannot declare a catalog"
                    )
            elif relation.catalog is None:
                relation = RelationIdentifier(
                    relation=relation.relation,
                    schema=relation.schema,
                    catalog=catalog,
                )
            elif _external_identifier_key(
                provider,
                relation.catalog,
            ) != _external_identifier_key(provider, catalog):
                raise ValueError(
                    "Trino relation catalog must match the configured source catalog"
                )
            relations.append(relation)
        if not relations:
            raise ValueError(
                "external relation scope requires a non-empty relation allowlist"
            )
        mode = self.identifier_case or ("insensitive" if provider in {"trino", "hive"} else "upper")
        if mode not in {"insensitive", "exact", "lower", "upper"}:
            raise ValueError("unsupported external identifier case semantics")
        semantic_keys = tuple(tuple(part.casefold() if mode == "insensitive" and part is not None else part
                                   for part in (relation.catalog, relation.schema, relation.relation)) for relation in relations)
        if len(semantic_keys) != len(set(semantic_keys)):
            raise ValueError(
                "external relation scope cannot contain duplicate relations"
            )
        object.__setattr__(self, "provider", provider)
        object.__setattr__(self, "relations", tuple(relations))
        object.__setattr__(self, "catalog", catalog)

_EXTERNAL_MUTATING_TOKENS = frozenset({
    "alter",
    "analyze",
    "begin",
    "call",
    "commit",
    "copy",
    "create",
    "delete",
    "drop",
    "exec",
    "execute",
    "grant",
    "insert",
    "load",
    "lock",
    "merge",
    "nextval",
    "procedure",
    "refresh",
    "replace",
    "revoke",
    "rollback",
    "set",
    "truncate",
    "unload",
    "update",
    "use",
    "vacuum",
})


def _bounded_external_value(value: object) -> tuple[object, bool]:
    """Return one JSON-safe cell without exposing an unbounded LOB payload."""
    if type(value) is int and abs(value) > 2**53 - 1:
        return str(value), False
    if value is None or type(value) in {bool, int}:
        return value, False
    if type(value) is float:
        if math.isfinite(value):
            return value, False
        return (
            "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity",
            False,
        )
    if isinstance(value, (bytes, bytearray, memoryview)):
        binary = bytes(value)
        return f"<binary length={len(binary)}>", True
    if isinstance(value, Decimal):
        rendered = str(value)
    elif isinstance(value, (datetime, date, datetime_time)):
        rendered = value.isoformat()
    elif isinstance(value, UUID):
        rendered = str(value)
    elif isinstance(value, Enum):
        return _bounded_external_value(value.value)
    if isinstance(value, str):
        rendered = value
    elif not isinstance(value, (Decimal, datetime, date, datetime_time, UUID)):
        try:
            rendered = json.dumps(
                value,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
                allow_nan=False,
                default=lambda item: (
                    item.isoformat()
                    if isinstance(item, (datetime, date, datetime_time))
                    else str(item.value)
                    if isinstance(item, Enum)
                    else str(item)
                ),
            )
        except (TypeError, ValueError):
            try:
                rendered = str(value)
            except Exception:
                rendered = f"<{type(value).__name__}>"
    if len(rendered) <= _EXTERNAL_CELL_MAX_CHARS:
        return rendered, False
    omitted = len(rendered) - _EXTERNAL_CELL_MAX_CHARS
    return (
        rendered[:_EXTERNAL_CELL_MAX_CHARS]
        + f"<truncated {omitted} chars>",
        True,
    )


def _json_bytes(value: object) -> int:
    """Return deterministic UTF-8 JSON size for a sanitized result fragment."""
    return len(
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    )


def _unquoted_sql(text: str) -> str | None:
    """Mask quoted values and comments while preserving executable SQL tokens."""
    out: list[str] = []
    index = 0
    quote = ""
    closing = ""
    while index < len(text):
        char = text[index]
        next_char = text[index + 1] if index + 1 < len(text) else ""
        if quote:
            out.append("\n" if char == "\n" else " ")
            if char == closing:
                if next_char == closing and closing != "]":
                    out.append(" ")
                    index += 2
                    continue
                quote = ""
                closing = ""
            elif char == "\\" and next_char:
                out.append("\n" if next_char == "\n" else " ")
                index += 2
                continue
            index += 1
            continue
        if char == "-" and next_char == "-":
            end = text.find("\n", index + 2)
            if end < 0:
                out.extend(" " for _ in text[index:])
                break
            out.extend(" " for _ in text[index:end])
            index = end
            continue
        if char == "/" and next_char == "*":
            end = text.find("*/", index + 2)
            if end < 0:
                return None
            fragment = text[index:end + 2]
            out.extend("\n" if item == "\n" else " " for item in fragment)
            index = end + 2
            continue
        if char in {"'", '"', "`", "["}:
            quote = char
            closing = "]" if char == "[" else char
            out.append(" ")
            index += 1
            continue
        out.append(char)
        index += 1
    return None if quote else "".join(out)


def _parse_single_external_select(
    statement: str,
    *,
    dialect: str | None,
    dialect_spec: object | None,
) -> Any | None:
    """Parse one conservative `SELECT`/`WITH`, or return ``None``.

    The source's read-only database role remains the security boundary. This check
    prevents trivial multi-statement and administrative-query bypasses even when
    HeavenBase's optional SQLGlot dependency is not installed.
    """
    code = _unquoted_sql(statement)
    if code is None:
        return None
    executable_end = len(code.rstrip())
    code = code[:executable_end].lstrip()
    parse_statement = statement
    if code.endswith(";"):
        # Parse only through the executable terminator. Newer SQLGlot releases expose
        # ``; -- trailing comment`` as a second Semicolon expression even though the
        # masked statement above has already proved there is only one SQL statement.
        terminator = executable_end - 1
        parse_statement = statement[:terminator]
        code = code[:-1].rstrip()
    if not code or ";" in code:
        return None
    first = re.match(r"[A-Za-z_]+", code)
    if first is None or first.group(0).lower() not in {"select", "with"}:
        return None
    tokens = {token.lower() for token in re.findall(r"\b[A-Za-z_][A-Za-z0-9_$]*\b", code)}
    if tokens & _EXTERNAL_MUTATING_TOKENS:
        return None

    try:
        import sqlglot
    except ImportError:
        # External SQL is untrusted and provider-specific. The lightweight lexer
        # above is useful defence in depth, but it is not a complete parser.
        return None
    read = dialect
    if dialect_spec is not None:
        read = dialect_spec.sqlglot_name()
    try:
        parsed = sqlglot.parse(parse_statement, read=read)
    except Exception:
        return None
    if len(parsed) != 1 or type(parsed[0]).__name__ not in {
        "Except",
        "Intersect",
        "Select",
        "Union",
    }:
        return None
    forbidden_nodes = {
        "Alter",
        "Command",
        "Commit",
        "Copy",
        "Create",
        "Delete",
        "Drop",
        "Grant",
        "Insert",
        "Into",
        "Lock",
        "Merge",
        "QueryTransform",
        "Rollback",
        "Set",
        "Transaction",
        "TruncateTable",
        "Update",
        "Use",
    }
    if any(type(node).__name__ in forbidden_nodes for node in parsed[0].walk()):
        return None
    if read == "hive":
        # Hive exposes Java reflection and local-file access as SELECT functions.
        # They are not read-only business SQL even though their AST root is SELECT.
        # Server grants must additionally restrict custom/unsafe UDFs.
        unsafe_functions = {"reflect", "reflect2", "java_method", "in_file"}
        if any(
            isinstance(node, sqlglot.exp.Func)
            and (node.name or node.sql_name()).casefold() in unsafe_functions
            for node in parsed[0].walk()
        ):
            return None
    return parsed[0]


def _external_table_scope_error(
    table: Any,
    relation_scope: ExternalRelationScope,
    *,
    identifier_type: type,
) -> str | None:
    """Return why one SQLGlot physical table is outside ``relation_scope``."""
    nodes = {
        "catalog": table.args.get("catalog"),
        "schema": table.args.get("db"),
        "table": table.this,
    }
    if any(
        node is not None and not isinstance(node, identifier_type)
        for node in nodes.values()
    ):
        return "external query table functions and dynamic relations are not allowed"
    if any(
        node is not None
        and not bool(node.args.get("quoted"))
        and not _EXTERNAL_UNQUOTED_IDENTIFIER_RE.fullmatch(node.name)
        for node in nodes.values()
    ):
        return "external query relation scope could not be verified"
    def semantic_name(node: Any) -> str:
        """Return the provider identity denoted by one SQLGlot identifier."""
        name = node.name
        if relation_scope.identifier_case == "insensitive" or relation_scope.identifier_case is None and relation_scope.provider in {"trino", "hive"}:
            # Trino and Hive identifiers remain case-insensitive when delimited.
            return name.casefold()
        if bool(node.args.get("quoted")):
            return name
        if relation_scope.identifier_case in {"upper", None}:
            return name.upper()
        return name.lower() if relation_scope.identifier_case == "lower" else name

    catalog = (
        semantic_name(nodes["catalog"])
        if nodes["catalog"] is not None
        else ""
    )
    schema = (
        semantic_name(nodes["schema"])
        if nodes["schema"] is not None
        else ""
    )
    table_name = semantic_name(nodes["table"])
    if not schema:
        return "external query physical relations must use schema.table qualification"

    if relation_scope.provider in {"oracle", "hive"}:
        if catalog:
            return f"{relation_scope.provider.title()} external queries cannot use catalog-qualified relations"
        effective_catalog = None
    else:
        expected_catalog = _external_identifier_key(
            relation_scope.provider,
            relation_scope.catalog,
        ) or ""
        if catalog and catalog != expected_catalog:
            return "external query catalog is outside configured catalog"
        effective_catalog = expected_catalog

    try:
        relation = RelationIdentifier(
            relation=table_name,
            schema=schema,
            catalog=effective_catalog,
        )
    except (TypeError, ValueError):
        return "external query relation scope could not be verified"
    def identity(value):
        if relation_scope.identifier_case is None:
            return _external_relation_key(relation_scope.provider, value)
        return tuple(part.casefold() if part is not None and relation_scope.identifier_case == "insensitive" else part
                     for part in (value.catalog, value.schema, value.relation))
    allowed_relation_keys = {identity(allowed) for allowed in relation_scope.relations}
    if identity(relation) not in allowed_relation_keys:
        return "external query relation is outside configured relation allowlist"
    return None


def _external_relation_scope_error(
    parsed: Any,
    relation_scope: ExternalRelationScope,
) -> str | None:
    """Return why a parsed query cannot be proven to stay in its allowlist.

    SQLGlot's scope graph distinguishes physical tables from CTE and subquery
    references. Every nested scope is visited, so a permitted outer CTE cannot
    hide an out-of-scope table in its body.
    """
    try:
        from sqlglot import exp
        from sqlglot.optimizer.scope import Scope, traverse_scope
    except ImportError:
        return "external query relation scope could not be verified"

    # SQLGlot represents direct TABLE(...), XMLTABLE, and JSON_TABLE sources as
    # Table nodes whose target is a function rather than an Identifier.
    for table in parsed.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            return "external query table functions and dynamic relations are not allowed"

    # A lateral table function is not necessarily wrapped in an exp.Table. Keep
    # derived SELECTs, UNNEST, and literal VALUES useful, but reject every other
    # table-producing function because it can conceal provider-side SQL.
    for source in parsed.find_all(exp.UDTF):
        if isinstance(source, (exp.Unnest, exp.Values)):
            continue
        if isinstance(source, exp.Lateral) and isinstance(source.this, exp.Subquery):
            continue
        return "external query table functions and dynamic relations are not allowed"

    try:
        if relation_scope.identifier_case in {"lower", "upper", "insensitive"}:
            from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
            dialect = {"lower": "postgres", "upper": "oracle", "insensitive": relation_scope.provider}[relation_scope.identifier_case]
            parsed = normalize_identifiers(parsed.copy(), dialect=dialect)
        scopes = traverse_scope(parsed)
        if not scopes:
            return "external query relation scope could not be verified"
        for query_scope in scopes:
            for _node, source in query_scope.selected_sources.values():
                if isinstance(source, Scope):
                    # CTEs, nested queries, UNNEST, and VALUES are represented by
                    # their own scopes; their physical descendants are checked in
                    # separate iterations.
                    continue
                if not isinstance(source, exp.Table):
                    return "external query relation scope could not be verified"
                error = _external_table_scope_error(
                    source,
                    relation_scope,
                    identifier_type=exp.Identifier,
                )
                if error is not None:
                    return error
    except Exception:
        # Duplicate aliases and unsupported scope shapes must never degrade to an
        # unscoped execution attempt.
        return "external query relation scope could not be verified"
    return None


def _external_statement_for_execution(statement: str) -> str:
    """Remove one proven trailing terminator and its trailing comment.

    The lexical guard remains authoritative for deciding whether a semicolon is quoted.
    Normalizing before both HeavenBase's read-only parser and SQLAlchemy avoids SQLGlot
    representing ``; -- comment`` as a second statement on newer releases.
    """
    masked = _unquoted_sql(statement)
    if masked is None:
        return statement
    executable_end = len(masked.rstrip())
    executable = masked[:executable_end]
    if executable.endswith(";"):
        return statement[: executable_end - 1].rstrip()
    return statement

# Stable substring of _TIMEOUT_MSG, so callers can recognise OUR cancellation without
# re-matching the prose (which is model-visible and edited more often than this contract).
# is_timeout_error() is the only supported test; nothing should grep the message itself.
_TIMEOUT_MARK = "execution limit and was cancelled"

# Returned (as a normal {"error": ...}) when a query is cancelled by the timeout. The text is
# the ONLY guidance the agent gets about slow SQL — it only appears for candidates that
# actually hit the limit, so we keep the always-on system prompt lean.
_TIMEOUT_MSG = (
    "query exceeded the {t}s execution limit and was cancelled. This is almost always a "
    "correlated subquery that re-computes an aggregate for every outer row. Rewrite it as a "
    "single-pass aggregate: compute the aggregate ONCE in a CTE and join to it (a CTE stays "
    "fast after it is inlined into the final SQL). For exploration you can also materialise "
    "the reusable part with save_sql_as_table — but note a correlated subquery does NOT get "
    "faster on submit, so prefer the single-pass rewrite."
)

# Appended only on the final-answer path (exec_sql), whose budget may differ
# from exploration. A deterministic budget rejection requires a query rewrite.
_FINAL_TIMEOUT_NOTE = (
    " Final SQL must complete within the configured execution limit, so this SQL cannot be "
    "submitted as it stands — it needs a rewrite, not a retry."
)


def is_timeout_error(result: object) -> bool:
    """True when ``result`` is the error dict OUR execution guard produced.

    Distinguishes a query WE cancelled for exceeding its budget from every other
    ``{"error": ...}`` — a syntax error, a missing table, a dead session. Callers that
    react to slowness specifically (the agent loop's rewrite counter) need that split, and
    matching on the rendered prose would break the first time the wording is tuned.

    Args:
        result (object): Any tool result; non-dicts and non-errors are simply False.

    Returns:
        bool: Whether the guard cancelled this statement.
    """
    return (
        isinstance(result, dict)
        and _TIMEOUT_MARK in str(result.get("error") or "")
    )


# VM opcodes between progress-handler callbacks. Large enough that the per-callback overhead
# is negligible even on a heavy legitimate scan, small enough that a query crossing the CPU
# budget is aborted within milliseconds of doing so.
_PROGRESS_OPS = 1_000_000


_READONLY_ACTIONS = frozenset({
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
})


def _readonly_uri(url: str) -> str:
    """Build a SQLite URI that the driver opens in read-only mode."""
    if not url.lower().startswith("sqlite:///"):
        raise ValueError("read-only audit tools currently support SQLite URLs only")
    path = os.path.abspath(_sqlite_path(url))
    # Read-only business queries must still observe committed changes in a live WAL.
    return f"file:{quote(path, safe='/:')}?mode=ro"


def _readonly_authorizer(action: int, arg1: str | None, arg2: str | None,
                         _db: str | None, _source: str | None) -> int:
    """Allow only query actions and reject extension loading."""
    if action not in _READONLY_ACTIONS:
        return sqlite3.SQLITE_DENY
    unsafe_functions = {"load_extension", "readfile", "writefile"}
    if action == sqlite3.SQLITE_FUNCTION and (arg1 or arg2 or "").lower() in unsafe_functions:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _install_progress_guard(conn: sqlite3.Connection, timeout_sec: float | None = None):
    """Abort a query after _SQL_TIMEOUT_SEC of actual CPU time — NOT wall-clock — so a query
    that is merely blocked on a lock, starved of the GIL, or swapped out is never falsely
    cancelled; only a genuinely CPU-bound runaway (e.g. a correlated subquery re-aggregating
    for every outer row) is killed.

    SQLite calls the progress handler every _PROGRESS_OPS VM opcodes — i.e. ONLY while the
    statement is actively executing — and aborts it (raising sqlite3.OperationalError) when the
    handler returns non-zero. We compare per-thread CPU time (time.thread_time, which excludes
    sleep / lock-wait / descheduled / swapped-out time) against the budget, so non-running time
    never counts toward the limit. This fixes the old wall-clock threading.Timer guard, which
    measured elapsed real time and so killed fast queries that were merely stalled under load.

    Returns `fired` (fired['v'] True iff WE aborted) so the caller can tell our abort from an
    unrelated OperationalError. No-op when the guard is disabled (<=0)."""
    fired = {"v": False}
    budget = _SQL_TIMEOUT_SEC if timeout_sec is None else float(timeout_sec)
    if budget <= 0:
        return fired
    start = time.thread_time()

    def _cb() -> int:
        if time.thread_time() - start > budget:
            fired["v"] = True
            return 1   # non-zero → SQLite aborts the running statement
        return 0

    conn.set_progress_handler(_cb, _PROGRESS_OPS)
    return fired


# Session files live under a PER-PROCESS subdir {_SESSION_DIR}/{pid}/ so that a sibling MCP
# subprocess (another db, or another parallel-eval process — all share /tmp) never deletes
# our live intermediate-table files. sweep_sessions() only clears our own pid's subdir and
# the subdirs of already-DEAD processes.
_SESSION_DIR = os.path.join(tempfile.gettempdir(), "rubiksql_sessions")

# A session file older than this is certainly a stale leftover — no single agent run lasts
# hours. Used only as a backstop to reclaim a dir whose pid got recycled by an unrelated
# live process (so the liveness check keeps the dir, but its files are ancient).
_SESSION_TTL_SEC = 12 * 3600


def _proc_session_dir() -> str:
    """Path of THIS process's session subdir. Pure — does not create it (only the write
    path, _connect, materialises the dir, so read/cleanup helpers never leave empty dirs)."""
    return os.path.join(_SESSION_DIR, str(os.getpid()))


def _readonly_file_path(url: str) -> str | None:
    """Absolute path of the on-disk SQLite file behind ``url``, or None if it has none.

    Returns None for in-memory databases (``:memory:``, the empty ``sqlite://``), for URLs the
    caller already expressed as a URI, and for non-SQLite URLs — none of those can be reopened
    read-only by rewriting a path, and an in-memory database is private to its connection, so
    there is nothing to protect.
    """
    if not url.lower().startswith("sqlite:///"):
        return None
    path = _sqlite_path(url)
    if not path or path == ":memory:" or path.startswith("file:"):
        return None
    return os.path.abspath(path)


def _engine(url: str) -> sa.Engine:
    """Read-only SQLAlchemy engine on a local business database.

    Every caller runs model-authored or model-parameterised SQL, so no engine
    opened against a business source file may be able to write to it.
    In-memory and non-SQLite URLs are passed through unchanged (see ``_readonly_file_path``).
    """
    path = _readonly_file_path(url)
    if path is None:
        return sa.create_engine(url)
    # `uri=true` must ride in the query string: passing connect_args={"uri": True} instead
    # makes the pysqlite dialect hand the driver a path it reads literally, which fails to open.
    return sa.create_engine(f"sqlite:///file:{quote(path, safe='/:')}?mode=ro&uri=true")


def _sqlite_path(url: str) -> str:
    """Filesystem path from a sqlite:/// URL."""
    return url[len("sqlite:///"):] if url.lower().startswith("sqlite:///") else url


def _session_path(session_id: str) -> str:
    return os.path.join(_proc_session_dir(), f"sess_{session_id}.sqlite")


def _quote_ident(name: str) -> str:
    """Quote a SQL identifier, doubling any embedded double-quotes so an arbitrary
    (model-chosen) table_name can't break out of the quoting."""
    return '"' + str(name).replace('"', '""') + '"'


def _connect(url: str, session_id: str = "") -> sqlite3.Connection:
    """Open the base DB READ-ONLY; ATTACH the per-session file as `sess` when session_id is given.

    Unqualified table names then resolve base tables from main and this run's intermediates
    from sess; other sessions' intermediates (separate file) are invisible.

    The base database is owned by the source operator, so it is opened
    `mode=ro`: model-authored DDL used to run in SQLite's autocommit
    mode and commit immediately, returning a success-shaped empty result while the table was
    already gone. Only `sess` stays writable, which is all save_temp needs (it qualifies every
    statement with `sess.`). `immutable=1` is deliberately NOT used here — unlike the audit
    path it would make SQLite ignore a shipped -wal and answer from a stale snapshot; it is
    only reached as a fallback when the plain read-only open fails, which happens for a
    WAL-header database whose directory is not writable (no -shm sidecar can be created).

    NB: ATTACH to a not-yet-existing path CREATES it, so the first run_sql of a run
    materialises an (empty) session file even if it never saves an intermediate. That's
    harmless — close_session() drops it at end-of-run, and sweep_sessions() reclaims any
    leftover at startup."""
    path = _readonly_file_path(url)
    if path is None:                                  # in-memory / URI / non-SQLite: nothing to protect
        conn = sqlite3.connect(_sqlite_path(url))
    else:
        conn = sqlite3.connect(_readonly_uri(url), uri=True)
    if session_id:
        os.makedirs(_proc_session_dir(), exist_ok=True)  # ATTACH creates the file; its dir must exist
        conn.execute("ATTACH DATABASE ? AS sess", (_session_path(session_id),))
    return conn


def _dedupe_cols(cols: list) -> list:
    """Uniquify duplicate result-column names positionally (name, name_2, ...).

    ``dict(zip(cols, row))`` silently DROPS columns when a SELECT outputs the same
    name twice (e.g. ``T2.name, T1.name`` — valid in ordinary SQL): the later key
    overwrites the earlier one, losing a column from the returned result and
    model preview. Positional suffixing preserves every column in SELECT order.
    """
    used: set = set()
    reserved = set(cols)
    out = []
    for c in cols:
        name = c
        n = 2
        while name in used or (name != c and name in reserved):
            name = f"{c}_{n}"
            n += 1
        used.add(name)
        out.append(name)
    return out


def exec_sql(
    url: SQLTarget,
    sql: str,
    *,
    external_scope: ExternalRelationScope | None = None,
    external_timeout_sec: float | None = None,
    timeout_sec: float | None = None,
    count_timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Execute a SQL query against the base DB only and return rows as list of dicts.

    The single executor behind BOTH ``run_sql_base`` and ``submit_final_sql``, which is why
    the final-answer budget lives here: the model's own verification and the harness's verdict
    on submission run the same statement through the same code with the same threshold, so
    they agree BY CONSTRUCTION rather than by two constants being kept in sync. A model that
    watches its SQL pass run_sql_base has therefore seen exactly what submission will do —
    which is what that tool already promises ("the SAME conditions as submit_final_sql").
    """
    result = exec_session(
        url,
        sql,
        "",
        timeout_sec=(None if isinstance(url, Database) else _FINAL_SQL_TIMEOUT_SEC)
        if timeout_sec is None else timeout_sec,
        external_scope=external_scope,
        external_timeout_sec=external_timeout_sec,
        count_timeout_sec=count_timeout_sec,
    )
    if is_timeout_error(result):
        failure = {"error": str(result["error"]) + _FINAL_TIMEOUT_NOTE}
        if summary := result.get("_public_source_failure"):
            failure["_public_source_failure"] = summary
        return failure
    return result


def query_readonly(
    url: str,
    sql: str,
    params: tuple[object, ...] | dict[str, object] = (),
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Execute one guarded read query against a SQLite database.

    This path is intended for higher-level diagnostic tools that wrap model-provided
    source SQL. It accepts one `SELECT`/`WITH` statement, opens the database with
    `mode=ro`, enables SQLite's query-only mode, and installs an authorizer that
    rejects writes, pragmas, attachment, transactions, and extension loading.

    Args:
        url (str): SQLite database URL.
        sql (str): Single read-only `SELECT`/`WITH` statement.
        params (tuple[object, ...] | dict[str, object]): Bound SQL parameters.

    Returns:
        dict[str, Any]: `columns`, `rows`, and `row_count` on success, or an
        `error` field when validation or execution fails.
    """
    try:
        if not isinstance(sql, str) or not sql.strip():
            raise ValueError("sql must be a non-empty SELECT/WITH statement")
        statement = sql.strip()
        if not is_sql_readonly(statement, dialect="sqlite"):
            raise ValueError("only one read-only SELECT/WITH statement is allowed")
        conn = sqlite3.connect(_readonly_uri(url), uri=True)
    except (OSError, sqlite3.Error, ValueError) as exc:
        return {"error": str(exc)}
    budget = _SQL_TIMEOUT_SEC if timeout_sec is None else float(timeout_sec)
    fired = _install_progress_guard(conn, budget)
    try:
        conn.execute("PRAGMA query_only = ON")
        conn.set_authorizer(_readonly_authorizer)
        cur = conn.execute(statement, params)
        cols = [desc[0] for desc in cur.description] if cur.description else []
        cols = _dedupe_cols(cols)
        rows = [dict(zip(cols, row)) for row in cur.fetchall()]
        return {"columns": cols, "rows": rows, "row_count": len(rows)}
    except sqlite3.OperationalError as exc:
        if fired["v"]:
            return {"error": _TIMEOUT_MSG.format(t=int(budget))}
        return {"error": str(exc)}
    except sqlite3.Error as exc:
        return {"error": str(exc)}
    finally:
        conn.close()


def _count_statement(sql: str) -> str:
    """Count the original result, retaining its DISTINCT, CTE, LIMIT and ordering."""
    statement = _external_statement_for_execution(sql.strip())
    return f"SELECT COUNT(*) AS result_count FROM (\n{statement}\n) rubik_result_count"


def _count_failure(result: dict[str, Any], error: object, seconds: float,
                   *, timed_out: bool = False) -> None:
    message = str(error)
    is_timeout = timed_out or bool(re.search(
        r"timeout|timed out|time limit|interrupted|ORA-01013|3024|超时", message, re.I))
    result.update(
        row_count=result["row_count_lower_bound"], row_count_exact=False,
        count_status="timeout" if is_timeout else "error",
        count_timeout_seconds=seconds, count_error=message,
    )


def _consume_sqlite_preview(cur: sqlite3.Cursor, columns: list[str]) -> dict[str, Any]:
    """Keep at most N rows and one lookahead; never materialise the full result."""
    rows: list[dict[str, Any]] = []
    payload_bytes = _json_bytes(columns) + 2
    observed = 0
    row_limit = payload_limit = False
    truncated_cells = 0
    for raw in cur:
        observed += 1
        if len(rows) >= _EXTERNAL_QUERY_MAX_ROWS:
            row_limit = True
            break
        row = {}
        cell_count = 0
        for column, value in zip(columns, raw):
            row[column], clipped = _bounded_external_value(value)
            cell_count += int(clipped)
        size = _json_bytes(row) + int(bool(rows))
        if payload_bytes + size > _EXTERNAL_RESULT_MAX_BYTES:
            payload_limit = True
            break
        rows.append(row)
        truncated_cells += cell_count
        payload_bytes += size
    lost = row_limit or payload_limit
    return {
        "columns": columns, "rows": rows, "row_count": observed if lost else len(rows),
        "row_count_exact": not lost, "row_count_lower_bound": observed,
        "observed_row_count": observed, "preview_row_count": len(rows), "rows_truncated": lost,
        "truncated": lost or bool(truncated_cells), "truncated_cells": truncated_cells,
        "row_limit_reached": row_limit, "payload_limit_reached": payload_limit,
        "max_rows": _EXTERNAL_QUERY_MAX_ROWS, "max_cell_chars": _EXTERNAL_CELL_MAX_CHARS,
        "max_result_bytes": _EXTERNAL_RESULT_MAX_BYTES, "payload_bytes": payload_bytes,
    }


def _count_sqlite_result(conn: sqlite3.Connection, sql: str, result: dict[str, Any],
                         budget: float) -> None:
    fired = _install_progress_guard(conn, budget)
    try:
        total = int(conn.execute(_count_statement(sql)).fetchone()[0])
        result.update(row_count=total, row_count_exact=True, count_status="complete")
    except Exception as exc:
        _count_failure(result, exc, budget, timed_out=fired["v"])


def _external_timeout_seconds(database: Database, supplied: float | None) -> float:
    if supplied is not None:
        return float(supplied)
    owner = getattr(database, "_owner", None)
    source = getattr(owner, "source", None)
    if source is not None:
        return float(source.spec.connection.get("query_timeout_s") or source.sql_timeout_s)
    return float(os.environ.get("RUBIKSQL_EXTERNAL_QUERY_TIMEOUT_SEC", "120"))


def _count_external_result(database: Database, statement: str, result: dict[str, Any],
                           *, timeout_sec: float | None, secrets: tuple[str, ...]) -> None:
    from rubiksql_hb.observation import execute_observed
    seconds = _external_timeout_seconds(database, timeout_sec)
    response = None
    try:
        # The same facade enforces the source's normal statement timeout; do not
        # shorten COUNT or change its SQL to a table/catalog estimate.
        response = execute_observed(database, sa.text(_count_statement(statement)),
                                    readonly=True, safe=True)
        if not response.ok:
            raise RuntimeError(response.error_message or response.error_type or "count failed")
        total = int(next(iter(next(iter(response)).values())))
        result.update(row_count=total, row_count_exact=True, count_status="complete")
    except Exception as exc:
        _count_failure(result, public_error_text(exc, secrets=secrets), seconds)
    finally:
        if response is not None:
            response.close()


def _abort_mysql_stream(response: Any) -> bool:
    """Discard an unfinished PyMySQL socket before SSCursor.close can drain it.

    HB 0.1.2.3 retains the SQLAlchemy MappingResult in _row_iter. These are the
    pinned adapter internals needed to reach the physical unbuffered cursor.
    Other drivers retain their normal cursor-close/cancel behaviour.
    """
    iterator = getattr(response, "_row_iter", None)
    result = getattr(iterator, "_real_result", None)
    cursor = getattr(result, "cursor", None)
    connection = getattr(cursor, "connection", None)
    if connection is None or not type(cursor).__module__.startswith("pymysql."):
        return False
    driver_result = getattr(cursor, "_result", None)
    if not getattr(driver_result, "unbuffered_active", False):
        return False
    connection._force_close()
    driver_result.unbuffered_active = False
    driver_result.has_next = False
    cursor.connection = None
    root = getattr(getattr(result, "context", None), "root_connection", None)
    if root is not None:
        root.invalidate()
    return True


def _source_result_metadata(response: Any) -> dict[str, Any]:
    """Read source bounds and value semantics without changing row-count meaning."""
    metadata = dict(getattr(response, "_rubiksql_source_result_meta", None) or {})
    cursor = metadata.pop("_es_cursor", None)
    if cursor is None:
        mapping_result = getattr(response, "_row_iter", None)
        result = getattr(mapping_result, "_real_result", None)
        cursor = getattr(result, "cursor", None)
    if getattr(cursor, "possibly_truncated", False):
        metadata.update(possibly_truncated=True, truncation_kind=cursor.truncation_kind,
                        truncation_limit=cursor.truncation_limit)
    if getattr(cursor, "value_accuracy", None):
        metadata["value_accuracy"] = dict(cursor.value_accuracy)
    if getattr(cursor, "source_result_notice", None):
        metadata["source_result_notice"] = cursor.source_result_notice
    public = {key: value for key, value in metadata.items() if not key.startswith("_")}
    notices = [public["source_result_notice"]] if public.get("source_result_notice") else []
    if public.get("possibly_truncated") and not notices:
        kind, limit = public.get("truncation_kind"), public.get("truncation_limit")
        bound = f"at most {limit:,} {kind}" if isinstance(limit, int) else "a partial result"
        notices.append(f"The result may be incomplete: Elasticsearch returned {bound}; the returned row count is not a true total.")
    for name, accuracy in (public.get("value_accuracy") or {}).items():
        if accuracy == "approximate":
            notices.append(f"Column {name}: COUNT(DISTINCT) is approximate, not an exact distinct count.")
        elif accuracy == "first_value_only":
            notices.append(f"Column {name}: the source field is multi-valued; SQL returned only its first value.")
        elif accuracy == "lower_bound":
            notices.append(f"Column {name}: Elasticsearch hits.total is a lower bound; report this count as at least the returned value.")
    if notices:
        public["source_result_notice"] = " ".join(notices)
    return public


def _finish_source_metadata(response: Any, metadata: dict[str, Any]) -> None:
    """Read source notices at EOF while the query's physical session is held.

    PyMySQL's unbuffered cursor only receives warning_count in its final EOF
    packet. Reading SHOW WARNINGS earlier would consume the unfinished result.
    """
    metadata.update(_source_result_metadata(response))
    captured = getattr(response, "_rubiksql_source_result_meta", {}) or {}
    connection = captured.get("_mysql_connection")
    if connection is None:
        result = getattr(getattr(response, "_row_iter", None), "_real_result", None)
        connection = getattr(getattr(result, "cursor", None), "connection", None)
    if connection is None or not type(connection).__module__.startswith("pymysql."):
        return
    driver_result = getattr(connection, "_result", None)
    if getattr(driver_result, "unbuffered_active", False) or not getattr(driver_result, "warning_count", 0):
        return
    # No new statement intervenes between the original cursor and this lookup.
    import pymysql.cursors
    with connection.cursor(pymysql.cursors.Cursor) as cursor:
        cursor.execute("SHOW WARNINGS")
        warnings = cursor.fetchall()
    if any(int(row[1]) == 1260 for row in warnings):
        metadata.update(
            possibly_truncated=True, truncation_kind="cells", truncation_limit=None,
            source_result_notice=("The result may be incomplete: MySQL warning 1260 reports that "
                                  "GROUP_CONCAT values were cut by group_concat_max_len; returned cell values are partial."),
        )


def _external_failure(detail: str, *, secrets: tuple[str, ...], cause: BaseException | None = None,
                      max_chars: int = 2000) -> dict[str, Any]:
    result = {"error": public_error_text(detail, secrets=secrets, max_chars=max_chars)}
    if cause is not None:
        from rubiksql_hb.knowledge_profile import _driver_errors, _elasticsearch_diagnostic
        from rubik_engine.hb.database.elasticsearch.auth import BasicAuthBlocked
        from rubik_engine.hb.database.elasticsearch.errors import is_opaque_sql_failure

        errors = tuple(_driver_errors(cause))
        stopped = next((error for error in errors if isinstance(error, BasicAuthBlocked)), None)
        if stopped is not None:
            return {"error": public_error_text(stopped.message, secrets=secrets), "_basic_auth_stop": True}
        if summary := _elasticsearch_diagnostic(cause):
            result["_public_source_failure"] = public_error_text(summary, secrets=secrets)
        if any(is_opaque_sql_failure(error) and getattr(error, "recovery_exhausted", False)
               for error in errors):
            result["_source_recovery_exhausted"] = True
    return result


def _external_response_error(response: Any) -> RuntimeError:
    detail = response.error_message or response.error_type or "query failed"
    error = RuntimeError(detail)
    # Keep the existing repair text, while making the structured driver cause
    # available to callers of both the preview and the streaming executor.
    raise_on_error = getattr(response, "raise_on_error", None)
    if callable(raise_on_error):
        try:
            raise_on_error()
        except Exception as cause:
            error.__cause__ = cause
    return error


def _consume_external_response(
    response: Any,
    *,
    secrets: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Consume one already-open HB response under all external payload caps."""
    # HB's iterator destructor drains its response unless the response has already been
    # closed.  Keep close() in this frame so it runs before ``iterator`` is destroyed on
    # every return/exception; otherwise a two-row application cap can still fetch millions
    # of discarded source rows while this function unwinds.
    try:
        if not response.ok:
            error = _external_response_error(response)
            return _external_failure(str(error), secrets=secrets, cause=error)

        raw_columns = response.columns
        source_meta = _source_result_metadata(response)
        if len(raw_columns) != len(set(raw_columns)):
            return {
                "error": (
                    "external result contains duplicate column names; assign a unique "
                    "SQL alias to every projected column"
                )
            }
        columns = _dedupe_cols(raw_columns)
        if len(columns) > _EXTERNAL_QUERY_MAX_COLUMNS:
            return {
                "error": (
                    f"external result has {len(columns)} columns; maximum is "
                    f"{_EXTERNAL_QUERY_MAX_COLUMNS}"
                )
            }

        rows: list[dict[str, Any]] = []
        # The advertised cap covers the exact serialized ``columns`` plus ``rows``
        # fragments.  Include the empty rows brackets now and one comma for every
        # row after the first; omitting JSON structure bytes makes a near-limit
        # result exceed its own reported hard bound.
        payload_bytes = _json_bytes(columns) + _json_bytes(rows)
        if payload_bytes > _EXTERNAL_RESULT_MAX_BYTES:
            return {
                "error": (
                    "external result column metadata exceeds the serialized "
                    f"payload maximum of {_EXTERNAL_RESULT_MAX_BYTES} bytes"
                )
            }
        row_limit_reached = False
        payload_limit_reached = False
        truncated_cells = 0
        observed_row_count = 0
        iterator = iter(response)
        for _ in range(_EXTERNAL_QUERY_MAX_ROWS + 1):
            try:
                raw_row = next(iterator)
            except StopIteration:
                break
            observed_row_count += 1
            if len(rows) == _EXTERNAL_QUERY_MAX_ROWS:
                row_limit_reached = True
                break
            if raw_columns != columns:
                raw_row = dict(
                    zip(columns, [raw_row.get(name) for name in raw_columns])
                )
            visible_row: dict[str, Any] = {}
            row_truncated_cells = 0
            for name in columns:
                value, was_truncated = _bounded_external_value(raw_row.get(name))
                visible_row[name] = value
                row_truncated_cells += int(was_truncated)
            row_bytes = _json_bytes(visible_row) + int(bool(rows))
            if payload_bytes + row_bytes > _EXTERNAL_RESULT_MAX_BYTES:
                payload_limit_reached = True
                break
            rows.append(visible_row)
            payload_bytes += row_bytes
            truncated_cells += row_truncated_cells

        _finish_source_metadata(response, source_meta)
        truncated = row_limit_reached or payload_limit_reached or truncated_cells > 0
        return {
            "columns": columns,
            "rows": rows,
            "row_count": observed_row_count if row_limit_reached or payload_limit_reached else len(rows),
            "row_count_exact": not (row_limit_reached or payload_limit_reached or source_meta.get("possibly_truncated")),
            "row_count_lower_bound": observed_row_count,
            "observed_row_count": observed_row_count,
            "preview_row_count": len(rows),
            "rows_truncated": row_limit_reached or payload_limit_reached,
            "truncated": truncated,
            "max_rows": _EXTERNAL_QUERY_MAX_ROWS,
            "max_columns": _EXTERNAL_QUERY_MAX_COLUMNS,
            "max_cell_chars": _EXTERNAL_CELL_MAX_CHARS,
            "max_result_bytes": _EXTERNAL_RESULT_MAX_BYTES,
            "payload_bytes": payload_bytes,
            "truncated_cells": truncated_cells,
            "row_limit_reached": row_limit_reached,
            "payload_limit_reached": payload_limit_reached,
            **source_meta,
        }
    finally:
        if locals().get("row_limit_reached") or locals().get("payload_limit_reached"):
            _abort_mysql_stream(response)
        try:
            response.close()
        except Exception:
            pass


@contextmanager
def external_preview_timeout(database: Database, timeout_sec: float | None):
    """Apply a source-owned real deadline, optionally on its isolated facade."""
    if timeout_sec is None:
        yield database
        return
    factory = getattr(database, "_rubiksql_preview_timeout", None)
    with factory(float(timeout_sec)) if factory is not None else nullcontext(database) as preview_database:
        deadline = getattr(preview_database, "_rubiksql_statement_timeout", None)
        if deadline is not None:
            with deadline(float(timeout_sec)):
                yield preview_database
        elif factory is not None:
            # Existing non-product hosts may implement the full timeout inside
            # their preview factory. Preserve that optional facade contract.
            yield preview_database
        else:
            raise RuntimeError("source does not provide the requested SQL preview timeout")


def _exec_external(
    database: Database,
    sql: str,
    *,
    relation_scope: ExternalRelationScope | None,
    timeout_sec: float | None = None,
    preview_timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Execute one bounded, explicitly read-only query through HeavenBase.

    The database account remains the hard security boundary.  ``readonly=True`` and the
    up-front dialect-aware check are defence in depth: HeavenBase documents that its SQL parser
    is a conservative guard, not a substitute for an Oracle/Trino/Hive read-only principal.

    Args:
        database: Runtime-only HeavenBase database facade.  Its credentials are resolved from
            the environment by :mod:`rubiksql_hb.source`, never from the persisted registry.
        sql: One read-only SQL statement in the source dialect.
        relation_scope: Trusted source relation policy. Missing policy fails closed.

    Returns:
        A bounded SQL result.  ``truncated`` is true when at least one row exists beyond the
        configured cap. ``row_count`` is the exact total after a successful COUNT,
        or an observed lower bound when ``row_count_exact`` is false; it is not
        necessarily the number of retained preview rows.
    """
    raw_secrets = getattr(database, "_rubiksql_redaction_values", ())
    secrets = tuple(
        value
        for value in raw_secrets
        if isinstance(value, str) and value
    )
    statement = sql.strip() if isinstance(sql, str) else ""
    if not statement:
        return {"error": "sql must be a non-empty read-only statement"}
    if relation_scope is None:
        return {"error": "external query requires a configured relation allowlist"}
    statement = _external_statement_for_execution(statement)
    parsed = _parse_single_external_select(
        statement,
        dialect=database.dialect,
        dialect_spec=database.dialect_spec,
    )
    if parsed is None or not is_sql_readonly(
        statement,
        dialect=database.dialect,
        dialect_spec=database.dialect_spec,
    ):
        return {"error": "only read-only SELECT/WITH statements are allowed for external sources"}
    scope_error = _external_relation_scope_error(parsed, relation_scope)
    if scope_error is not None:
        return {"error": scope_error}

    # ``stream_results`` asks SQLAlchemy dialects to avoid eagerly buffering a massive cursor.
    # HB's SQLResponse itself is lazy, but its convenience exporters drain the cursor; consume
    # only N+1 rows and close the response explicitly instead of calling to_dicts()/cache().
    query = sa.text(statement).execution_options(
        stream_results=True,
        max_row_buffer=_EXTERNAL_QUERY_MAX_ROWS + 1,
    )
    response = None
    try:
        from rubiksql_hb.observation import execute_observed, observed
        with external_preview_timeout(database, preview_timeout_sec) as preview_database:
            response = execute_observed(preview_database, query, readonly=True, safe=True)
            with observed("database", operation="external_result_fetch"):
                result = _consume_external_response(response, secrets=secrets)
        if result.get("possibly_truncated"):
            result["count_status"] = "source_limited"
        elif result.get("rows_truncated"):
            _count_external_result(database, statement, result, timeout_sec=timeout_sec,
                                   secrets=secrets)
        else:
            result.setdefault("count_status", "complete")
        return result
    except Exception as exc:  # metadata/driver failures may surface during lazy consumption
        return _external_failure(f"external result stream failed ({type(exc).__name__}): {exc}",
                                 secrets=secrets, cause=exc)
    finally:
        # Do not close the iterator: HB intentionally drains there. Closing the response
        # releases the cursor/connection without materialising the remaining rows.
        try:
            response.close()
        except Exception:
            pass


def exec_session(
    url: SQLTarget,
    sql: str,
    session_id: str = "",
    timeout_sec: float | None = None,
    *,
    external_scope: ExternalRelationScope | None = None,
    external_timeout_sec: float | None = None,
    count_timeout_sec: float | None = None,
) -> dict[str, Any]:
    """run_sql path: execute against base + this session's intermediates.

    Also the executor for run_sql_base / submit_final_sql (via exec_sql), so the timeout guard
    here covers every read/submit path. ``timeout_sec`` selects WHICH budget: exec_sql passes
    the 30s final-answer budget, while run_sql leaves it None and keeps the 20-minute
    exploration budget — a slow scratch query is legitimate, a slow answer is not."""
    capture = _RESULT_CAPTURE.get()
    if capture is not None:
        consume, cancelled = capture
        try:
            # stream_sql_rows is also the native full CSV cursor path. Consume
            # this one execution completely into the host pager, never rerun SQL
            # or replace it with OFFSET queries to recover missing preview rows.
            external = isinstance(url, Database)
            # Keep the source's normal driver/server statement protection on
            # this cursor. Local consumer/admission waits are not fetch time.
            source_budget = external_timeout_sec if external_timeout_sec is not None else timeout_sec
            with external_preview_timeout(url, source_budget) if external else nullcontext(url) as target:
                with stream_sql_rows(target, sql, external_scope=external_scope,
                                     timeout_sec=source_budget if external else timeout_sec,
                                     cancelled=cancelled, session_id=session_id) as stream:
                    return consume(stream.columns, stream.rows)
        except Exception as exc:
            secrets = getattr(url, "_rubiksql_redaction_values", ()) if isinstance(url, Database) else ()
            detail = str(exc)
            return _external_failure(detail, secrets=secrets, cause=exc, max_chars=max(2000, len(detail)))
    if isinstance(url, Database):
        return _exec_external(url, sql, relation_scope=external_scope,
                              timeout_sec=external_timeout_sec, preview_timeout_sec=timeout_sec)

    from rubiksql_hb.observation import observed
    with observed("waiting", operation="sqlite_connect"):
        conn = _connect(url, session_id)
    budget = _SQL_TIMEOUT_SEC if timeout_sec is None else float(timeout_sec)
    fired = _install_progress_guard(conn, budget)
    try:
        with observed("database", operation="sqlite_execute_and_fetch"):
            conn.execute("BEGIN")  # Preview and COUNT observe the same SQLite snapshot.
            cur = conn.execute(sql)
            cols = [d[0] for d in cur.description] if cur.description else []
            cols = _dedupe_cols(cols)
            result = _consume_sqlite_preview(cur, cols)
            cur.close()
        if result["rows_truncated"]:
            _count_sqlite_result(conn, sql, result,
                                 budget if count_timeout_sec is None else float(count_timeout_sec))
        else:
            result["count_status"] = "complete"
        return result
    except sqlite3.OperationalError as e:
        if fired["v"]:
            return {"error": _TIMEOUT_MSG.format(t=int(budget))}
        return {"error": str(e)}
    except Exception as e:
        return {"error": str(e)}
    finally:
        conn.close()


@dataclass(slots=True)
class SQLRowStream:
    """Positional rows without preview caps, with any source-imposed bounds."""
    columns: list[str]
    rows: Iterator[tuple[Any, ...]]
    source_result_meta: dict[str, Any] | None = None


class _SourceResultRows:
    """Keep source bounds beside an iterator without changing capture callbacks."""
    def __init__(self, rows, metadata):
        self.rows, self.source_result_meta = rows, metadata

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.rows)


class SQLResultCancelled(RuntimeError):
    """A user/owner cancellation retained in the saved completeness record."""

    reason = "cancelled"


@contextmanager
def stream_sql_rows(
    url: SQLTarget,
    sql: str,
    *,
    external_scope: ExternalRelationScope | None = None,
    timeout_sec: float | None = None,
    cancelled: Callable[[], bool] | None = None,
    sqlite_session_path: str | None = None,
    session_id: str = "",
) -> Iterator[SQLRowStream]:
    """Stream every original column/cell without preview caps or HB row caching.

    Source driver statement timeouts stay in force. SQLite also interrupts VM
    execution for cancellation or a stalled pull. Each execute/fetch gets its own
    no-progress budget; serialization, consumer pauses and save admission do not
    consume it. All sources check cancellation before and after each pull.
    An external owner's cancel_sql() can interrupt a driver blocked in execute.
    A retained SQLite session snapshot is attached read-only as ``sess`` so a
    materialised run_sql result can be exported after its live session closes.
    """
    from rubiksql_hb.observation import sql_timing_stage
    if sqlite_session_path is not None and isinstance(url, Database):
        raise ValueError("SQLite session snapshots cannot be attached to external sources")
    budget = (_FINAL_SQL_TIMEOUT_SEC if not isinstance(url, Database)
              else _external_timeout_seconds(url, None)) if timeout_sec is None else float(timeout_sec)
    # Elasticsearch's read-only HTTP client owns each request timeout and its
    # transient recovery window. A successful recovery may exceed this outer
    # wall clock; do not discard its result after execute/fetch returns.
    source_owns_recovery = isinstance(url, Database) and str(url.dialect) == "elasticsearch"
    operation_started = None

    def check() -> None:
        if cancelled is not None and cancelled():
            raise SQLResultCancelled("SQL result save cancelled")
        if (not source_owns_recovery and budget > 0 and operation_started is not None
                and time.monotonic() - operation_started >= budget):
            raise TimeoutError(f"SQL export timed out after {budget:g} seconds")

    @contextmanager
    def source_operation():
        nonlocal operation_started
        check()
        operation_started = time.monotonic()
        try:
            yield
            check()
        finally:
            # A suspended row iterator belongs to its consumer, which may be
            # waiting for background admission or writing the previous row.
            operation_started = None

    check()
    if not isinstance(url, Database):
        if not is_sql_readonly(sql, dialect="sqlite"):
            raise ValueError("only one read-only SELECT/WITH statement is allowed")
        with sql_timing_stage("connection"):
            conn = _connect(url, session_id)
        stopped: list[Exception] = []

        def progress() -> int:
            try:
                check()
                return 0
            except Exception as exc:
                stopped.append(exc)
                return 1

        conn.set_progress_handler(progress, min(_PROGRESS_OPS, 10000))
        try:
            if sqlite_session_path is not None:
                snapshot_uri = _readonly_uri("sqlite:///" + os.path.abspath(sqlite_session_path))
                conn.execute("ATTACH DATABASE ? AS sess", (snapshot_uri,))
            conn.execute("PRAGMA query_only = ON")
            conn.set_authorizer(_readonly_authorizer)
            with source_operation(), sql_timing_stage("db_to_first_row"):
                cur = conn.execute(sql)

            def sqlite_rows():
                while True:
                    with source_operation(), sql_timing_stage("fetch"):
                        row = cur.fetchone()
                    if row is None:
                        return
                    yield tuple(row)

            yield SQLRowStream([item[0] for item in cur.description or ()], sqlite_rows())
        except sqlite3.OperationalError:
            if stopped:
                raise stopped[0] from None
            raise
        finally:
            conn.close()
        return

    if external_scope is None:
        raise ValueError("external query requires a configured relation allowlist")
    with sql_timing_stage("precheck"):
        statement = _external_statement_for_execution(sql.strip())
        parsed = _parse_single_external_select(statement, dialect=url.dialect, dialect_spec=url.dialect_spec)
        if parsed is None or not is_sql_readonly(statement, dialect=url.dialect, dialect_spec=url.dialect_spec):
            raise ValueError("only read-only SELECT/WITH statements are allowed for external sources")
        scope_error = _external_relation_scope_error(parsed, external_scope)
        if scope_error:
            raise ValueError(scope_error)
    from rubiksql_hb.observation import execute_observed
    response = None
    complete = False
    try:
        with source_operation(), sql_timing_stage("db_to_first_row"):
            response = execute_observed(url, sa.text(statement).execution_options(
                stream_results=True, max_row_buffer=256), readonly=True, safe=True)
        if not response.ok:
            raise _external_response_error(response)
        columns = list(response.columns)
        source_meta = _source_result_metadata(response)
        # SQLResponse's public iterator caches every row and coerces to dict,
        # which both grows memory and loses duplicate column names. Read the
        # pinned raw iterator instead; SQLAlchemy RowMapping keeps positional data.
        raw_iterator = getattr(response, "_row_iter", None)
        if raw_iterator is None:
            raw_iterator = iter(getattr(response, "_rows", ()))

        def external_rows():
            nonlocal complete
            while True:
                exhausted = False
                with source_operation(), sql_timing_stage("fetch"):
                    try:
                        row = next(raw_iterator)
                    except StopIteration:
                        exhausted = True
                if exhausted:
                    complete = True
                    _finish_source_metadata(response, source_meta)
                    return
                if hasattr(row, "_data"):
                    values = tuple(row._data)
                elif isinstance(row, Mapping):
                    if len(columns) != len(set(columns)):
                        raise ValueError("source row mapping cannot preserve duplicate columns")
                    values = tuple(row[name] for name in columns)
                else:
                    values = tuple(row)
                if len(values) != len(columns):
                    raise ValueError("source row width differs from result columns")
                yield values

        yield SQLRowStream(columns, _SourceResultRows(external_rows(), source_meta), source_meta)
    finally:
        if response is not None:
            if not complete:
                _abort_mysql_stream(response)
            response.close()


def save_temp(url: SQLTarget, sql: str, table_name: str, session_id: str) -> dict[str, Any]:
    """save_sql_as_table path: materialise an intermediate into THIS run's session file."""
    if isinstance(url, Database):
        return {
            "error": (
                f"save_sql_as_table is unavailable for external {url.dialect} sources; "
                "use a self-contained CTE so the business source remains read-only"
            )
        }
    if not session_id:
        return {"error": "save_sql_as_table is only available inside an agent run (no session)."}
    conn = _connect(url, session_id)
    tbl = _quote_ident(table_name)
    budget = _SQL_TIMEOUT_SEC
    fired = _install_progress_guard(conn)
    try:
        conn.execute(f'DROP TABLE IF EXISTS sess.{tbl}')
        conn.execute(f'CREATE TABLE sess.{tbl} AS {sql}')
        n = conn.execute(f'SELECT COUNT(*) FROM sess.{tbl}').fetchone()[0]
        conn.commit()
        export_sql = f'SELECT * FROM sess.{tbl}'
        cur = conn.execute(export_sql)
        try:
            columns = _dedupe_cols([item[0] for item in cur.description or ()])
            preview = _consume_sqlite_preview(cur, columns)
        finally:
            cur.close()
        note = (f"Intermediate '{table_name}' saved for this run — reference it by name in "
                f"run_sql. submit_final_sql runs WITHOUT these intermediates, so before "
                f"submitting rewrite your answer as ONE self-contained SQL over the base "
                f"tables (inline intermediates as CTEs). Don't name an intermediate the "
                f"same as a base table.")
        preview.update(table=table_name, row_count=n, row_count_exact=True,
                       count_status="complete", export_sql=export_sql, note=note)
        return preview
    except sqlite3.OperationalError as e:
        if fired["v"]:
            # `budget`, not the module default: the caller may be running under the 30s
            # final-answer budget, and reporting 1200 there tells the model its query ran for
            # twenty minutes when it was cancelled at thirty seconds — a number that makes the
            # advice underneath it look absurd and invites the wrong rewrite.
            return {"error": _TIMEOUT_MSG.format(t=int(budget))}
        return {"error": str(e)}
    except Exception as e:
        return {"error": str(e)}
    finally:
        conn.close()


def list_session_tables(session_id: str) -> list[str]:
    """Names of the intermediate tables saved in this run's session file."""
    if not session_id or not os.path.exists(_session_path(session_id)):
        return []
    conn = sqlite3.connect(_session_path(session_id))
    try:
        return [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    except Exception:
        return []
    finally:
        conn.close()


def close_session(session_id: str) -> None:
    """Delete this run's session file at end-of-run (in our own per-process subdir).
    Leftovers from a crashed run are cleared by sweep_sessions() when a process next finds
    our pid dead."""
    if not session_id:
        return
    base = _session_path(session_id)
    for p in (base, base + "-wal", base + "-shm", base + "-journal"):
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass


def _pid_alive(pid: int) -> bool:
    """True if a process with this pid currently exists.

    Windows MUST NOT probe via ``os.kill(pid, 0)``: there the call maps to
    TerminateProcess semantics (it can KILL a live sibling MCP server) and raises
    WinError 87 for dead pids, which leaked as a C-level pending exception and
    crashed server startup (SystemError at the next builtin call). Use an
    information-only OpenProcess handle instead.
    """
    if os.name == "nt":
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
        if not h:
            # access denied (5) → exists but not ours; invalid parameter (87) → dead
            return ctypes.get_last_error() == 5 or kernel32.GetLastError() == 5
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(h, ctypes.byref(code)):
                return True   # be conservative — don't delete on uncertainty
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True   # exists but owned by someone else
    except Exception:
        return True   # be conservative — don't delete on uncertainty
    return True


def sweep_sessions() -> int:
    """Startup hygiene. Remove ONLY this process's own session subdir (a prior incarnation
    that reused our pid is dead) and the subdirs of already-DEAD processes — NEVER a live
    sibling MCP subprocess's subdir (that would delete intermediates a concurrent run is
    still using). Also drops any legacy flat session files from the pre-isolation layout."""
    if not os.path.isdir(_SESSION_DIR):
        return 0
    me = os.getpid()
    removed = 0
    for name in os.listdir(_SESSION_DIR):
        path = os.path.join(_SESSION_DIR, name)
        if not os.path.isdir(path):
            try:                       # legacy flat sess_*.sqlite from before per-pid subdirs
                os.remove(path); removed += 1
            except Exception:
                pass
            continue
        try:
            pid = int(name)
        except ValueError:
            continue                   # unknown subdir — leave it alone
        if pid == me or not _pid_alive(pid):
            try:                       # count the session files we're about to drop
                removed += sum(1 for e in os.scandir(path) if e.is_file())
            except Exception:
                pass
            shutil.rmtree(path, ignore_errors=True)
        else:
            # An ALIVE pid we don't own — normally a live sibling MCP server, so leave its
            # in-flight files alone. But the pid may have been recycled by an unrelated
            # process (the original server died); drop only files too old to belong to any
            # in-flight run, so a recycled pid can't pin leftovers forever.
            removed += _drop_stale_files(path)
    return removed


def _drop_stale_files(dir_path: str) -> int:
    """Remove session files older than _SESSION_TTL_SEC, then the dir if it's left empty."""
    cutoff = time.time() - _SESSION_TTL_SEC
    removed = 0
    try:
        entries = list(os.scandir(dir_path))
    except Exception:
        return 0
    for e in entries:
        try:
            if e.is_file() and e.stat().st_mtime < cutoff:
                os.remove(e.path)
                removed += 1
        except Exception:
            pass
    try:
        if not os.listdir(dir_path):
            os.rmdir(dir_path)
    except Exception:
        pass
    return removed


def submit_sql(
    url: SQLTarget,
    sql: str,
    *,
    external_scope: ExternalRelationScope | None = None,
    external_timeout_sec: float | None = None,
    timeout_sec: float | None = None,
    count_timeout_sec: float | None = None,
) -> dict[str, Any]:
    """
    submit_final_sql path: validate syntax then execute the final answer against the base
    DB ONLY (no session file). The committed SQL must therefore be self-contained over the
    base tables — one still referencing a run's intermediate fails here ('no such table').

    Runs EXPLAIN before executing so syntax errors are caught early. Returns the same
    structure as exec_sql plus 'final: true' to signal this is the committed answer.
    """
    if not isinstance(url, Database):
        engine = _engine(url)
        try:
            with engine.connect() as conn:
                conn.execute(sa.text(f"EXPLAIN {sql}"))
        except Exception:
            # EXPLAIN can reject valid SQL (e.g. SQLite rejects double-quoted
            # identifiers in EXPLAIN even though execution succeeds). Fall through
            # and let exec_sql surface any genuine errors.
            pass
        finally:
            engine.dispose()

    result = exec_sql(url, sql, external_scope=external_scope,
                      external_timeout_sec=external_timeout_sec, timeout_sec=timeout_sec,
                      count_timeout_sec=count_timeout_sec)
    if "error" not in result:
        result["final"] = True
    return result
