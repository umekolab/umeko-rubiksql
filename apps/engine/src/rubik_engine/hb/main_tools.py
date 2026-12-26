"""Project tool bodies restored from main d59cf55; hosting is in main_runtime.

Do not improve these tool bodies independently of the pinned core contract.
"""
from __future__ import annotations
import json
import re
import heavenbase as hb
from rubiksql_hb.knowledge_session import knowledge_sessions
from rubiksql_hb.query_policy import validate_query_spec
from rubiksql_hb.schema import normalize_rule_scope
from rubiksql_hb.profile_runtime import search_active_profile_vectors
from rubiksql_hb.tools.schema import db_info, tab_info, col_info, fd_check as _fd_check
from rubiksql_hb.tools.grain import audit_measure_grain as _audit_measure_grain
from rubiksql_hb.tools.sql import exec_sql, exec_session, save_temp, list_session_tables, close_session as _close_session, submit_sql as _submit_sql
from rubiksql_hb.tools.knowledge import read_examples, add_example, add_synonym, resolve_synonyms, get_rules as _get_rules, match_rule_triggers as _match_rule_triggers, save_rule as _save_rule, update_rule as _update_rule, query_knowledge as _query_knowledge, QUERY_ENTITIES as _QUERY_ENTITIES, query_frame as _query_frame, _frame_vocab as _normalize_knowledge_spec, _normalize_where as _normalize_knowledge_where
from rubiksql_hb.tools.template import render_sql_template
from .main_runtime import _SOURCE_REGISTRY, _source, _ws_for, _db_url, _db_target, _external_sql_scope, _active_profile_for, _public_error, _public_input_error, _source_target_error, _RUN_EXAMPLES
# 工具正文与 main 逐字一致；列检索与枚举值检索由 main_runtime 托管（常驻列向量索引 + 分段耗时日志）
from .main_runtime import fuzzy_enum, fuzzy_enum_values


def _sanitize_sql_result(result: dict, *, external: bool) -> dict:
    """Separate safe SQL-input diagnostics from untrusted provider failures."""
    if "error" not in result:
        return result
    if not external:
        # The local SQLite executor is SQLite-only and its diagnostics are needed for
        # iterative SQL repair. This path cannot contain an enterprise provider DSN.
        return {**result, "error": _public_input_error(result["error"], max_chars=max(2000, len(str(result["error"]))))}
    safe_error = _safe_external_sql_error(result["error"])
    if safe_error is not None:
        return {**result, "error": safe_error}
    envelope = _public_error(result["error"], code="SOURCE_QUERY_FAILED", stage="SOURCE_EXECUTE")
    # Product difference from main: main drops the provider's message entirely, which leaves
    # the model unable to repair a wrong column, type or function on MySQL/PostgreSQL/Hive/
    # Trino/Oracle. The executor already redacted it; redact again with this source's
    # secrets and keep only the database's own diagnosis.
    reason = _provider_diagnosis(result["error"])
    return {**result, "error": f"{envelope}: {reason}" if reason else envelope}


_THRIFT_MESSAGE = re.compile(r"errorMessage=(['\"])(.*?)\1\s*\)", re.S)


def _provider_diagnosis(error: object, *, max_chars: int = 1200) -> str:
    """The database's explanation of a failed query, with credentials, routes and the echoed SQL removed."""
    if not isinstance(error, str):
        return ""
    text = _public_input_error(error)
    # SQLAlchemy appends the statement, its parameters and a documentation link.
    for marker in ("\n[SQL:", "[SQL:", "(Background on this error"):
        text = text.split(marker, 1)[0]
    # HiveServer2 drivers render the whole Thrift response, Java stack included.
    thrift = _THRIFT_MESSAGE.search(text)
    if thrift:
        text = thrift.group(2)
    return " ".join(text.split())[:max_chars]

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
                **getattr(spec, "source_info", {}),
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

def _sql_timeouts(db_id: str, timeout_s: float | None, *, exploratory: bool) -> dict:
    """Keep the preview deadline separate from the normal full-result COUNT budget."""
    import math
    from ..sources.kinds import local_file
    source = _source(db_id)
    normal = float(source.spec.connection.get("query_timeout_s") or source.sql_timeout_s)
    requested = (min(20.0, normal) if exploratory and local_file(getattr(source, "kind", "sqlite")) else normal) if timeout_s is None else float(timeout_s)
    if not math.isfinite(requested) or requested <= 0:
        raise ValueError("timeout_s must be a positive finite number")
    budget = min(requested, normal)
    return {"timeout_sec": budget, "external_timeout_sec": normal,
            "count_timeout_sec": normal}


@_serial
def run_sql(db_id: str, sql: str, session_id: str = "", timeout_s: float | None = None) -> dict:
    """Execute a SQL query and return results. Sees the base tables plus any intermediate
    tables saved this run via save_sql_as_table (session_id is injected by the agent)."""
    try:
        scope = _external_sql_scope(db_id)
        target = _db_target(db_id)
        timeouts = _sql_timeouts(db_id, timeout_s, exploratory=True)
    except Exception as exc:
        return _source_target_error(db_id, exc)
    if target is None:
        return {"error": f"db_id '{db_id}' not registered. Call register_database first."}
    return _sanitize_sql_result(
        exec_session(target, sql, session_id, external_scope=scope, **timeouts),
        external=scope is not None or not isinstance(target, str),
    )

def run_sql_base(db_id: str, sql: str, session_id: str = "", timeout_s: float | None = None) -> dict:
    """Execute a SQL query against the BASE TABLES ONLY — the SAME conditions as
    submit_final_sql (your run's intermediate tables are NOT visible). Use this to verify a
    self-contained final answer before submitting: if it passes here it will pass submit."""
    try:
        scope = _external_sql_scope(db_id)
        target = _db_target(db_id)
        timeouts = _sql_timeouts(db_id, timeout_s, exploratory=False)
    except Exception as exc:
        return _source_target_error(db_id, exc)
    if target is None:
        return {"error": f"db_id '{db_id}' not registered. Call register_database first."}
    return _sanitize_sql_result(
        exec_sql(target, sql, external_scope=scope, **timeouts),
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
        # Verified host-selected examples are a run overlay. They are already
        # permission-filtered by RunService and are retained in the same E-id
        # namespace as ordinary retrieval, so expand_examples remains unchanged.
        overlay = [dict(row) for row in _RUN_EXAMPLES.get()
                   if isinstance(row, dict)
                   and str(row.get("source_id", row.get("logical_source_id", db_id))) == str(db_id)]
        overlay = [row for row in overlay if str(row.get("question") or "").strip() and str(row.get("sql") or "").strip()]
        rows = overlay[:max(0, int(top_k))]
        if len(rows) < int(top_k):
            existing = {str(row.get("id")) for row in rows if row.get("id") is not None}
            persisted = read_examples(
                _ws_for(db_id), db_id, question, top_k=top_k, menu=True,
            )
            rows.extend(row for row in persisted if str(row.get("entity_id") or row.get("object_id") or "") not in existing)
        rows = rows[:max(0, int(top_k))]
        out = []
        for row in rows:
            if row.get("error"):
                out.append(row)
                continue
            source_id = str(row.get("entity_id") or row.get("object_id") or row.get("id") or "")
            if any(row is item for item in overlay):
                source_id = "run:" + source_id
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
def submit_final_sql(db_id: str, sql: str, session_id: str = "", timeout_s: float | None = None) -> dict:
    """Validate SQL syntax then execute it as the confirmed final answer."""
    try:
        scope = _external_sql_scope(db_id)
        target = _db_target(db_id)
        timeouts = _sql_timeouts(db_id, timeout_s, exploratory=False)
    except Exception as exc:
        return _source_target_error(db_id, exc)
    if target is None:
        return {"error": f"db_id '{db_id}' not registered."}
    return _sanitize_sql_result(
        _submit_sql(target, sql, external_scope=scope, **timeouts),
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
    It complements ranked similarity tools by returning one exact-filter page (default 50, hard cap 200). A page is not all matching knowledge: inspect truncated/complete and follow next_args with offset until truncated is false. Counts must use query_spec aggregation over stored records; Enum indexes can be incomplete or sample-based: from_sample and coverage_note describe their scope. Missing indexed values can still exist in the source; use SQL for full distinct counts or complete value lists.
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

_SPEC_HIDDEN_IDS = frozenset({"rule", "example"})

def query_spec(db_id: str, entity: str, spec: dict = {}) -> dict:
    """COMPUTE over the KNOWLEDGE BASE with a full query spec — aggregation, projection and ordering, where query_knowledge only filters and lists. Same six entities (rule | example | synonym | column | table | enum_value), same scope: this database's curated knowledge, never the SQL database's data (run_sql is for data).
    `spec` keys: filter (same operators as query_knowledge's where), select (list of fields to return), group_by (list of fields) with aggregate mapping each output name to {op: {"field": <field>}} where op is count | min | max | sum | avg, having, order (field names, "-" prefix for descending), offset, and limit (default 50, hard cap 200). Per-group counts are exact over ALL matching records, but the result lists at most `limit` rows or group rows (up to 200) — when more exist the result carries "truncated": true; raise limit or page with offset.
    Worked examples. Enum aggregates count stored index records, which can come from a sample; they never establish source COUNT(DISTINCT). Use run_sql for full distinct counts, extrema and complete value lists. Stored table row-count observations (n_rows includes estimate provenance): query_spec(entity="table", spec={"select": ["name", "n_rows"], "order": ["-n_rows"]}). Stored examples per difficulty: query_spec(entity="example", spec={"group_by": ["difficulty"], "aggregate": {"n": {"count": {"field": "entity_id"}}}}).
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
        validate_query_spec(spec)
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

def render_template(template: str, params: dict) -> str:
    """Render a SQL template by substituting {param_name} placeholders."""
    try:
        return render_sql_template(template, params)
    except KeyError as e:
        return f"ERROR: {_public_input_error(e)}"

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
