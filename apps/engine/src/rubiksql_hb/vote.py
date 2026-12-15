"""
nl2sql_vote — self-consistency ensemble with an agentic judge model.

Opens ONE MCP session for the entire vote pipeline:
  1. N sub-agents run concurrently on that session (candidates)
  2. Judge runs on the same session — no second MCP startup

The judge runs an agentic loop (one prompt covers complete and truncated result states) and ALWAYS
finalizes its answer via submit_final_sql, so the returned rows come from SQL execution
— never the model's transcribed rows. Tools: run_sql, submit_final_sql, get_rules,
get_examples, get_col_info / get_tab_info / get_db_info, search_columns / search_values,
save_sql_as_table / list_temp_tables. The top relevant business rules are also pre-injected
into the judge's prompt (it can call get_rules for more).

Usage:
    from rubiksql_hb.vote import nl2sql_vote
    result = nl2sql_vote("total revenue", "customers_demo")
"""

from contextlib import nullcontext
import hashlib
import json
import math
import os
import re as _re
import sys
import time
import uuid

from mcp import ClientSession
from .llm_runtime import TRANSPORT_PROTOCOL, achat_turn, build_llm, merge_usage
from .model_render import (
    MODEL_PROTOCOL,
    fenced_sql,
    model_tool_content,
    render_rules,
    table_display as _table_display,
)
from .sql_action import SQL_ACTIONS, SQL_RESULTS_NOTE

# The shared per-db MCP session machinery now lives in nl2sql (used by both single and
# vote modes); import it here.
from .nl2sql import (
    tool_input_schema,
    _db_knowledge_fingerprint,
    _call_mcp, _raw_call, _strip_db_id, _log, _normalize_tool_name,
    _LOG_META_PREFIX, _tool_result_content, _trace, _trace_tool_call,
    _register_tool_props, _parse_tool_args, _normalize_tool_args,
    _gather_in_session,
    _gather_mixed_in_session,
    _get_shared_session, _evict_shared_session, _DEAD_SESSION_EXCS,
    _SESSION_ID, _QUESTION_HINTS,
    _PROVIDERS,
    _RuleTriggerState,
    _source_system_prefix,
    _question_vocabulary,
    _VERSION_CHANGED_ERROR,
    _start_model_result_pages, _bound_model_result, _result_reader_tool,
    _MODEL_RESULT_VERSION,
)
from .question import question_hints, question_with_hint
from .tools.knowledge import degraded_rules_result

# ── display config ────────────────────────────────────────────────────────────

# Shares RUBIKSQL_RUN_SQL_MAX_ROWS with the candidate side, because the two views are of the
# same rows and a reader comparing them should not have to know they were cut at different
# places: raising the candidates' window while the judge keeps a 64-row one would leave the
# judge deciding on strictly less than the candidates saw. Both default to 64, so an
# env-less run is byte-identical.
#
# Unlike the candidate knob this one needs no separate cache-key entry — the judge key is a
# hash of `user_msg`, which already contains the rendered preview, so a different window
# produces a different key on its own.
_JUDGE_MAX_ROWS  = int(os.environ.get("RUBIKSQL_RUN_SQL_MAX_ROWS", "64"))
_JUDGE_MAX_TURNS = 200  # runaway guard: cap total judge turns
_JUDGE_MAX_NUDGES = 2   # B1: times we re-prompt a judge that stopped without submitting
_REVIEWER = os.environ.get("RUBIKSQL_REVIEWER", "1").lower() not in {"0", "false"}
_REVIEWER_SEED = int(os.environ.get("RUBIKSQL_REVIEWER_SEED", "45"))
_REVIEWER_SYSTEM = """Review one business SQL answer using the question, business rules,
schema and execution evidence. Correct only a concrete defect you can substantiate:
wrong business definition, output columns, entity grain, join population, filters,
date interval, units, arithmetic or NULL handling. A bounded preview cannot establish
the complete result. Do not rewrite valid SQL for stylistic preferences.
Use available tools to verify a proposed correction. Always finalize with
submit_final_sql, preserving the original SQL when no defect is established.
""" + SQL_RESULTS_NOTE


def _review_risk_signal(chosen: dict) -> str:
    """Select answers whose result or SQL benefits from a semantic review."""
    rows = chosen.get("rows") or []
    if _result_is_partial(chosen):
        return "bounded-result"
    if not rows:
        return "empty-result"
    if any(value is None for row in rows[:1]
           for value in (row.values() if isinstance(row, dict) else row)):
        return "null-cells"
    if _re.search(r"\b(?:JOIN|UNION|GROUP\s+BY|COUNT|SUM|AVG)\b",
                  chosen.get("sql") or "", _re.IGNORECASE):
        return "join-or-aggregate"
    return ""


def _tool_result_error(result: object) -> object:
    """Return the first error a judge tool result carries, or None.

    Dict results (run_sql, submit_final_sql, audit_measure_grain, …) hold ``error``
    directly — the shape the old inline extraction covered. List results (get_rules,
    get_examples, query_knowledge) carry error ROWS, which that extraction silently
    dropped: a degraded ``get_rules`` answers with exactly one such row
    (``knowledge.RULES_RETRIEVAL_FAILED_ERROR``), and since the judge's transcript is
    never stored, ``judge_debug.tool_calls[].error`` carries that failure into the
    business result's ``degraded_retrieval`` status.

    Args:
        result (object): Whatever the tool returned — dict, list of rows, or scalar.

    Returns:
        object: The error value (usually str), or None when the result carries none.
    """
    if isinstance(result, dict):
        return result.get("error")
    if isinstance(result, list):
        return next((row.get("error") for row in result
                     if isinstance(row, dict) and row.get("error")), None)
    return None


def _with_audit_sql_action_prompt(
    system: str,
    effective_capabilities: frozenset[str],
) -> str:
    """Note the grain-audit tool only when the runtime actually exposes it.

    Under native transport the tool's schema rides the tools array; this line only
    tells the judge the capability exists at all.
    """
    if "audit_measure_grain" not in effective_capabilities:
        return system
    return system + "\nThe runtime also provides the read-only audit_measure_grain diagnostic."


async def _judge_runtime_tools(
    session: ClientSession,
    active_tools: frozenset[str],
) -> tuple[list[object], frozenset[str]]:
    """Read the served tool registry and return its intersection with the route."""
    tools = list((await session.list_tools()).tools)
    _register_tool_props(tools)
    effective = frozenset(tool.name for tool in tools if tool.name in active_tools)
    return tools, effective


async def _review_final(chosen, question, db_id, session, judge_model, verbose,
                        judge_provider, judge_tools):
    """Review the current answer with fresh execution; preserve its provenance."""
    runtime_tools, effective_capabilities = await _judge_runtime_tools(session, judge_tools)
    rows = chosen.get("rows", [])
    preview = model_tool_content("submit_final_sql", chosen, max_rows=_JUDGE_MAX_ROWS)
    truncated = len(rows) > _JUDGE_MAX_ROWS or _result_is_partial(chosen)
    user_msg = (
        f"Question: {question}\n\nChosen SQL:\n{fenced_sql(chosen.get('sql') or '')}\n\n"
        f"Executed result ({chosen.get('row_count', len(rows))} returned rows):\n{preview}\n\n"
        "Submit corrected SQL for a verified business defect; otherwise submit unchanged."
    )
    system = _with_audit_sql_action_prompt(
        _source_system_prefix(db_id) + _REVIEWER_SYSTEM + _REVIEWER_COMMON,
        effective_capabilities,
    )
    sh = hashlib.sha256(system.encode()).hexdigest()[:16]
    candidates = [dict(chosen)]
    reviewed = await _run_judge(
        candidates, user_msg, db_id, session, judge_model, _REVIEWER_SEED, verbose,
        any_truncated=truncated or bool(chosen.get("truncated")),
        judge_provider=judge_provider, question=question, system=system,
        active_tools=effective_capabilities, runtime_tools=runtime_tools,
    )
    changed = (" ".join((reviewed.get("sql") or "").split())
               != " ".join((chosen.get("sql") or "").split()))
    reviewed = dict(reviewed)
    reviewed["reviewer_debug"] = {
        "active": True, "changed": changed,
        "original_sql": chosen.get("sql") or "",
        "system_hash": sh, "v": 1,
    }
    if not changed:
        # keep the judge's richer execution record when nothing changed
        merged = dict(chosen)
        merged["reviewer_debug"] = reviewed["reviewer_debug"]
        return merged
    # record hygiene: the reviewer runs through _run_judge, so every judge-shaped key on
    # `reviewed` describes the REVIEWER — a different agent, prompted with one already
    # chosen SQL and its own system prompt. Returning those as the judge's would file the
    # reviewer's mode, tool calls, tokens and transcript under the judge, and since the
    # reviewer always runs with any_truncated=True it would report every rewritten
    # question as a truncated judge. Keep the judge's own record; move the reviewer's
    # into reviewer_debug, where its own name is on it.
    if "judge_debug" in chosen:
        reviewed["reviewer_debug"]["route_debug"] = reviewed.get("judge_debug")
        reviewed["judge_debug"] = chosen["judge_debug"]
    for key in ("candidates", "candidates_debug"):
        # _run_judge only saw the single chosen SQL, so its pool and transcripts would
        # otherwise overwrite the real ones.
        if key in chosen:
            reviewed[key] = chosen[key]
    return reviewed

# Ask a judge that ends with text to submit SQL for execution before falling back.
_JUDGE_SUBMIT_NUDGE = (
    "You have not submitted a final SQL. Your decision ONLY counts once you call "
    "submit_final_sql — a JSON or plain-text decision is NOT "
    "executed and forces a fallback. Call it now with the chosen SQL "
    "(an unchanged candidate's SQL verbatim, or your corrected SQL verified with "
    "run_sql_base)."
)


#: Fraction of the candidate pool that must survive before the judge runs. Below it, the
#: failed seeds are re-run once (see nl2sql_vote). 0.6 = 3-of-5 on the shipped pool.
_CANDIDATE_QUORUM = float(os.environ.get("RUBIKSQL_CANDIDATE_QUORUM", "0.6") or "0.6")


_SQL_STRING_LITERAL = _re.compile(r"'(?:[^']|'')*'")


def _novel_literal_rewrite(final_sql: str, candidate_sqls: list[str]) -> list[str]:
    """String literals the final SQL retypes where it otherwise equals a candidate.

    Retyping can corrupt unusual characters in a source value.
    The guard fires only when the final SQL matches some candidate byte-for-byte once
    string literals are masked — a genuinely rewritten query is never touched.

    Args:
        final_sql: The SQL the judge is about to finalize.
        candidate_sqls: The candidate pool's SQLs.

    Returns:
        Literals present in the final SQL but in no candidate, or ``[]`` when the
        guard does not apply.
    """
    def skeleton(sql: str) -> str:
        masked = _SQL_STRING_LITERAL.sub("'\x00'", sql or "")
        return _re.sub(r"\s+", " ", masked).strip().lower()

    fin_skeleton = skeleton(final_sql)
    if "'\x00'" not in fin_skeleton:
        return []
    pool = [c for c in candidate_sqls if c and c.strip()]
    if not any(skeleton(c) == fin_skeleton for c in pool):
        return []
    pool_literals = {lit for c in pool for lit in _SQL_STRING_LITERAL.findall(c)}
    return [lit for lit in _SQL_STRING_LITERAL.findall(final_sql or "")
            if lit not in pool_literals]


_LITERAL_GUARD_NOTE = (
    "[literal guard] Your final SQL matches a candidate's SQL except for retyped string "
    "literal(s): {novel}. No candidate spells them that way — retyping usually corrupts "
    "unusual characters and changes which business rows match. Copy the literal byte-exact from the candidate, "
    "or verify your spelling exists in the data via search_values, then submit again."
)


def _quorum(pool: int) -> int:
    """Smallest surviving-candidate count that still lets the judge run without a top-up.

    Args:
        pool (int): How many candidates were launched.

    Returns:
        int: ``ceil(pool * _CANDIDATE_QUORUM)``, floored at 1 — a single survivor is always
        enough to produce an answer, so the gate never demands more than the pool can give.
    """
    return max(1, math.ceil(pool * _CANDIDATE_QUORUM))


# ── judge tools ───────────────────────────────────────────────────────────────
# Same tool set for both modes; judge decides whether to use them.

# query_knowledge is UNCONDITIONAL (promoted 07-26, no arm): the exact-filter/enumerate path
# into the knowledge base, the judge's only non-top-k channel (candidate side in nl2sql.py,
# tool registration in server.py — all three must stay in lockstep).
#
# expand_examples is UNCONDITIONAL (adopted 07-26, no arm): get_examples hands the judge a
# menu of id + question + sql_length with the SQL withheld; each id is a session-local E-id.
# The judge —
# unlike a candidate — had no way to expand a menu entry into its actual SQL. It was comparing
# candidate SQL against question text alone while the strongest available evidence sat one call
# away. That is a capability gap, not a hypothesis worth an arm.
#
# Vocabulary is retrieved as supporting context. The judge keeps the original
# business question and can inspect synonym records through query_knowledge.

_JUDGE_TOOLS = frozenset({
    "run_sql",
    "run_sql_base",
    "get_rules",
    "get_examples",
    "get_db_info",
    "get_tab_info",
    "get_col_info",
    "search_columns",
    "search_values",
    "submit_final_sql",
    "save_sql_as_table",
    "list_temp_tables",
    "expand_examples",
    "query_knowledge",
    # Enabled 07-31 with the candidate side by explicit user decision, no arm.
    "query_spec",
})
_REVIEWER_COMMON = """
## Business SQL rules
Use the declared source dialect and exact physical identifiers from schema tools.
The question and applicable business definitions determine the requested metric,
population, output columns, units and time interval. Database rules take precedence
over global defaults for that database. Examples and synonyms support interpretation.
Check join cardinality and aggregation grain: preserve repeated business events,
deduplicate entity keys when the requested count requires it, and preserve optional
entities when the requested population includes them. COUNT(DISTINCT) is a semantic
choice, not a preference based on query length.
Respect requested ordering, ties and duplicate rows. Use real division for ratios,
the specified denominator, explicit NULL behavior, and percentage scaling only when
the metric is a percentage. Empty results can be correct; do not weaken stated filters
to manufacture rows. A result preview may be truncated and cannot prove total counts
or equality of complete results. Use targeted aggregate probes when needed.
Native SQL tools perform execution. Only submit_final_sql finalizes the answer.
"""

_JUDGE_SYSTEM = """You adjudicate candidate SQL queries for one business question.
Read every candidate and its executed result. Candidate agreement is evidence to
investigate, not proof of correctness. Identify the semantic reason for differences:
output shape, grain, joins, filters, dates, units, NULLs, duplicates or ordering.
Retrieve business rules and inspect the relevant schema, profiles and stored values
when evidence is missing. You may use get_rules, get_examples and expand_examples,
get_db_info/get_tab_info/get_col_info, search_columns/search_values, query_knowledge
and query_spec. Use only capabilities exposed by this runtime.
Choose the query best supported by the business question and evidence. Correct a
confirmed shared defect even when all candidates agree. Verify the final query against
base tables and call submit_final_sql, including when accepting a candidate unchanged.
Never transcribe result rows or invent data. Report unresolved execution failures.
""" + _REVIEWER_COMMON + "\n" + SQL_RESULTS_NOTE


def _parse_json(content: str) -> dict:
    text = _re.sub(r"<think>.*?</think>", "", content, flags=_re.DOTALL).strip()
    for pattern in [r"```(?:json)?\s*(\{.*?\})\s*```", r"\{.*\}"]:
        m = _re.search(pattern, text, _re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1) if "```" in pattern else m.group(0))
            except json.JSONDecodeError:
                pass
    return {}


def _extract_judge_sql(content: str, candidates: list[dict]) -> tuple[str, str]:
    """B2: recover the judge's chosen SQL when it answered in text instead of calling
    submit_final_sql. Tries, in order of reliability:
      1. JSON {"sql": ...}                     — the documented decision format
      2. a ```sql … ``` fenced block            — judge wrote/corrected SQL inline
      3. "accept/choose/use candidate N"        — judge pointed at a candidate (the
         main lazy form: 'all candidates identical, accept candidate 2'); 1-indexed,
         maps to candidates[N-1] (matching the 'Candidate N' numbering in user_msg)
    Returns (sql, source). Empty sql ('', '') means nothing extractable → Case 3.
    Explicit SQL wins over a candidate pointer: if the judge wrote SQL, that exact
    SQL is its intent; the pointer is only used when no SQL text is present."""
    # 1. JSON sql
    parsed = _parse_json(content)
    if parsed.get("sql"):
        return parsed["sql"], "json"
    # 2. exactly one fenced SQL block — variable-length backtick/tilde fences,
    # matching exactly. Multiple blocks are an ambiguous comparison, not a final
    # answer; in that case only an explicit candidate pointer below may recover.
    fenced: list[tuple[int, str]] = []
    for pattern in (
        (
            r"^(?P<fence>`{3,}|~{3,})sql[ \t]*\r?\n"
            r"(?P<body>.*?)(?:\r?\n)(?P=fence)[ \t]*$"
        ),
        (
            r"^(?P<fence>`{3,}|~{3,})[ \t]*\r?\n"
            r"(?P<body>[ \t]*(?:SELECT|WITH)\b.*?)(?:\r?\n)"
            r"(?P=fence)[ \t]*$"
        ),
    ):
        fenced.extend(
            (match.start(), match.group("body").strip())
            for match in _re.finditer(
                pattern,
                content,
                _re.I | _re.MULTILINE | _re.DOTALL,
            )
            if match.group("body").strip()
        )
    if len(fenced) == 1:
        return fenced[0][1], "fenced"
    # 3. explicit acceptance of a numbered candidate
    m = _re.search(
        r"(?:accept|choose|select|pick|use|go with|best(?:\s+(?:one|candidate))?\s+is|"
        r"correct(?:\s+(?:one|candidate))?\s+is)\D{0,20}?candidate\s*#?\s*(\d+)",
        content, _re.I)
    if m:
        idx = int(m.group(1)) - 1
        if 0 <= idx < len(candidates):
            c = candidates[idx]
            if not c.get("error") and c.get("sql"):
                return c["sql"], f"candidate_{idx + 1}"
    return "", ""


async def _run_judge(
    candidates:    list[dict],
    user_msg:      str,
    db_id:         str,
    session:       ClientSession,
    judge_model:   str,
    judge_seed:    int,
    verbose:       bool,
    any_truncated: bool,
    judge_provider: str = "deepseek",
    question:      str = "",
    preinjected_titles: set[str] | None = None,
    preinjected_ids: set[str] | None = None,
    preinjected_session_id: str | None = None,
    system:        str | None = None,
    active_tools:  frozenset[str] = _JUDGE_TOOLS,
    runtime_tools: list[object] | None = None,
) -> dict:
    """Unified judge loop under ONE system prompt (_JUDGE_SYSTEM).

    The judge explores with run_sql, then finalizes via submit_final_sql — an unchanged
    candidate's SQL directly, or its own SQL after run_sql verification. The submit
    execution result is the returned answer (never the model's transcribed rows). Loop
    ends on successful submit; a bare 'stop' with JSON is a non-compliant fallback that
    re-executes the chosen SQL. ``any_truncated`` records whether any candidate preview
    was cut (a rendering fact the prompt teaches via the "truncation" JSON marker); it
    only labels telemetry (judge_debug.mode, logs) and no longer selects a prompt.
    """
    # The judge is its own agent run: fresh session_id (its own server-side session file for
    # any intermediates IT saves). Candidate final SQLs are already self-contained base-table
    # SQL, so the judge re-executes them with no intermediates. The session file is dropped by
    # the caller (_vote_async) after this returns.
    _SESSION_ID.set(preinjected_session_id or uuid.uuid4().hex)
    _QUESTION_HINTS.set(question_hints(question))
    _start_model_result_pages(db_id, _MODEL_RESULT_VERSION.get())

    if runtime_tools is None:
        all_tools, effective_capabilities = await _judge_runtime_tools(
            session,
            active_tools,
        )
    else:
        all_tools = list(runtime_tools)
        _register_tool_props(all_tools)
        effective_capabilities = frozenset(
            tool.name for tool in all_tools if tool.name in active_tools
        )
    # sql_native_v2: SQL tools are model-visible native tools again, judge side included —
    # the 7/27-era judge ran SQL natively, and the text era measured a 15.2% turn
    # rejection rate on this seat.
    all_tools = [t for t in all_tools if t.name != "read_tool_result"] + [_result_reader_tool()]
    _register_tool_props(all_tools)
    effective_capabilities = effective_capabilities | {"read_tool_result"}
    native_tool_names = effective_capabilities
    tools = [
        {"type": "function", "function": {
            "name": t.name,
            "description": t.description or "",
            "parameters": _strip_db_id(tool_input_schema(t)),
        }}
        for t in all_tools if t.name in native_tool_names
    ]
    system = system or _JUDGE_SYSTEM
    rule_triggers = _RuleTriggerState(session, db_id)
    if preinjected_titles:
        # The baseline rules already sit in user_msg verbatim; mark them served so the
        # runtime hook and model-requested get_rules return only NEW rules.
        rule_triggers.triggered_titles.update(preinjected_titles)
    if preinjected_ids:
        # Same knowledge session now — id-level exclusion works too (belt over titles).
        rule_triggers.triggered_ids.update(preinjected_ids)
    user_msg += await rule_triggers.match(question)
    messages = [
        {"role": "system", "content": system},
        {"role": "user",   "content": user_msg},
    ]
    _log(
        verbose,
        "说明：带此前缀的行以及 ▶/◀ 箭头都是额外显示，真实模型上下文中没有；"
        "箭头后的正文或结构化字段才是模型实际收发的内容。",
    )
    _log(verbose, f"judge system ({len(system)} chars)")
    _trace(verbose, "▶", system)
    _log(verbose, f"judge user ({len(user_msg)} chars)")
    _trace(verbose, "▶", user_msg)

    last_submit_result = None
    last_submit_sql    = None
    last_content       = ""
    last_reasoning     = ""
    turn               = 0
    nudges             = 0   # B1: count of submit nudges issued
    literal_guard_warned = False   # retyped-literal bounce fires at most once per vote
    terminal_salvage_allowed = False
    judge_tool_calls: list[dict] = []
    sql_actions: list[dict] = []
    protocol_events: list[dict] = []
    judge_usage: dict = {}
    degraded_retrieval = False   # this judge run consumed a FAILED get_rules result
    _j_start = time.monotonic()

    async def _dispatch_judge_tool(
        tool_name: str,
        inputs: dict,
        *,
        source: str,
    ) -> object:
        """Run one accepted judge capability through the complete hook pipeline."""
        nonlocal degraded_retrieval
        if tool_name not in effective_capabilities:
            return {"error": f"{tool_name} is not enabled for this judge runtime"}
        normalized = _normalize_tool_args(tool_name, inputs)
        tool_result = await _call_mcp(
            session, tool_name, normalized, db_id,
        )
        if tool_name == "get_rules":
            tool_result = rule_triggers.without_triggered(tool_result)
            rule_triggers.mark_served(tool_result)
            if degraded_rules_result(tool_result):
                degraded_retrieval = True
        if source == "native_tool":
            judge_tool_calls.append({
                "name": tool_name,
                "args": normalized,
                "source": source,
                "audit_status": (
                    tool_result.get("audit_status")
                    if isinstance(tool_result, dict)
                    else None
                ),
                "error": _tool_result_error(tool_result),
            })
        return tool_result

    with nullcontext(build_llm(
        judge_provider,
        judge_model,
        role="judge",
        seed=None if judge_provider == "claude" else judge_seed,
    )) as llm:
        while True:
            turn += 1
            if turn > _JUDGE_MAX_TURNS:
                print(
                    f"{_LOG_META_PREFIX} [judge] turn cap ({_JUDGE_MAX_TURNS}) reached "
                    "without a submit — falling through to the fallback path.",
                    file=sys.stderr,
                    flush=True,
                )
                break
            _log(verbose, "─" * 60)
            _log(verbose, f"[Judge Turn {turn}] → {judge_model}")

            response = await achat_turn(llm, messages, tools=tools)
            merge_usage(judge_usage, response.usage)
            messages.append(response.message)

            last_reasoning = response.think
            last_content   = response.text
            native_calls   = list(response.tool_calls)
            terminal_salvage_allowed = False
            if last_content:
                _trace(verbose, "◀", last_content)
            for tc in response.tool_calls:
                function = tc.get("function") or {}
                _trace_tool_call(
                    verbose,
                    str(function.get("name") or ""),
                    str(function.get("arguments") or "{}"),
                )

            # Native transport: the assistant text is pure prose (SQL rides tool calls),
            # so the rule-trigger matcher reads it directly.
            triggered_block = await rule_triggers.match(last_content or "")

            if not native_calls:
                protocol_events.append({
                    "turn": turn,
                    "status": "no_action",
                    "native_tools": [],
                })
                # B1: stopped without submitting → nudge it to submit before we fall
                # through to text-extraction (Case 2) / blind fallback (Case 3).
                if last_submit_result is None and nudges < _JUDGE_MAX_NUDGES:
                    nudges += 1
                    nudge_content = _JUDGE_SUBMIT_NUDGE + triggered_block
                    messages.append({
                        "role": "user",
                        "content": nudge_content,
                    })
                    _trace(verbose, "▶", nudge_content)
                    continue
                terminal_salvage_allowed = True
                break

            if native_calls:
                ran_sql = False
                for tc in native_calls:
                    function = tc.get("function") or {}
                    raw_name = str(function.get("name") or "")
                    inputs = _parse_tool_args(
                        raw_name,
                        str(function.get("arguments") or "{}"),
                    )
                    tool_name = _normalize_tool_name(
                        raw_name,
                        native_tool_names,
                    )
                    call_id = str(tc.get("id") or "")
                    if last_submit_result is not None:
                        # The submit already finalized this turn; later calls stay
                        # unexecuted but every tool_call still gets a reply so the
                        # transcript honors the provider contract.
                        messages.append({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": "final SQL already accepted this turn; "
                                       "call not executed",
                        })
                        continue
                    if tool_name not in SQL_ACTIONS:
                        tool_result = await _dispatch_judge_tool(
                            tool_name,
                            inputs,
                            source="native_tool",
                        )
                        content = _tool_result_content(
                            verbose, tool_name, tool_result, inputs,
                        )
                        messages.append({
                            "role":         "tool",
                            "tool_call_id": call_id,
                            "content":      content,
                        })
                        continue
                    # SQL action semantics — text-era logic verbatim, only the envelope
                    # moved (a role:"tool" reply instead of a user message).
                    ran_sql = True
                    tool_result = await _dispatch_judge_tool(
                        tool_name,
                        inputs,
                        source="sql_action",
                    )
                    if (
                        tool_name == "submit_final_sql"
                        and isinstance(tool_result, dict)
                        and "error" not in tool_result
                    ):
                        # _final_sql is exactly what submit executed. Keep it out of the
                        # model-facing result body while retaining it as the final answer.
                        submitted = (
                            tool_result.pop("_final_sql", inputs.get("sql", ""))
                            or ""
                        )
                        novel = ([] if literal_guard_warned else _novel_literal_rewrite(
                            submitted, [c.get("sql") or "" for c in candidates]))
                        if novel:
                            # Bounce ONCE: the model may genuinely have verified its
                            # spelling via search_values, so a warned resubmit — even
                            # unchanged — is accepted.
                            literal_guard_warned = True
                            sql_actions.append({
                                "turn": turn,
                                "name": tool_name,
                                "sql": str(inputs.get("sql") or ""),
                                "status": "literal_guard",
                                "error": None,
                            })
                            note = _LITERAL_GUARD_NOTE.format(novel=", ".join(novel))
                            messages.append({
                                "role": "tool",
                                "tool_call_id": call_id,
                                "content": note,
                            })
                            _trace(verbose, "▶", note)
                            continue
                        if submitted.strip():
                            last_submit_sql = submitted
                            last_submit_result = tool_result
                    action_error = (
                        tool_result.get("error")
                        if isinstance(tool_result, dict)
                        else None
                    )
                    sql_actions.append({
                        "turn": turn,
                        "name": tool_name,
                        "sql": str(inputs.get("sql") or ""),
                        "status": "error" if action_error else "ok",
                        "error": action_error,
                    })
                    content = model_tool_content(
                        tool_name,
                        tool_result,
                        inputs,
                        max_rows=_JUDGE_MAX_ROWS,
                    )
                    content = _bound_model_result(tool_name, content, tool_result)
                    _log(verbose, f"result: {tool_name} ({len(content)} chars)")
                    _trace(verbose, "▶", content)
                    messages.append({
                        "role":         "tool",
                        "tool_call_id": call_id,
                        "content":      content,
                    })
                protocol_events.append({
                    "turn": turn,
                    "status": "ok" if ran_sql else "native",
                    "native_tools": [
                        str((tc.get("function") or {}).get("name") or "")
                        for tc in native_calls
                    ],
                })
                if last_submit_result is not None:
                    # Accepted submission ends the run — a hook block appended now would
                    # sit unread in the transcript (and once did, right after the final
                    # submit result). Matching already happened; delivery is what stops.
                    break
                if triggered_block:
                    messages.append({"role": "user", "content": triggered_block})
                    _trace(verbose, "▶", triggered_block)
                continue

    # ── build result ──────────────────────────────────────────────────────────
    route_debug = {
        "provider": judge_provider,
        "system_hash": hashlib.sha256(system.encode()).hexdigest()[:16],
        "model_protocol": MODEL_PROTOCOL,
        "transport_protocol": TRANSPORT_PROTOCOL,
        "effective_capabilities": sorted(effective_capabilities),
        "sql_timeout_sec": os.environ.get("RUBIKSQL_SQL_TIMEOUT_SEC", "1200"),
        "audit_timeout_sec": os.environ.get("RUBIKSQL_GRAIN_AUDIT_TIMEOUT_SEC", "30"),
        "tool_calls": judge_tool_calls,
        "sql_actions": sql_actions,
        "protocol_events": protocol_events,
        "usage": judge_usage,
        # LLM-phase wall time only: Case 2/3 re-execution below is not included.
        "duration_sec": round(time.monotonic() - _j_start, 3),
        # Preserve a failed knowledge retrieval in the business result status.
        **({"degraded_retrieval": True} if degraded_retrieval else {}),
    }
    candidates_summary = [
        {"sql": c.get("sql"), "row_count": c.get("row_count", len(c.get("rows", []))),
         "error": c.get("error")}
        for c in candidates
    ]
    # debug trace: the candidate's full telemetry, stored in result JSON only,
    # never shown to the judge so it doesn't pollute the judge's context.
    candidates_debug = [
        {"sql": c.get("sql"), "tool_calls": c.get("tool_calls"), "messages": c.get("messages"),
         "sql_actions": c.get("sql_actions"), "protocol_events": c.get("protocol_events"),
         "usage": c.get("usage"), "duration_sec": c.get("duration_sec"),
         "route_debug": c.get("route_debug")}
        for c in candidates
    ]

    # Case 1: judge called submit_final_sql successfully
    if last_submit_result is not None:
        rows = last_submit_result.get("rows", [])
        result = {
            **last_submit_result,
            "sql":        last_submit_sql or "",
            "rows":       rows,
            "columns":    last_submit_result.get("columns")
                          or (list(rows[0].keys())
                              if rows and isinstance(rows[0], dict) else []),
            "row_count":  last_submit_result.get("row_count", len(rows)),
            "final":      True,
            "reasoning":  last_reasoning or last_content or "judge submitted SQL",
            "candidates": candidates_summary,
            "candidates_debug": candidates_debug,
            "judge_debug": {
                **route_debug,
                "model":             judge_model,
                "mode":              "truncated" if any_truncated else "complete_submit",
                "reasoning_content": last_reasoning,
                "raw_content":       last_content,
                "user_msg":          user_msg,
            },
        }
        return result

    # Case 2: judge ended with text instead of submitting (B1 nudge already exhausted).
    # B2: recover its chosen SQL from the text — JSON {"sql"}, a ```sql block, or an
    # explicit "accept candidate N" pointer — and re-execute it. Never return the model's
    # transcribed rows (they can carry copied-result errors); returned rows always come
    # from execution. Applies in BOTH modes (extraction beats Case 3's blind fallback). If
    # nothing is extractable or it fails to execute, fall through to Case 3.
    if terminal_salvage_allowed and last_content:
        parsed = _parse_json(last_content)
        psql, psrc = _extract_judge_sql(last_content, candidates)
        if psql:
            # Terminal recovery is deliberately broader than the interactive protocol:
            # JSON, an untagged fence, or a candidate pointer can be recovered only after
            # nudges are exhausted. Execution still uses the exact same hook pipeline as a
            # validated text action, so route gates cannot be bypassed — but a gate that
            # RAISES (the grain gate after its per-reason correction budget) must degrade
            # to the recorded-rejection path and let Case 3 run, not error the whole vote.
            try:
                rerun = await _dispatch_judge_tool(
                    "submit_final_sql",
                    {"sql": psql},
                    source=f"terminal_{psrc}",
                )
            except RuntimeError as exc:
                rerun = {"error": str(exc)}
            recovery_error = (
                rerun.get("error")
                if isinstance(rerun, dict)
                else None
            )
            sql_actions.append({
                "turn": turn,
                "name": "submit_final_sql",
                "sql": psql,
                "source": f"terminal_{psrc}",
                "status": "error" if recovery_error else "ok",
                "error": recovery_error,
            })
            if isinstance(rerun, dict) and "error" not in rerun:
                final_sql = rerun.pop("_final_sql", psql)
                rows = rerun.get("rows", [])
                if rows and not isinstance(rows[0], dict):
                    rows = [dict(enumerate(r)) if isinstance(r, (list, tuple)) else {"value": r} for r in rows]
                result = {
                    **rerun,
                    "sql":        final_sql,
                    "rows":       rows,
                    "columns":    rerun.get("columns")
                                  or (list(rows[0].keys())
                                      if rows and isinstance(rows[0], dict) else []),
                    "row_count":  rerun.get("row_count", len(rows)),
                    "final":      True,
                    "reasoning":  (parsed.get("reasoning", "") if parsed else "") or last_reasoning,
                    "candidates": candidates_summary,
                    "candidates_debug": candidates_debug,
                    "judge_debug": {
                        **route_debug,
                        "model":             judge_model,
                        "mode":              f"reexec_{psrc}",
                        "reasoning_content": last_reasoning,
                        "raw_content":       last_content,
                        "user_msg":          user_msg,
                    },
                }
                return result
        # no usable SQL, or it failed to execute → fall through to Case 3 (first non-failed candidate)

    # Case 3: fallback — no usable judge result (no submit, and Case 2's SQL was missing
    # or failed). Re-execute the first non-failed candidate's SQL; this fallback
    # is positional, not a quality ranking. Missing SQL or failed execution returns
    # a non-final error with no business rows, never an old candidate result.
    print(
        f"{_LOG_META_PREFIX} [judge] no usable judge result — falling back to the "
        "first non-failed candidate.",
        file=sys.stderr,
        flush=True,
    )
    _log(verbose, "[judge] No usable result — falling back to first non-failed candidate")
    usable = [c for c in candidates if not c.get("error")]
    fallback = usable[0] if usable else candidates[0]
    fallback_sql = fallback.get("sql", "")

    if fallback_sql:
        # Same containment as terminal salvage: a raising route gate downgrades to the
        # rows-fallback below instead of losing the question.
        try:
            rerun = await _dispatch_judge_tool(
                "submit_final_sql",
                {"sql": fallback_sql},
                source="fallback_candidate",
            )
        except RuntimeError as exc:
            rerun = {"error": str(exc)}
        fallback_error = (
            rerun.get("error")
            if isinstance(rerun, dict)
            else "fallback submission returned a non-dict result"
        )
        sql_actions.append({
            "turn": turn,
            "name": "submit_final_sql",
            "sql": fallback_sql,
            "source": "fallback_candidate",
            "status": "error" if fallback_error else "ok",
            "error": fallback_error,
        })
        if isinstance(rerun, dict) and "error" not in rerun:
            final_sql = rerun.pop("_final_sql", fallback_sql)
            rows = rerun.get("rows", [])
            if rows and not isinstance(rows[0], dict):
                rows = [dict(enumerate(r)) if isinstance(r, (list, tuple)) else {"value": r} for r in rows]
            return {
                **rerun,
                "sql":        final_sql,
                "rows":       rows,
                "columns":    rerun.get("columns")
                              or (list(rows[0].keys())
                                  if rows and isinstance(rows[0], dict) else []),
                "row_count":  rerun.get("row_count", len(rows)),
                "final":      True,
                "reasoning":  "judge_fallback: re-executed first non-failed candidate SQL",
                "candidates": candidates_summary,
                "candidates_debug": candidates_debug,
                "judge_debug": {
                    **route_debug,
                    # keep the judge's actual output even on fallback — without it the
                    # WHY (no submit + no extractable SQL) can't be diagnosed post-hoc
                    "model":             judge_model,
                    "mode":              "fallback_rerun",
                    "reasoning_content": last_reasoning,
                    "raw_content":       last_content,
                    "user_msg":          user_msg,
                },
            }

    return {
        "sql":        fallback_sql,
        "rows":       [],
        "columns":    [],
        "row_count":  0,
        "final":      False,
        "error":      "FINAL_SQL_VERIFICATION_FAILED at JUDGE_FALLBACK",
        "reasoning":  "judge_fallback: final SQL could not be verified by fresh execution",
        "candidates": candidates_summary,
        "candidates_debug": candidates_debug,
        "judge_debug": {
            **route_debug,
            "model":             judge_model,
            "mode":              "fallback",
            "reasoning_content": last_reasoning,
            "raw_content":       last_content,
            "user_msg":          user_msg,
        },
    }


async def _vote_async(
    question:       str,
    db_id:          str,
    n:              int,
    provider:       str,
    model:          str,
    judge_model:    str,
    judge_seed:     int,
    verbose:        bool,
    disabled_tools: set[str] | None,
    session:        ClientSession,
    judge_provider: str = "deepseek",
    sub_agents:     list[tuple[str, str] | tuple[str, str, dict]] | None = None,
) -> dict:
    """Pin one whole business question, including every candidate and judge."""
    if "RUBIKSQL_PUBLICATION_CONFIG" not in os.environ:
        return await _vote_in_session(
            question, db_id, n, provider, model, judge_model, judge_seed,
            verbose, disabled_tools, session, judge_provider, sub_agents,
        )
    from .knowledge_gateway import online_question

    async with online_question(session, db_id) as scoped_session:
        return await _vote_in_session(
            question, db_id, n, provider, model, judge_model, judge_seed,
            verbose, disabled_tools, scoped_session, judge_provider, sub_agents,
        )


async def _vote_in_session(
    question: str,
    db_id: str,
    n: int,
    provider: str,
    model: str,
    judge_model: str,
    judge_seed: int,
    verbose: bool,
    disabled_tools: set[str] | None,
    session: ClientSession,
    judge_provider: str = "deepseek",
    sub_agents: list[tuple[str, str] | tuple[str, str, dict]] | None = None,
) -> dict:
    """Single-session vote: sub-agents + judge share one MCP session.

    session is a shared, already-initialised ClientSession owned by _SharedSession.
    Multiple concurrent calls to _vote_async safely share the same session.
    sub_agents: optional list of (provider, model) pairs — overrides n/provider/model.
    """
    initial_fingerprint = _db_knowledge_fingerprint(db_id)
    _MODEL_RESULT_VERSION.set(initial_fingerprint)
    judge_tools = _JUDGE_TOOLS

    # ── step 1: N sub-agents in parallel ─────────────────────────────
    # In mixed mode, n is overridden by len(sub_agents).
    n = len(sub_agents) if sub_agents else n

    # Each candidate/judge run owns a per-run server-side session file (its intermediate
    # tables), set up + torn down inside _run_with_session / _run_judge — nothing to clean
    # up here.
    if sub_agents:
        # Each distinct route gets its own seed counter. This lets an old/new 3+3 mix
        # reuse seeds 1–3 from both pure arms instead of assigning 1–6 by provider.
        _pcounts: dict[tuple, int] = {}
        _seeds: list[int] = []
        for _spec in sub_agents:   # (provider, model) legacy pair OR HET1 (provider, model, opts)
            _opts = _spec[2] if len(_spec) > 2 else {}
            _route = (_spec[0], _spec[1], json.dumps(_opts, sort_keys=True))
            _pcounts[_route] = _pcounts.get(_route, 0) + 1
            _seeds.append(_pcounts[_route])
        candidates = await _gather_mixed_in_session(
            question, db_id, sub_agents, verbose, session,
            seeds=_seeds,
            disabled_tools=disabled_tools,
        )
    else:
        candidates = await _gather_in_session(
            [question] * n, db_id, provider, model, verbose, session,
            seeds=list(range(1, n + 1)),
            disabled_tools=disabled_tools,
        )

    valid = [c for c in candidates if not c.get("error")]
    _log(verbose, f"[vote] {len(valid)}/{len(candidates)} candidates succeeded")

    # Retry only failed candidates, once, when too few survived for adjudication.
    # Successful candidates remain in this request's in-memory pool.
    if candidates and len(valid) < _quorum(len(candidates)):
        failed_ix = [i for i, c in enumerate(candidates) if c.get("error")]
        _log(verbose, f"[vote] pool under quorum ({len(valid)}/{len(candidates)}) — "
                      f"re-running seeds {failed_ix}")
        print(
            f"{_LOG_META_PREFIX} [candidate-quorum] "
            f"{len(valid)}/{len(candidates)} succeeded — retrying "
            f"{len(failed_ix)} failed candidate(s) once",
            flush=True,
        )
        try:
            if sub_agents:
                retry = await _gather_mixed_in_session(
                    question, db_id, [sub_agents[i] for i in failed_ix], verbose, session,
                    seeds=[_seeds[i] for i in failed_ix],
                    disabled_tools=disabled_tools,
                )
            else:
                retry = await _gather_in_session(
                    [question] * len(failed_ix), db_id, provider, model, verbose, session,
                    seeds=[i + 1 for i in failed_ix],
                    disabled_tools=disabled_tools,
                )
            for slot, fresh in zip(failed_ix, retry):
                if not fresh.get("error"):
                    candidates[slot] = fresh
        except Exception as exc:                       # noqa: BLE001 — a failed top-up must not
            print(
                f"{_LOG_META_PREFIX} [candidate-quorum] retry failed "
                f"({type(exc).__name__}) — continuing with {len(valid)} candidate(s)",
                flush=True,
            )
        valid = [c for c in candidates if not c.get("error")]
        _log(verbose, f"[vote] after top-up: {len(valid)}/{len(candidates)}")

    if not valid:
        errors = "; ".join(c.get("error", "unknown") for c in candidates[:2])
        raise RuntimeError(f"All {len(candidates)} candidates failed: {errors}")

    # ── step 2: build judge input ─────────────────────────────────────
    # E2 聚类信号,转正为默认行为(07-24,用户裁定,无开关):候选按执行结果签名分簇,
    # 判官头部标注 result-group 与簇大小。误选题 52-55% 的正解藏在少数簇——把隐藏结构
    # 变成可见信息;措辞为情报而非指令(净 +3~5,对照=噪声,从众化未观测)。
    _cluster_note = {}
    _by_sig: dict = {}
    for i, c in enumerate(candidates, 1):
        if not c.get("error"):
            signature = _result_sig(c)
            if signature is not None:
                _by_sig.setdefault(signature, []).append(i)
    _groups = sorted(_by_sig.values(), key=lambda g: (-len(g), g[0]))
    for gi, g in enumerate(_groups):
        label = chr(ord("A") + gi)
        for i in g:
            _cluster_note[i] = (f" [result-group {label}: {len(g)} candidate(s) "
                                f"return this exact result]" if len(g) > 1 else
                                f" [result-group {label}: unique result]")

    parts = []
    any_truncated = False
    for i, c in enumerate(candidates, 1):
        if c.get("error"):
            parts.append(f"Candidate {i}: FAILED — {c['error']}")
        else:
            rows   = c.get("rows", [])
            n_rows = c.get("row_count", len(rows))
            preview = model_tool_content("submit_final_sql", c, max_rows=_JUDGE_MAX_ROWS)
            truncated = len(rows) > _JUDGE_MAX_ROWS or _result_is_partial(c)
            any_truncated = any_truncated or truncated
            parts.append(
                f"Candidate {i}:{_cluster_note.get(i, ' [bounded preview; full-result equality unknown]')}\n"
                f"SQL:\n{fenced_sql(c.get('sql', ''))}\n"
                f"Result ({n_rows} rows):\n{preview}"
            )

    # Fetch relevant business rules and inject into judge context
    rules_text = ""
    injected_rule_titles: set[str] = set()
    injected_rule_ids: set[str] = set()
    baseline_session_handoff = False
    # Both judge system prompts assert "The top-15 baseline rules for this question are already
    # injected ABOVE in full", so a failure here tells the judge rules exist that do not. Stay
    # non-fatal (rules are optional) but never silent. Key the alarm on the error-dict shape,
    # not on emptiness — a database can legitimately retrieve zero rules.
    # The error text is also kept for the row (judge_debug.baseline_rules_error): this is a
    # get_rules the harness makes on the judge's behalf, so its failure must be able to set
    # the business ``degraded_retrieval`` flag like any get_rules the model calls itself.
    baseline_rules_error = None
    baseline_degraded = False
    baseline_session_id = uuid.uuid4().hex
    try:
        # This retrieval runs in the knowledge session the judge itself will inherit
        # (baseline_session_id is handed to _run_judge on success), so the [R01..R15]
        # ids rendered below stay REAL, referable ids for the whole judge run — later
        # get_rules/hook retrievals continue the same numbering instead of colliding.
        rules_result = await _raw_call(
            session,
            "get_rules",
            # 15 (user ruling 08-06: 20 diluted; rule-stack dilution is a measured
            # failure family). Both judge prompts promise "The top-15 baseline rules ...
            # injected ABOVE in full" and the number here must keep that promise true.
            #
            # It was not always true. This comment used to claim the call "has always put 20
            # rules in front of the judge" on the theory that the old ``k`` meant per-branch
            # width and returned ``2 * k``; the traces say otherwise — the 7/27 run delivered
            # exactly 15 rules to the judge in all 1480 of its judged questions, against a
            # prompt that told the model it had 20. Today's runs deliver 20 in all of them.
            # So the promise was false before the k-semantics fix and is true after it, which
            # is the opposite of what the old note asserted.
            {"question": question, "k": 15, "session_id": baseline_session_id},
            db_id,
        )
        baseline_degraded = degraded_rules_result(rules_result)
        if isinstance(rules_result, list) and rules_result:
            if isinstance(rules_result[0], dict) and "error" in rules_result[0]:
                baseline_rules_error = rules_result[0]["error"]
                print(
                    f"{_LOG_META_PREFIX} [judge] rule injection FAILED for db={db_id!r} "
                    f"({rules_result[0]['error']}) — judging without business rules while "
                    "the prompt states they were injected.",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                rules_text = "\n\n" + render_rules(
                    rules_result,
                    heading="Relevant business rules for this database",
                    explain_scope_conflict=True,
                    include_ids=True,
                    fields=("scope", "desc"),
                )
                baseline_session_handoff = True
                # Cross-session dedup seed: the runtime rule hook and later get_rules
                # calls must not re-serve these 15. Ids are session-local (this was a
                # throwaway session) — titles are the stable identity.
                injected_rule_titles = {
                    str(r.get("title") or "") for r in rules_result
                    if isinstance(r, dict)
                } - {""}
                injected_rule_ids = {
                    str(r.get("virtual_id") or "") for r in rules_result
                    if isinstance(r, dict)
                } - {""}
    except Exception as e:
        print(
            f"{_LOG_META_PREFIX} [judge] rule injection FAILED for db={db_id!r} "
            f"({type(e).__name__}: {e}) — judging without business rules while the "
            "prompt states they were injected.",
            file=sys.stderr,
            flush=True,
        )
    finally:
        if not baseline_session_handoff:
            # Injection failed — nothing references these ids; drop the session.
            try:
                await session.call_tool("close_session", {"session_id": baseline_session_id})
            except Exception:
                pass

    suffix = ("\n\nUse the tools as needed and finish with exactly one "
              "submit_final_sql call carrying the final answer.")
    # The judge needs the vocabulary notes at least as much as the candidates do: its whole job
    # is deciding which candidate read the question right, and "did this one bind `charter
    # schools` to the correct column" is exactly that decision. Same block, same source, same
    # reference-not-instruction wording — one implementation so the two sides cannot drift.
    vocabulary = await _question_vocabulary(session, db_id, question)
    user_msg = (f"Question: {question}{vocabulary}\n\n"
                + "\n\n".join(parts) + rules_text + suffix)

    # _JUDGE_SYSTEM already embeds _JUDGE_COMMON. The effective runtime action
    # suffix is added only after list_tools(), immediately before cache lookup.
    _judge_system_base = _source_system_prefix(db_id) + _JUDGE_SYSTEM
    # ── step 3: judge — one run (same session, retry once on ANY dead-session error).
    # The session lives in a mutable cell because that retry REBUILDS it: the reviewer
    # which runs afterwards must start from the REBUILT session, and re-reading the stale
    # `session` param would evict the healthy replacement.
    _cur_session = {"s": session}

    async def _judge_once(judge_session, seed_k: int) -> dict:
        runtime_tools, effective_capabilities = await _judge_runtime_tools(
            judge_session,
            judge_tools,
        )
        judge_system = _with_audit_sql_action_prompt(
            _judge_system_base,
            effective_capabilities,
        )
        _log(
            verbose,
            f"\n[judge] mode={'agentic-truncated' if any_truncated else 'agentic-complete'} "
            f"— {judge_model} seed={seed_k} — {len(user_msg)} chars",
        )
        return await _run_judge(
            candidates,
            user_msg,
            db_id,
            judge_session,
            judge_model,
            seed_k,
            verbose,
            any_truncated=any_truncated,
            judge_provider=judge_provider,
            question=question,
            preinjected_titles=injected_rule_titles,
            preinjected_ids=injected_rule_ids,
            preinjected_session_id=(baseline_session_id if baseline_session_handoff else None),
            system=judge_system,
            active_tools=effective_capabilities,
            runtime_tools=runtime_tools,
        )

    async def _one_judge(seed_k: int) -> dict:
        judge_session = _cur_session["s"]
        try:
            try:
                return await _judge_once(judge_session, seed_k)
            except _DEAD_SESSION_EXCS:
                if "RUBIKSQL_PUBLICATION_CONFIG" in os.environ:
                    # An online retry must restart the whole pinned question.
                    # Never replace only the judge's transport/generation.
                    raise
                _log(verbose, "\n[judge] MCP session died — evicting and retrying with fresh session")
                _evict_shared_session(db_id)
                judge_session = _get_shared_session(db_id).session
                _cur_session["s"] = judge_session
                return await _judge_once(judge_session, seed_k)
        finally:
            sid = _SESSION_ID.get()   # the session_id _run_judge set in this (shared) task context
            if sid:
                try:
                    await judge_session.call_tool("close_session", {"session_id": sid})
                except Exception:
                    pass

    async def _maybe_review(chosen):
        if not (_REVIEWER and isinstance(chosen, dict) and (chosen.get("sql") or "").strip()):
            return chosen
        if not _review_risk_signal(chosen):
            chosen = dict(chosen)
            chosen["reviewer_debug"] = {"active": False, "changed": False,
                                        "skipped": "no-risk-signal", "v": 1}
            return chosen
        try:
            return await _review_final(chosen, question, db_id, _cur_session["s"], judge_model,
                                       verbose, judge_provider, judge_tools)
        except Exception as exc:   # reviewer must never lose the judge answer
            _log(verbose, f"\n[reviewer] failed ({exc}) — keeping judge answer")
            chosen = dict(chosen)
            chosen["reviewer_debug"] = {"active": True, "changed": False,
                                        "error": str(exc)[:300]}
            return chosen
        finally:
            # _review_final calls _run_judge a SECOND time, which sets a fresh _SESSION_ID —
            # but _one_judge's own finally has already run by now, so without this the
            # reviewer's session file is never dropped (one leftover per reviewed question).
            sid = _SESSION_ID.get()
            if sid:
                try:
                    await _cur_session["s"].call_tool("close_session", {"session_id": sid})
                except Exception:
                    pass

    chosen = await _maybe_review(await _one_judge(judge_seed))
    if not isinstance(chosen, dict):
        if _db_knowledge_fingerprint(db_id) != initial_fingerprint:
            raise RuntimeError(_VERSION_CHANGED_ERROR)
        return chosen
    if baseline_rules_error is not None:
        # Keep this request's initial retrieval failure even if the judge or
        # reviewer subsequently succeeds.
        judge_debug = chosen.get("judge_debug")
        chosen = {**chosen, "judge_debug": {
            **(judge_debug if isinstance(judge_debug, dict) else {}),
            "baseline_rules_error": baseline_rules_error,
        }}
    # Row-level degraded flag: ANY consumer of a FAILED get_rules taints the answer —
    # a candidate (its loop set the flag on its own record), the judge's baseline
    # injection (the harness-made get_rules above), the judge's own tool calls, or the
    # reviewer's (whose judge_debug lives under reviewer_debug.route_debug).
    # The caller decides whether to retry after the backend recovers.
    reviewer_route = (chosen.get("reviewer_debug") or {}).get("route_debug") or {}
    degraded = (
        baseline_degraded
        or any(isinstance(c, dict) and c.get("degraded_retrieval") for c in candidates)
        or bool((chosen.get("judge_debug") or {}).get("degraded_retrieval"))
        or bool(isinstance(reviewer_route, dict)
                and reviewer_route.get("degraded_retrieval"))
    )
    if degraded:
        chosen = {**chosen, "degraded_retrieval": True}
    if _db_knowledge_fingerprint(db_id) != initial_fingerprint:
        raise RuntimeError(_VERSION_CHANGED_ERROR)
    return chosen


# ── public API ────────────────────────────────────────────────────────────────

def _result_is_partial(candidate: dict) -> bool:
    """Return whether execution omitted rows or clipped any returned cell."""
    rows = candidate.get("rows") or []
    return any(candidate.get(key) for key in (
        "truncated", "truncated_cells", "row_limit_reached", "payload_limit_reached",
    )) or candidate.get("row_count", len(rows)) != len(rows)


def _result_sig(candidate: dict) -> tuple[str, ...] | None:
    """Identify a complete returned result, preserving row/column order and duplicates.

    A bounded or cell-truncated preview has no complete-result signature.
    """
    rows = candidate.get("rows") or []
    if _result_is_partial(candidate):
        return None
    rendered, _ = _table_display(
        rows, max_rows=len(rows), columns=candidate.get("columns"),
    )
    return (rendered,)


def nl2sql_vote(
    question:       str,
    db_id:          str,
    n:              int  = 5,
    provider:       str  = "deepseek",
    judge_model:    str  = "deepseek-v4-pro",
    judge_provider: str  = "deepseek",
    judge_seed:     int  = 42,
    verbose:        bool = False,
    disabled_tools: set[str] | None = None,
    sub_agents:     list[tuple[str, str] | tuple[str, str, dict]] | None = None,
    timeout_s:      float | None = None,
    hint:           str | list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Run nl2sql n times in parallel, then judge and synthesise with an agentic model.

    All sub-agents and the judge share ONE MCP session (single server startup).

    The judge runs the agentic submit loop in BOTH modes and always finalises through
    ``submit_final_sql``, so the returned rows are that call's execution result — never the
    judge's transcribed context. The two modes differ only in system prompt and tool set: the
    truncated mode tells the judge that some candidate output was cut and must be re-queried.
    A judge that answers with JSON instead of submitting is the non-compliant path; its SQL is
    recovered and re-executed, and failing that the first non-failed candidate's SQL is.

    Args:
        question:       Natural-language question.
        db_id:          Registered database name.
        n:              Number of nl2sql candidates to generate (default 5). Ignored when
                        sub_agents is provided.
        provider:       Provider for the n candidate calls (default "deepseek"). Ignored
                        when sub_agents is provided.
        judge_model:    Model used for judging/synthesising (default "deepseek-v4-pro").
        judge_provider: Provider for the judge call (default "deepseek").
        judge_seed:     Seed for judge call (default 42).
        verbose:        Mirror complete model-facing payloads with ``▶``/``◀`` and label
                        all display-only diagnostics as absent from model context.
        disabled_tools: Set of optional tool names to hide from the sub-agents.
        sub_agents:     Optional list of ``(provider, model)`` or ``(provider, model, opts)``
                        tuples for mixed-provider ensembles; ``opts`` carries per-candidate
                        overrides such as ``{"t": 0.7}`` for temperature. Overrides n and
                        provider.
        timeout_s:      Wall-clock budget for the whole vote; None means no explicit budget.
        hint:           Optional evidence/preference text, canonically appended to every
                        candidate/judge/retrieval semantic question.

    Returns:
        dict: ``{sql, rows, columns, row_count, final, reasoning, candidates,
        candidates_debug, judge_debug}``, plus ``reviewer_debug`` whenever the reviewer pass
        runs. ``judge_debug.mode`` records which path produced the answer
        (``submit`` / ``reexec_*`` / ``fallback_rerun``).

    Raises:
        ValueError: ``provider`` (or ``sub_agents[0][0]``) or ``judge_provider`` is not a
            registered provider.
    """
    sub_provider = provider if not sub_agents else sub_agents[0][0]
    cfg = _PROVIDERS.get(sub_provider)
    if cfg is None:
        raise ValueError(f"Unknown provider '{sub_provider}'. Choose from: {list(_PROVIDERS)}")

    if judge_provider not in _PROVIDERS:
        raise ValueError(f"Unknown judge_provider '{judge_provider}'. Choose from: {list(_PROVIDERS)}")

    question = question_with_hint(question, hint)
    if verbose:
        if sub_agents:
            desc = ", ".join(
                f"{spec[0]}:{spec[1]}"
                + (":" + ":".join(f"{key}={value}" for key, value in spec[2].items())
                   if len(spec) > 2 and spec[2] else "")
                for spec in sub_agents
            )
            _log(
                verbose,
                f"[vote] Mixed sub-agents [{desc}] for '{question[:60]}' on {db_id}",
            )
        else:
            _log(
                verbose,
                f"[vote] Generating {n} candidates for '{question[:60]}' on {db_id}",
            )

    # Get (or lazily start) the shared MCP session for this db_id.
    # All worker threads reuse the same background loop + MCP process.
    shared = _get_shared_session(db_id)
    # timeout_s → real in-loop cancellation of the whole vote coroutine (candidates + judge):
    # a hung API/MCP read is unwound instead of blocking the caller's thread forever.
    return shared.run(_vote_async(
        question, db_id, n,
        sub_provider, cfg["default_model"],
        judge_model, judge_seed, verbose, disabled_tools,
        session=shared.session,
        judge_provider=judge_provider,
        sub_agents=sub_agents,
    ), timeout=timeout_s)
