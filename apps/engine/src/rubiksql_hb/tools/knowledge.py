"""Knowledge management tools for examples, synonyms, rules, and exact entity reads."""
import json
import re
import sys
import unicodedata
from collections.abc import Mapping
from typing import Any

import heavenbase as hb
from ..query_policy import validate_query_spec

from ..embedding import embed, embed_rule_desc, embed_title, rule_with_example
from ..knowledge_generation import knowledge_read
from ..retrieval import near_max_top_k, search_vectors
from ..rule_failures import record_rule_failure
from ..schema import (
    ColumnEntity, EnumValueEntity, ExampleEntity, RuleEntity, SynonymEntity, TableEntity,
    normalize_rule_scope,
)


def _retrieval_failed(what: str, db_id: str, exc: BaseException) -> list:
    """Report a retrieval failure on stderr and return the empty result the callers expect.

    Rules and examples ARE this system's measured contribution, and every retrieval path
    answers a failure with the same empty list it uses for "nothing matched". A misconfigured
    chroma backend, workspace, or embedding endpoint would therefore run a whole hidden-test
    submission with zero knowledge injected and produce plausible SQL the entire way, with no
    error, no log line, and no diagnostic in the output — on a one-shot run that cannot be
    repeated. The empty return is kept (server.py owns the caller-facing contract); only the
    silence is removed.

    ``get_rules`` no longer uses this return value: a live outage produced 200 of these
    stderr lines while every affected ROW still shipped clean, because the empty list is
    also what a healthy zero-match looks like and nothing downstream could tell the two
    apart. Its except-branch answers with :data:`RULES_RETRIEVAL_FAILED_ERROR` instead, so
    the failure travels in the payload; this helper still owns the stderr report.
    """
    # Backend exceptions can contain arbitrary provider-owned config, including credentials.
    # This cross-process log therefore emits only the stable exception class. Full details stay
    # at the backend/operator boundary; a traceback would repeat the unsafe message at its tail.
    detail = type(exc).__name__
    print(
        f"[knowledge] {what} FAILED for db={db_id!r} — returning zero results; "
        f"the model will answer this question with no retrieved knowledge. {detail}",
        file=sys.stderr,
        flush=True,
    )
    return []


def _stored_rows(ws, entity, db_id: str) -> list[dict[str, Any]]:
    """Use a ready version index for resident knowledge, retaining the HB fallback."""
    where = {"db_id": {"$eq": db_id}}
    reader = getattr(ws, "sidecar_records", None)
    rows = reader(entity, where=where) if callable(reader) else None
    if rows is None:
        rows = ws.query(entity).where(where).execute().rows()
    return rows


#: A rule a product user saved carries ``owner:<key>`` in its tags. Retrieval shows it
#: only to that user (rubik_engine.hb.main_runtime.MainWorkspace) and renders it as the
#: asker's own rule. ``user_scope:all`` marks a rule the user applied to all of their
#: data sources (one copy per source).
OWNER_TAG_PREFIX = "owner:"
ORIGIN_TAG_PREFIX = "origin:"


def rule_origin(tags: Any) -> str:
    """Unknown legacy rows stay unknown until event-backed origin backfill."""
    return next((str(tag)[len(ORIGIN_TAG_PREFIX):] for tag in tags or []
                 if str(tag) in {"origin:auto", "origin:confirmed", "origin:hand"}), "unknown")
USER_SCOPE_ALL_TAG = "user_scope:all"
DESC_TAG_PREFIX = "desc_for:"


def description_target(tags: Any) -> dict[str, Any] | None:
    """Decode the internal stable target of a user's table/column description."""
    targets = [str(tag)[len(DESC_TAG_PREFIX):] for tag in tags or [] if str(tag).startswith(DESC_TAG_PREFIX)]
    if len(targets) != 1:
        return None
    try:
        target = json.loads(targets[0])
    except (ValueError, TypeError):
        return None
    if not isinstance(target, dict) or set(target) != {"kind", "table", "column"}:
        return None
    if target["kind"] not in {"table", "column"} or not isinstance(target["table"], str) or not target["table"]:
        return None
    column = target["column"]
    if (target["kind"] == "table" and column is not None) or (target["kind"] == "column" and (not isinstance(column, str) or not column)):
        return None
    return target


def rule_owner(tags: Any) -> str | None:
    """The owner key of a user-saved rule, or None for a source's own rule."""
    for tag in tags or []:
        text = str(tag)
        if text.startswith(OWNER_TAG_PREFIX):
            return text[len(OWNER_TAG_PREFIX):]
    return None


def personal_rule_identity(row: dict[str, Any], ws=None) -> dict[str, Any]:
    """Retain stored own-rule identity without interpreting its description text."""
    owner = rule_owner(row.get("tags"))
    if not owner:
        return {}
    version = getattr(getattr(ws, "workspace", ws), "id", None)
    origin = rule_origin(row.get("tags"))
    return {"entity_id": row.get("object_id") or row.get("entity_id"), "title": row.get("title"),
            "owner_key": owner, "source_id": row.get("db_id"), "knowledge_version": version,
            "tags": list(row.get("tags") or []), "describes": description_target(row.get("tags")),
            "origin": origin, "source": {"hand": "manual", "confirmed": "chat", "auto": "auto"}.get(origin)}


def _internal_tag(tag: Any) -> bool:
    return str(tag).startswith((OWNER_TAG_PREFIX, DESC_TAG_PREFIX, ORIGIN_TAG_PREFIX, "knowledge_safety:")) or str(tag) == USER_SCOPE_ALL_TAG


#: A backend failure must remain distinguishable from a healthy zero-match result.
#: MCP, model rendering, and business request state share this stable error payload.
RULES_RETRIEVAL_FAILED_ERROR = (
    "get_rules retrieval FAILED (knowledge backend error) — zero rules were returned "
    "because the rule store could not be searched, NOT because no rules matched"
)


def degraded_rules_result(result: object) -> bool:
    """Whether a ``get_rules`` answer is this module's retrieval-failure payload.

    The client-side half of the failure contract: the business client consumes tool results
    across an MCP boundary, so this predicate is how its call sites (candidate loops,
    judge tool dispatch, the judge's baseline rule injection) recognise a degraded
    retrieval and set the per-question ``degraded_retrieval`` state returned to the caller.

    True only for the exact payload the except-branch above emits — never for a
    legitimately empty or small result, and never for other error rows (a server-level
    ``"get_rules failed: …"`` is a caller/session bug, not a knowledge outage), so
    degraded-state keyed on it cannot misfire on healthy zero-matches.

    Args:
        result (object): A decoded ``get_rules`` tool result — usually a list of rule
            rows, but any shape a transport error can produce is accepted.

    Returns:
        bool: True when at least one row carries :data:`RULES_RETRIEVAL_FAILED_ERROR`.
    """
    return isinstance(result, list) and any(
        isinstance(row, dict) and row.get("error") == RULES_RETRIEVAL_FAILED_ERROR
        for row in result
    )

@knowledge_read
def read_examples(
    ws: hb.HeavenBase,
    db_id: str,
    question: str,
    top_k: int = 12,
    menu: bool = False,
) -> list[dict[str, Any]]:
    """
    Retrieve the most relevant historical NL→SQL examples for a question.
    Uses HB vector similarity on the question field, with portable exact fallback as needed. A failed
    retrieval is reported on stderr by ``_retrieval_failed`` and returns no examples.
    """
    from ..embedding import embed
    qv = embed(question)

    if menu:
        # Two-stage flow (issue #8), stage 1: retrieve a wider pool with the full payload.
        # server.py retains every question + SQL pair in the runtime session before projecting
        # id + question + sql_length to the model. Keeping SQL here is what
        # lets expand_examples resolve a later E-id without another database read.
        # HB owns exhaustive ranking when required by this workspace. Its result
        # includes object_id and excludes embeddings before prompt projection.
        try:
            rows = search_vectors(ws, ExampleEntity, db_id, "question_vec", qv, top_k)
        except Exception as e:
            return _retrieval_failed("read_examples (two-stage menu)", db_id, e)
        rows_out = [{"entity_id": r.get("object_id"), "question": r.get("question"),
                     "sql": r.get("sql"), "tables": r.get("tables") or [],
                     "difficulty": r.get("difficulty")}
                    for r in rows]
        return rows_out

    try:
        rows = search_vectors(ws, ExampleEntity, db_id, "question_vec", qv, top_k)
    except Exception as e:
        return _retrieval_failed("read_examples (top-k)", db_id, e)
    # object_id rides along: callers key on it (the cross-process determinism check compares
    # returned id lists), and `.select()` is what used to drop it.
    return [{"object_id": r.get("object_id"), "question": r.get("question"), "sql": r.get("sql"),
             "tables": r.get("tables") or [], "difficulty": r.get("difficulty")}
            for r in rows]


def _cte_names(body: str) -> set[str]:
    """Lower-cased names the statement's own ``WITH`` header defines.

    A CTE normally never survives :func:`tables_in_sql`' ``known`` filter, since its name is not
    a real table — that filter is the only defence, and it fails exactly when the author names a
    CTE after a table that does exist. Then every reference to the CTE is reported as a table the
    statement may never read, which is the worse error of the two: the example menu sends the
    model to a part of the schema the example does not touch.

    Walks the header rather than pattern-matching it, because ``name AS ( ... )`` bodies nest and
    a non-greedy regex stops at the first inner ``)``. Column lists (``name(a, b) AS (...)``) and
    ``WITH RECURSIVE`` are handled; anything it cannot parse ends the walk, yielding what was read
    so far — an under-read degrades to today's behaviour, while an over-read would drop real
    tables.

    The one case this trades away: SQLite resolves a non-recursive CTE's own name inside its body
    to the outer scope, so ``WITH cards AS (SELECT * FROM cards)`` does read the real ``cards``,
    and excluding the name loses it. Distinguishing the two positions needs scope analysis rather
    than this scan. Pass an explicit tables list when storing such an example.

    Args:
        body (str): The statement with comments and string literals already blanked.

    Returns:
        set[str]: Lower-cased CTE names, empty when there is no ``WITH`` header.
    """
    head = re.search(r"\bWITH\s+(?:RECURSIVE\s+)?", body, flags=re.I)
    if not head:
        return set()
    names, i, n = set(), head.end(), len(body)
    while i < n:
        entry = re.match(r'\s*[`"\[]?([A-Za-z_]\w*)[`"\]]?\s*(?:\([^)]*\)\s*)?AS\s*(?:MATERIALIZED\s*|'
                         r'NOT\s+MATERIALIZED\s*)?\(', body[i:], flags=re.I)
        if not entry:
            break
        names.add(entry.group(1).lower())
        depth, j = 0, i + entry.end() - 1          # 停在这个 CTE 体的开括号上
        while j < n:
            if body[j] == "(":
                depth += 1
            elif body[j] == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        comma = re.match(r"\s*,", body[j + 1:])
        if not comma:
            break
        i = j + 1 + comma.end()
    return names


def tables_in_sql(sql: str, known: set[str]) -> list[str]:
    """Table names a SQL statement actually reads, verified against the database's own schema.

    Matches identifiers that follow FROM/JOIN/INTO/UPDATE and keeps only the ones ``known``
    confirms are real tables. That filter is what makes this safe to run on model-written SQL:
    aliases (``account AS T1``), CTE names (``WITH champion_time AS ...``) and subquery labels
    all appear in the same syntactic position, and none of them are in ``known``, so none
    survive. Case is normalised to the schema's own spelling, because SQLite matches table
    names case-insensitively while the menu should display them the way the schema writes them.

    Derived tables are read through: ``FROM (SELECT ... FROM cards ...)`` reports ``cards``,
    while the subquery's own select list is never mined for names, so a column that happens to
    share a table's name cannot be reported as a table the statement does not read.

    Args:
        sql (str): The statement to scan. Comments and string literals are stripped first so a
            table name mentioned inside a quoted value cannot be picked up.
        known (set[str]): Real table names for this database, e.g. from ``sqlite_master`` or
            ``TableEntity``. An empty set yields an empty list — never a guess.

    Returns:
        list[str]: The distinct tables, in the schema's spelling. Treat the ORDER AS UNDEFINED —
        every FROM position is read before any JOIN/INTO/UPDATE position, so a main-query JOIN
        partner lands after tables that only appear in subqueries::

            FROM a JOIN b ON ... WHERE x IN (SELECT * FROM c)   ->  ['a', 'c', 'b']

        The list is for the example menu, not join planning. ``tables[0]`` does not
        identify the driving relation.

    Example:
        >>> tables_in_sql("SELECT T1.a FROM account AS T1 JOIN loan T2 ON ...", {"account", "loan"})
        ['account', 'loan']
        >>> tables_in_sql("SELECT T.a FROM ( SELECT a FROM account ) AS T", {"account", "loan"})
        ['account']
    """
    if not sql or not known:
        return []
    canon = {t.lower(): t for t in known}
    body = re.sub(r"--[^\n]*|/\*.*?\*/", " ", sql, flags=re.S)
    # `"` is SQL's identifier quote AND, in SQLite, a fallback string quote — the same two
    # characters mean opposite things here. Blanket-stripping `"..."` as a literal deleted
    # double-quoted TABLE names outright (`FROM "Match"` -> [], and `"order"` is the only way to
    # write financial's reserved-word table at all). Blanket-keeping them would let a genuine
    # literal leak a table name into the menu, which is the worse error. So decide by position:
    # right after FROM/JOIN/INTO/UPDATE it is an identifier — rewrite the quotes to backticks,
    # which the identifier patterns below already accept — and everywhere else it stays a literal
    # and is blanked. 66 of the 1277 shipped example SQLs contain a double quote; none of them in
    # identifier position, so this changes nothing on shipped data and only stops future losses.
    body = re.sub(r"(?i)(\b(?:FROM|JOIN|INTO|UPDATE)\s+)\"([^\"]+)\"", r"\1`\2`", body)
    body = re.sub(r"'[^']*'|\"[^\"]*\"", " ", body)
    out: list[str] = []
    defined_here = _cte_names(body)

    def take(name: str) -> None:
        if name.lower() in defined_here:
            return
        real = canon.get(name.lower())
        if real and real not in out:
            out.append(real)

    # A FROM clause can list several tables by comma (`FROM account, loan` — an implicit cross
    # join), so the keyword anchor alone would only ever see the first.
    # Grab the whole clause up to the next structural keyword and read every comma-separated
    # entry's leading identifier; aliases after it are dropped by the `known` filter anyway.
    # The word-keywords need \b so `ONE` does not read as `ON`; the punctuation and end-of-string
    # anchors must stay OUTSIDE it, because \b before $ never matches a string ending in space —
    # which silently made a trailing `FROM account` (no WHERE, e.g. after a comment was stripped)
    # yield nothing at all.
    # FROM stops the clause too, so a derived table cannot hide the statement's only real table:
    # in `FROM (SELECT name FROM cards WHERE ...)` the outer clause otherwise runs all the way to
    # WHERE, swallowing the inner FROM, and finditer resumes past it — `cards` was never seen.
    # The lookbehind is what keeps a QUOTED table whose name is a stop word from ending the clause
    # it starts: `` FROM `order` `` matched ORDER immediately after the backtick, so the capture
    # was the empty string and the clause yielded nothing — and `order` is reserved, so quoting it
    # is mandatory, which made financial's `order` table structurally unreportable. A comma list
    # headed by such a table lost its unquoted siblings too. Only the quote characters are excluded
    # (not \w, which \b already covers), so a real `ORDER BY` still terminates the clause.
    _STOP = r"FROM|WHERE|GROUP|ORDER|HAVING|LIMIT|UNION|EXCEPT|INTERSECT|JOIN|ON"
    for m in re.finditer(rf"\bFROM\s+(.*?)(?=(?<![`\"\[])\b(?:{_STOP})\b|[);]|$)",
                         body, flags=re.I | re.S):
        clause = m.group(1).lstrip(" \t\r\n(")
        # A subquery names no table *at this position* — its own FROM is a separate match now —
        # and its select list must not be read: a column sharing a table's name (for example,
        # a `tags` table and a `posts.Tags` column) would be reported as a table the
        # statement never touches. The paren is stripped rather than the clause skipped because
        # a parenthesised join, `FROM (account JOIN loan ON ...)`, does name one here.
        if re.match(r"(?:SELECT|VALUES|WITH)\b", clause, flags=re.I):
            continue
        for part in clause.split(","):
            ident = re.match(r"\s*[`\[]?([A-Za-z_][A-Za-z0-9_]*)", part)
            if ident:
                take(ident.group(1))
    for m in re.finditer(r"\b(?:JOIN|INTO|UPDATE)\s+[`\[]?([A-Za-z_][A-Za-z0-9_]*)[`\]]?",
                         body, flags=re.I):
        take(m.group(1))
    return out


def add_example(
    ws: hb.HeavenBase,
    db_id: str,
    question: str,
    sql: str,
    tables: list[str] | None = None,
    difficulty: str = "medium",
    name: str | None = None,
) -> str:
    """Store a new NL→SQL example in the knowledge base. Returns entity id.

    Pass an explicit `name` to make the record stable across updates —
    upsert with the same name overwrites the previous version.

    ``tables`` is derived from ``sql`` when omitted, against the workspace's own
    TableEntity names. An explicit empty list remains empty.

    Store ``question`` in the same form used at query time. Use
    :func:`rubiksql_hb.question.question_with_hint` to include a business hint;
    the question embedding is computed from the resulting text.

    Args:
        ws (heavenbase.HeavenBase): Workspace to write into.
        db_id (str): Database this example belongs to.
        question (str): The question, hint block included when there is one (see above).
        sql (str): Validated SQL answering it.
        tables (list[str] | None): Tables the SQL reads. Derived from ``sql`` when None.
        difficulty (str): easy / medium / hard.
        name (str | None): Stable record name; an md5 of ``db_id:question`` when None.

    Returns:
        str: The entity id of the stored example, or ``""`` if the upsert returned nothing.
    """
    import hashlib
    if name is None:
        name = hashlib.md5(f"{db_id}:{question}".encode()).hexdigest()[:16]
    if tables is None:
        known = {r.get("name") for r in
                 ws.query(TableEntity).where({"db_id": {"$eq": db_id}}).execute().rows()
                 if r.get("name")}
        tables = tables_in_sql(sql, known)
    row = ExampleEntity.from_dict({
        "db_id":      db_id,
        "name":       name,
        "question":   question,
        "sql":        sql,
        "tables":     tables,
        "difficulty": difficulty,
    })
    row_dict = row.to_dict()
    # Embedding can perform a network request; keep it outside HB's Context-wide
    # write lock so unrelated sources sharing that Context can still be queried.
    row_dict["question_vec"] = embed(row_dict.get("question") or "")
    ids = ws.upsert_many(ExampleEntity, [row_dict])
    return ids[0] if ids else ""


def add_synonym(
    ws: hb.HeavenBase,
    db_id: str,
    table_name: str,
    synonym: str,
    canonical: str,
    col_name: str = "",
) -> str:
    """Store a synonym mapping for a table or column. Returns entity id."""
    import hashlib
    name = hashlib.md5(f"{db_id}:{table_name}:{col_name}:{synonym}".encode()).hexdigest()[:16]
    row = SynonymEntity.from_dict({
        "db_id":      db_id,
        "name":       name,
        "table_name": table_name,
        "col_name":   col_name,
        "synonym":    synonym,
        "canonical":  canonical,
    })
    row_dict = row.to_dict()
    row_dict["synonym_vec"] = embed(row_dict.get("synonym") or "")
    ids = ws.upsert_many(SynonymEntity, [row_dict])
    return ids[0] if ids else ""


def save_rule(
    ws: hb.HeavenBase,
    db_id: str,
    title: str,
    desc: str,
    scope: str = "global",
    tags: list[str] | None = None,
    triggers: list[str] | None = None,
    example: str = "",
) -> str:
    """Store a rule under the stable identity ``(db_id, title)``.

    Args:
        ws: Workspace holding the rule.
        db_id: Database this rule applies to.
        title: Stable snake_case rule title.
        desc: Natural-language rule content.
        scope: ``global`` for cross-database rules or ``database`` for this ``db_id``.
        tags: Optional facets such as ``where`` or ``groupby``.
        triggers: Literal phrases that inject this rule into a conversation.
        example: Optional compact example; prefer leaving it empty.

    Returns:
        str: Stable entity id, or an empty string if no row was written.

    Raises:
        ValueError: ``title`` or ``scope`` violates the RuleEntity contract.
    """
    if re.fullmatch(r"[a-z][a-z0-9_]{0,254}", title) is None:
        raise ValueError(
            "rule title must be a lower snake_case identifier of at most 255 characters"
        )
    row = RuleEntity.from_dict({
        "db_id": db_id,
        "scope": normalize_rule_scope(scope),
        "title": title,
        "desc": str(desc or "").strip(),
        "tags": _normalize_rule_values(tags),
        "triggers": _normalize_rule_values(triggers),
        "example": str(example or "").strip(),
    })
    row_dict = row.to_dict()
    row_dict["title_vec"] = embed_title(row_dict.get("title") or "")
    row_dict["desc_vec"] = embed_rule_desc(row_dict.get("desc") or "", row_dict.get("example") or "")
    ids = ws.upsert_many(RuleEntity, [row_dict])
    return ids[0] if ids else ""


def update_rule(
    ws: hb.HeavenBase,
    db_id: str,
    entity_id: str,
    desc: str,
    scope: str = "",
    tags: list[str] | None = None,
    triggers: list[str] | None = None,
    example: str | None = None,
) -> dict[str, Any]:
    """Update mutable rule content while preserving its title-derived identity.

    The title cannot be changed by this operation because it is part of the stable id.
    Recompute the vectors from the updated content before entering HeavenBase's
    Context-wide write lock. HB's compute hooks retain these supplied derived values.

    Args:
        ws: Workspace holding the rule.
        db_id: Database that owns the rule.
        entity_id: Stable rule id returned by :func:`save_rule`.
        desc: Replacement natural-language content.
        scope: Optional replacement scope; empty leaves it unchanged.
        tags: Optional replacement tags; ``None`` leaves them unchanged.
        triggers: Optional replacement triggers; ``None`` leaves them unchanged.
        example: Optional replacement example; ``None`` leaves it unchanged.

    Returns:
        dict[str, Any]: Updated rule projection, or an error mapping.
    """
    row = ws.get(entity_id, RuleEntity)
    if row is None or row.get("db_id") != db_id:
        return {"error": f"RuleEntity '{entity_id}' not found"}
    updated = {
        key: value for key, value in row.items()
        if not key.endswith("_vec")
    }
    updated["desc"] = desc
    if scope:
        updated["scope"] = normalize_rule_scope(scope)
    if tags is not None:
        updated["tags"] = _normalize_rule_values(tags)
    if triggers is not None:
        updated["triggers"] = _normalize_rule_values(triggers)
    if example is not None:
        updated["example"] = example
    updated["title_vec"] = embed_title(updated.get("title") or "")
    updated["desc_vec"] = embed_rule_desc(updated.get("desc") or "", updated.get("example") or "")
    ws.upsert(RuleEntity, updated)
    return _rule_projection(updated, ws)


def _normalize_rule_values(values: list[str] | None) -> list[str]:
    """Strip, deduplicate, and preserve the order of rule tags or triggers."""
    out: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        text = str(value or "").strip()
        key = unicodedata.normalize("NFKC", text).casefold()
        if text and key not in seen:
            seen.add(key)
            out.append(text)
    return out


def _normalize_rule_text(text: str) -> str:
    """Normalize text shared by lexical ranking and literal trigger matching."""
    normalized = unicodedata.normalize("NFKC", text or "").casefold()
    normalized = normalized.replace("_", " ").replace("-", " ")
    normalized = re.sub(r"[^\w\u3400-\u9fff]+", " ", normalized)
    return " ".join(normalized.split())


def _rule_tokens(text: str) -> set[str]:
    """Return Latin words, numbers, and individual CJK characters from normalized text."""
    return set(re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", _normalize_rule_text(text)))


#: Words that occur in so many questions and rule descriptions that overlap on them is
#: noise. Without this the composed desc+example field — two orders of magnitude longer
#: than a title — matches every question on function words alone, giving that term a high
#: floor and almost no variance between rules. Only English function words are listed:
#: CJK tokenizes per character, where a stop list would remove real content.
_RULE_STOPWORDS = frozenset("""
a an the this that these those there here
is are was were be been being am do does did done
of in on at to for from by with without into over under between among as
and or but not no nor if then than so such
i you he she it we they me him her them my your his its our their
what which who whom whose when where why how
have has had can could will would shall should may might must
all any both each few more most other some only own same very
s t don now just also
""".split())


def _content_tokens(text: str) -> set[str]:
    """Return the tokens of ``text`` that carry retrieval signal.

    Function words are dropped because they match every rule equally: an overlap term
    computed over them ranks rules by how much prose they contain rather than by how well
    that prose fits the question.
    """
    return _rule_tokens(text) - _RULE_STOPWORDS


def _phrase_hit(question: str, field: str) -> bool:
    """Return whether ``field`` appears in ``question`` as a complete phrase.

    Requires at least two content tokens. A single-token field is already credited by the
    overlap term, and rewarding it again here would rank a rule carrying one broad tag above
    a rule carrying four precise ones \u2014 a difference in field length, not in relevance.
    """
    if len(_content_tokens(field)) < 2:
        return False
    query = _normalize_rule_text(question)
    value = _normalize_rule_text(field)
    return bool(query) and bool(value) and (value in query or query in value)


def _field_score(question: str, field: str) -> float:
    """Return a deterministic lexical relevance score for one rule field.

    Overlap is normalized by the question's own content tokens, so the four fields share a
    denominator while their numerators still scale with field length \u2014 which is what the
    per-field weights in :func:`_text_score` exist to offset.

    Args:
        question: Natural-language retrieval query.
        field: One rule field's text.

    Returns:
        float: ``overlap + 2.0`` when the field also matches as a complete phrase.
    """
    query_tokens = _content_tokens(question)
    value_tokens = _content_tokens(field)
    if not query_tokens or not value_tokens:
        return 0.0
    overlap = len(query_tokens & value_tokens) / len(query_tokens)
    return overlap + (2.0 * float(_phrase_hit(question, field)))


def _text_score(question: str, row: dict[str, Any]) -> float:
    """Score a rule on its semantic fields after vector candidate generation.

    The weights offset field length: :func:`_field_score` normalizes by the question, so a
    four-token title and a hundred-token ``desc + example`` reach very different overlaps
    for the same quality of match. Retrieval returns ``2 * k`` of a database's rules, so
    this ordering decides which rules reach the model, not merely how they are ordered.

    Two fields, not four. Triggers have their own delivery path — :func:`match_rule_triggers`
    runs on the question and on every model turn and injects each match in full, so scoring
    the same match here spent a retrieval slot re-delivering a rule the conversation already
    held. Tags are a controlled facet vocabulary (``aggregate``, ``join``, ``ordering``)
    matched against natural language by lexical overlap, which is why they scored 0.00 at the
    99th percentile across 37327 question/rule pairs on the shipped corpus.
    """
    return (
        4.0 * _field_score(question, str(row.get("title") or ""))
        + _field_score(
            question,
            rule_with_example(
                str(row.get("desc") or ""),
                str(row.get("example") or ""),
            ),
        )
    )


#: How the three retrieval signals combine into one rank.
#:
#: The two vector weights sum to 1.0 on purpose: a convex combination lands in the same
#: range a single cosine does, so the vector part keeps the magnitude the ranking has always
#: had and ``RANK_TEXT`` keeps its meaning relative to it. Anything else would silently
#: rescale the text term as well.
#:
#: ``desc_vec`` leads because of what it embeds — ``example + "[Rule]: " + desc``, where the
#: example is itself a natural-language question. Part of that branch is therefore
#: question-against-question similarity, the most direct evidence that a rule applies here.
#: ``title_vec`` compares the question against a compressed concept name: a weaker view, but
#: an independent one, which is why it contributes rather than merely breaking ties.
#:
#: These three numbers are the ranking's only free parameters and they are NOT validated by
#: any eval — they are reasoned defaults. RANK_TEXT=0 gives pure vector ranking, which is
#: the control arm any comparison should start from.
RANK_DESC, RANK_TITLE, RANK_TEXT = 0.6, 0.4, 0.5


def _rank_score(question: str, row: dict[str, Any]) -> float:
    """Combine both vector branches and the scalar text score into one rank.

    Replaces a lexicographic key whose primary term was the text score. That key let any
    non-zero lexical overlap outrank any cosine, and measured over the shipped corpus 74% of
    those promotions rested on a single shared content word — weak evidence overriding
    strong, by construction rather than by tuning. Summing lets strong lexical evidence win
    and stops weak evidence from winning at all.

    ``max`` over the two branches is likewise gone. It scored a rule both branches agree on
    exactly as it scored one branch's favourite, discarding the agreement the two views had
    already computed.

    Args:
        question: Natural-language retrieval query.
        row: Merged candidate carrying ``_title_score`` and ``_desc_score``.

    Returns:
        float: Rank score; higher sorts first. Callers break ties on ``object_id``.
    """
    return (
        RANK_DESC * float(row.get("_desc_score") or 0.0)
        + RANK_TITLE * float(row.get("_title_score") or 0.0)
        + RANK_TEXT * _text_score(question, row)
    )


def _rule_projection(row: dict[str, Any], ws=None) -> dict[str, Any]:
    """Project a rule to prompt-safe public fields."""
    out = {
        "entity_id": row.get("object_id"),
        "scope": row.get("scope"),
        "title": row.get("title"),
        "desc": row.get("desc"),
        "tags": [tag for tag in row.get("tags") or [] if not _internal_tag(tag)],
    }
    if rule_owner(row.get("tags")):
        out["saved_by_user"] = True
        out["origin"] = rule_origin(row.get("tags"))
        out["personal_identity"] = personal_rule_identity(row, ws)
        if target := description_target(row.get("tags")):
            name = target["table"] + ("." + target["column"] if target["kind"] == "column" else "")
            out["describes"] = target["kind"] + " " + name
    if row.get("example"):
        out["example"] = row["example"]
    return out


@knowledge_read
def get_rules(
    ws: hb.HeavenBase,
    db_id: str,
    question: str,
    k: int = 10,
    exclude_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Retrieve rules through two vector branches followed by scalar text ranking.

    ``title_vec`` and ``desc_vec`` each nominate their top ``k``, so at most ``2 * k``
    distinct rules enter the rerank. Every candidate is then scored on BOTH branches —
    one arriving through a single branch would otherwise carry no similarity from the
    other, and a weighted sum cannot use an absence. ``desc_vec`` embeds ``example +
    desc`` using an explicit ``[Rule]`` separator. The two cosines and the scalar text
    score are combined by :func:`_rank_score`, ties broken on entity id, and the result
    trimmed to ``k`` public rules. The asking user's own rules are included separately,
    regardless of their vector rank. Tags and triggers are returned but do not rank: triggers have their
    own delivery path through :func:`match_rule_triggers`, and tags are a controlled
    vocabulary that lexical overlap against a question cannot match.

    ``k`` is the result width. It used to be the per-branch width with the trim set to
    ``2 * k`` — so ``k=10`` returned 20 records, roughly 3,400 tokens, from a parameter
    whose name promises 10. Callers that genuinely want 20 now ask for 20. The branch
    width is capped at half of HB's configured Near maximum so the two nominations'
    union fits each exact rescoring query.

    ``exclude_ids`` drops rules before ranking rather than after. A rule already delivered
    by the conversation's trigger hook is removed downstream anyway, but by then it has won
    one of the ``k`` slots and the rule it displaced is gone: the caller ends up with fewer
    rules than it asked for, and never sees the one it lost.

    Args:
        ws: Workspace holding the rules.
        db_id: Database whose rules may be returned.
        question: Natural-language retrieval query.
        k: Result width, and each branch's nomination width; defaults to 10.
        exclude_ids: Entity ids to leave out, typically rules already injected this run.

    Returns:
        list[dict[str, Any]]: All own rules plus at most ``k`` public rule records,
        explicitly marked as non-exhaustive retrieval. A retrieval whose
        machinery ITSELF failed (embedding endpoint, workspace, vector query) answers
        ``[{"error": RULES_RETRIEVAL_FAILED_ERROR}]`` instead of an empty list, so a
        backend outage is never mistaken for an empty rule store downstream.
    """
    excluded = {str(entity_id) for entity_id in exclude_ids or []}
    width = max(0, int(k))
    if width == 0:
        return []
    stage = "storage"
    try:
        width = min(width, near_max_top_k(ws) // 2)
        owner = getattr(ws, "rule_owner", None)
        own_reader = getattr(ws, "own_rule_rows", None)
        owner_rows = own_reader(db_id) if owner and callable(own_reader) else None
        if owner and owner_rows is None:
            owner_rows = ws.query(RuleEntity).where({"db_id": {"$eq": db_id}}).execute().rows()
        stage = "stored_rule"
        own_rules = {
            str(row["object_id"]): row
            for row in owner_rows or []
            if rule_owner(row.get("tags")) == owner and str(row["object_id"]) not in excluded
        }
        stage = "embedding"
        query_vec = embed(question)
        stage = "index"
        branches = {"title": "title_vec", "desc": "desc_vec"}
        # Exclusions belong to the HB filter, before each branch's Top-K.
        ranked_by = {
            branch: search_vectors(
                ws, RuleEntity, db_id, field, query_vec, width,
                where={"object_id": {"$nin": sorted(excluded)}} if excluded else None,
            )
            for branch, field in branches.items()
        }
        # Each branch nominates its own top-k; the union is at most 2 * k distinct rules.
        merged: dict[str, dict[str, Any]] = {}
        for rows in ranked_by.values():
            for row in rows:
                entity_id = str(row.get("object_id") or "")
                if entity_id:
                    merged.setdefault(entity_id, dict(row))
        if not merged and not own_rules:
            return []
        candidate_ids = list(merged)
        scores = {
            branch: {
                str(row["object_id"]): float(row["score"])
                for row in search_vectors(
                    ws, RuleEntity, db_id, field, query_vec, len(candidate_ids),
                    where={"object_id": {"$in": candidate_ids}}, exact=True,
                )
            }
            for branch, field in branches.items()
        } if candidate_ids else {}
        # A candidate nominated by one branch must receive the other's real cosine.
        # Missing hydration is an integrity failure, not a semantic score of zero.
        for entity_id, row in merged.items():
            for branch in branches:
                if entity_id not in scores[branch]:
                    raise RuntimeError(
                        f"rule candidate {entity_id!r} could not be scored on {branch}_vec"
                    )
                row[f"_{branch}_score"] = scores[branch][entity_id]
    except Exception as e:
        record_rule_failure(stage, e)
        _retrieval_failed("get_rules", db_id, e)
        # Preserve failure through MCP and model rendering; callers must be able to
        # distinguish an unavailable knowledge backend from a healthy zero-match.
        return [{"error": RULES_RETRIEVAL_FAILED_ERROR}]

    try:
        ranked = sorted(
            merged.values(),
            key=lambda row: (-_rank_score(question, row), str(row.get("object_id") or "")),
        )
        # Personal rules have explicit priority; a low vector score must not hide them.
        selected = [own_rules[key] for key in sorted(own_rules)]
        selected.extend(row for row in ranked if str(row.get("object_id")) not in own_rules)
        selected = selected[:len(own_rules) + width]
        return [{**_rule_projection(row, ws), "retrieval_complete": False,
                 "retrieval": "all own rules plus ranked public top-k; enumerate rules with query_knowledge"}
                for row in selected]
    except Exception as e:
        record_rule_failure("stored_rule", e)
        raise


def _trigger_matches(text: str, trigger: str) -> bool:
    """Return whether one literal trigger matches normalized conversation text."""
    haystack = _normalize_rule_text(text)
    needle = _normalize_rule_text(trigger)
    if not haystack or not needle:
        return False
    if re.search(r"[\u3400-\u9fff]", needle):
        return needle in haystack
    return re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", haystack) is not None


@knowledge_read
def match_rule_triggers(
    ws: hb.HeavenBase,
    db_id: str,
    text: str,
    exclude_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return every not-yet-triggered rule whose literal trigger occurs in ``text``.

    Matching is case-insensitive after NFKC normalization. Underscores and hyphens are
    treated as spaces. Latin and numeric triggers require phrase boundaries, while CJK
    triggers use literal substring matching.

    Args:
        ws: Workspace holding the rules.
        db_id: Database whose triggers may match.
        text: One new user or assistant natural-language message.
        exclude_ids: Rule ids already injected during this session.

    Returns:
        list[dict[str, Any]]: All new matches ordered by title then entity id.
    """
    excluded = set(exclude_ids or [])
    match_reader = getattr(ws, "rule_trigger_matches", None)
    matches = match_reader(db_id, text, exclude_ids=exclude_ids) if callable(match_reader) else None
    if matches is None:
        trigger_reader = getattr(ws, "rule_trigger_rows", None)
        rows = trigger_reader(db_id) if callable(trigger_reader) else None
        if rows is None:
            rows = _stored_rows(ws, RuleEntity, db_id)
        matches = [
            row for row in rows
            if str(row.get("object_id") or "") not in excluded
            and any(_trigger_matches(text, trigger) for trigger in row.get("triggers") or [])
        ]
    matches.sort(key=lambda row: (
        str(row.get("title") or ""),
        str(row.get("object_id") or ""),
    ))
    return [_rule_projection(row, ws) for row in matches]


#: Model-facing entity names for :func:`query_knowledge`. Short and friendly on purpose —
#: the model never sees the Python class names, and the insertion order is the order the
#: error message and the tool description list them in.
QUERY_ENTITIES: dict[str, type[hb.Entity]] = {
    "rule":       RuleEntity,
    "example":    ExampleEntity,
    "synonym":    SynonymEntity,
    "column":     ColumnEntity,
    "table":      TableEntity,
    "enum_value": EnumValueEntity,
}
#: Hard ceiling on rows one :func:`query_knowledge` call may return, whatever the caller asks.
QUERY_LIMIT_MAX = 200


def _drop_vectors(row: dict[str, Any]) -> dict[str, Any]:
    """Return ``row`` without any embedding field (every ``*_vec``).

    MEASURED, not hygiene. One RuleEntity row carrying a 1024-float vector at full
    repr precision — serialises to 45,482 characters, so a real database's 69 rules would be
    roughly 785K tokens and its 107 examples roughly 1.2M: a single call would blow any
    context window on exactly the entity types the model most wants to enumerate. Every
    curated retrieval path strips these for the same reason (see ``read_examples`` /
    ``get_rules``); this one cannot use ``.select()`` to do it (that would also drop
    ``object_id``), so it filters by name — which also covers any vector field added later.
    """
    return {k: v for k, v in row.items() if not k.endswith("_vec")}


def query_where_fields(cls: type[hb.Entity]) -> tuple[str, ...]:
    """Return the field names a :func:`query_knowledge` filter may name for ``cls``.

    The entity's own schema minus the embedding fields (equality on a 1024-float vector is
    meaningless — similarity is what the ``near()``-based tools above expose), with the row id
    presented as ``entity_id`` so filter and result speak the same word as every other
    knowledge tool.
    """
    return tuple("entity_id" if f == "object_id" else f
                 for f in cls.schema().fields if not f.endswith("_vec"))


def _normalize_where(cls: type[hb.Entity], where: Any) -> Any:
    """Validate one filter's field names and return it in storage vocabulary.

    Two jobs, both for a caller that cannot read the entity definitions: an unknown field is
    rejected with the list of the ones that exist (left to heavenbase the same typo surfaces as
    ``LookupError: No storage binding for rule-entity.scop``, which names nothing usable), and
    the model-facing ``entity_id`` is translated back to the stored ``object_id``. Operator keys
    (``$eq``, ``$or``, …) pass through and their operands are walked, so a nested ``$or`` over
    field keys is validated too.

    Raises:
        ValueError: A non-operator key is not a filterable field of ``cls``.
    """
    validate_query_spec(where)
    valid = query_where_fields(cls)
    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            out: dict[Any, Any] = {}
            for key, value in node.items():
                if isinstance(key, str) and key.startswith("$"):
                    out[key] = walk(value)   # logical operator — its operand carries field keys
                    continue                 # a field key's operand is {op: literal}, not fields
                base = str(key).split(".", 1)[0]
                if base not in valid and base != "object_id":
                    raise ValueError(
                        f"unknown field {key!r} for entity {cls.schema().entity_id!r} — "
                        f"filterable fields are: " + ", ".join(valid))
                out["object_id" if key == "entity_id" else key] = value
            return out
        if isinstance(node, (list, tuple)):
            return [walk(item) for item in node]
        return node
    return walk(where)


@knowledge_read
def query_records(
    ws: hb.HeavenBase,
    entities: Mapping[str, type[hb.Entity]],
    entity: str,
    where: dict[str, Any] | None = None,
    limit: int = 50,
    scope: tuple[str, str] | None = None,
    limit_max: int = QUERY_LIMIT_MAX,
    offset: int | None = None,
) -> list[dict[str, Any]]:
    """Return rows of one registered entity matching an exact filter.

    The engine behind :func:`query_knowledge`, factored out so other workspaces — the lab
    analytics workspace — can mount the same model-friendly read path (field validation
    with usable errors, embedding stripping, a hard row cap) over their own entity
    registry without inheriting the knowledge surface's per-database scoping.

    Args:
        ws: Workspace holding the entity's rows.
        entities: Model-facing name to Entity class registry for this surface.
        entity: Friendly entity name; a key of ``entities``.
        where: Mongo-style filter mapping over that entity's own fields, or ``None``.
        limit: Caller's row cap, clamped into ``1 .. limit_max``.
        scope: Optional ``(field, value)`` equality this call must not escape, or
            ``None`` for an unscoped surface.
        limit_max: Hard ceiling on returned rows, whatever the caller asks.
        offset: When provided, sort by entity id and skip this many records.

    Returns:
        list[dict[str, Any]]: Matching rows with every embedding field removed and
        ``object_id`` renamed to ``entity_id``.

    Raises:
        ValueError: ``entity`` names no known entity type, or ``where`` filters a field
            that entity does not have; both messages list the valid names.
    """
    validate_query_spec(where)
    cls = entities.get((entity or "").strip().lower())
    if cls is None:
        raise ValueError(f"unknown entity {entity!r} — valid names are: "
                         + ", ".join(entities))
    # Clamp UP to 1, never down to 0: a limit=0 call answering with `[]` would be read as
    # "this database has no such knowledge", the one failure mode this module refuses to
    # produce silently (see _retrieval_failed).
    n = max(1, min(int(limit), limit_max))
    condition = _normalize_where(cls, where) if where else None
    if scope is not None:
        # The scope enters as its OWN clause, LAST: where() ANDs clauses, so a caller's
        # filter on the same field — or an $or spanning values — can only narrow this
        # scope, never widen it.
        field, value = scope
        clause = {field: {"$eq": value}}
        condition = {"$and": [condition, clause]} if condition else clause
    if offset is not None:
        if int(offset) < 0:
            raise ValueError("offset must be non-negative")
    reader = getattr(ws, "sidecar_records", None)
    rows = reader(cls, where=condition, order=["object_id"] if offset is not None else None,
                  offset=int(offset or 0), limit=n) if callable(reader) else None
    if rows is None:
        q = ws.query(cls)
        if condition:
            q = q.where(condition)
        if offset is not None:
            q = q.order_by("object_id").offset(int(offset))
        rows = q.limit(n).execute().rows()
    out: list[dict[str, Any]] = []
    for row in rows[:n]:   # belt and braces: the cap holds even if a backend ignores limit()
        rec = _drop_vectors(row)
        if "object_id" in rec:
            rec["entity_id"] = rec.pop("object_id")
        out.append(rec)
    return out


def _frame_vocab(cls: type[hb.Entity], spec: dict[str, Any]) -> dict[str, Any]:
    """Translate one :func:`query_frame` spec into storage vocabulary.

    The model speaks ``entity_id`` (every knowledge tool presents the row id that way);
    storage speaks ``object_id``. The filter additionally gets
    :func:`_normalize_where`'s field validation so a typo fails with the list of real
    fields instead of a storage-layer ``LookupError``. ``select`` / ``group_by`` /
    ``order`` entries and ``aggregate`` field references are renamed only — heavenbase
    validates them itself with usable messages.

    Args:
        cls: Resolved entity class.
        spec: Caller's ``query_json`` specification.

    Returns:
        dict[str, Any]: A translated copy; the input mapping is not mutated.
    """
    def col(name: str) -> str:
        return "object_id" if name == "entity_id" else name

    def rename_keys(node: Any) -> Any:
        """Rename non-operator dict keys through ``col`` at every nesting level."""
        if isinstance(node, dict):
            return {(key if str(key).startswith("$") else col(str(key))): rename_keys(value)
                    for key, value in node.items()}
        if isinstance(node, list):
            return [rename_keys(item) for item in node]
        return node

    # Only well-shaped clauses are touched: a scalar where a list belongs, or a non-string
    # entry, passes through untouched so heavenbase's own shape errors ("order clause must
    # be an array", "order entries must be strings") stay reachable and usable.
    validate_query_spec(spec)
    body = dict(spec)
    if body.get("filter"):
        body["filter"] = _normalize_where(cls, body["filter"])
    for key in ("select", "group_by"):
        if isinstance(body.get(key), list):
            body[key] = [col(field) if isinstance(field, str) else field
                         for field in body[key]]
    if isinstance(body.get("order"), list):
        body["order"] = [
            ("-" + col(field[1:]) if field.startswith("-") else col(field))
            if isinstance(field, str) else field
            for field in body["order"]
        ]
    if isinstance(body.get("aggregate"), dict):
        body["aggregate"] = {
            out: {
                op: {**params, "field": col(params["field"])}
                if isinstance(params, dict) and isinstance(params.get("field"), str)
                else params
                for op, params in metric.items()
            } if isinstance(metric, dict) else metric
            for out, metric in body["aggregate"].items()
        }
    if isinstance(body.get("having"), dict):
        # having keys are group fields and metric aliases; group keys speak entity_id too.
        body["having"] = rename_keys(body["having"])
    return body


@knowledge_read
def query_frame(
    ws: hb.HeavenBase,
    entities: Mapping[str, type[hb.Entity]],
    entity: str,
    spec: dict[str, Any] | None = None,
    scope: tuple[str, str] | None = None,
    limit_max: int = QUERY_LIMIT_MAX,
) -> dict[str, Any]:
    """Run one full-spec workspace query and return a vector-free result frame.

    The aggregation-capable sibling of :func:`query_records`: same model-facing entity
    registry, same scoping contract, same embedding guardrail — but the whole
    ``query_json`` grammar (``select``, ``group_by`` + ``aggregate``, ``having``,
    ``order``, ``offset``) instead of a bare filter, so a caller can compute over the
    knowledge base rather than page through it.

    Args:
        ws: Workspace holding the entity's rows.
        entities: Model-facing name to Entity class registry for this surface.
        entity: Friendly entity name; a key of ``entities``.
        spec: ``query_json`` specification, or ``None`` for a plain scan. ``limit`` is
            clamped into ``1 .. limit_max``; field names may use ``entity_id``.
        scope: Optional ``(field, value)`` equality ANDed AROUND the caller's filter —
            an ``$or`` inside the filter can only narrow the scope, never widen it.
            ``None`` disables scoping.
        limit_max: Hard ceiling on returned rows, whatever the caller asks.

    Returns:
        dict[str, Any]: ``{"columns", "rows", "n", "truncated"}`` with every embedding
        field removed — whatever the spec selected — and ``object_id`` presented as
        ``entity_id``. ``truncated`` is True when more rows (or more GROUPS, for a
        ``group_by``) exist beyond the returned page; heavenbase applies the limit to
        group rows post-aggregation, so without this flag a capped breakdown would be
        indistinguishable from a complete one.

    Raises:
        ValueError: ``entity`` names no known entity type, or the filter names a field
            that entity does not have; both messages list the valid names.
    """
    cls = entities.get((entity or "").strip().lower())
    if cls is None:
        raise ValueError(f"unknown entity {entity!r} — valid names are: "
                         + ", ".join(entities))
    validate_query_spec(spec)
    body = _frame_vocab(cls, spec or {})
    # A caller's projection must not discard the identity needed to attribute
    # sample-derived values or an estimated n_rows. Hidden fields are removed
    # after annotation and do not change the requested result columns.
    from ..knowledge_provenance import (annotate_enum_rows, sampled_columns,
                                       table_counts, SAMPLE_VALUES_NOTE, INDEX_VALUES_NOTE)
    entity_name = (entity or "").strip().lower()
    knowledge_db = scope[1] if scope and scope[0] == "db_id" else None
    hidden = []
    plain = not body.get("aggregate") and not body.get("group_by")
    if knowledge_db and isinstance(body.get("select"), list) and plain:
        required = (["table_name", "col_name"] if entity_name == "enum_value"
                    else ["name", "knowledge_metadata"] if entity_name == "table" and
                         any(field in body["select"] for field in ("n_rows", "desc", "profile_desc", "knowledge_metadata"))
                    else ["profile_metrics"] if entity_name == "column" and
                         any(field in body["select"] for field in ("desc", "profile_desc")) else [])
        hidden = [field for field in required if field not in body["select"]]
        body["select"] = [*body["select"], *hidden]
    # Clamp UP to 1 like query_records: a limit=0 answering with nothing would read as
    # "this database has no such knowledge". query_json itself treats 0 as unlimited.
    limit = body.get("limit")
    limit = max(1, min(50 if limit is None else int(limit), limit_max))
    body["limit"] = limit + 1   # one probe row past the page reveals truncation
    if scope is not None:
        field, value = scope
        clause = {field: {"$eq": value}}
        caller = body.get("filter")
        body["filter"] = {"$and": [caller, clause]} if caller else clause
    reader = getattr(ws, "sidecar_frame", None)
    indexed_frame = reader(cls, body) if callable(reader) else None
    if indexed_frame is None:
        frame = ws.query_json(cls, body).execute()
        raw = frame.rows()
        raw_columns = frame.to_dict()["columns"]
    else:
        raw = indexed_frame["rows"]
        raw_columns = indexed_frame["columns"]
    rows: list[dict[str, Any]] = []
    for row in raw[:limit]:   # the cap holds even if a backend ignores limit
        rec = {k: v for k, v in row.items() if not str(k).endswith("_vec")}
        if "object_id" in rec:
            rec["entity_id"] = rec.pop("object_id")
        rows.append(rec)
    columns = ["entity_id" if col == "object_id" else col
               for col in raw_columns if not str(col).endswith("_vec")]
    result = {"columns": columns, "rows": rows, "n": len(rows),
              "truncated": len(raw) > limit}
    if knowledge_db and entity_name == "enum_value":
        if plain:
            annotate_enum_rows(ws, knowledge_db, rows)
            from_sample = any(row.get("from_sample") for row in rows)
        else:
            # A knowledge-index aggregate still counts only stored values.
            # Conservative database-wide sample provenance survives arbitrary
            # group/metric aliases and a projection omitting the owning table.
            from_sample = bool(sampled_columns(ws, knowledge_db))
        result.update(scope="knowledge_index", from_sample=from_sample,
                      coverage_note=SAMPLE_VALUES_NOTE if from_sample else INDEX_VALUES_NOTE)
    elif knowledge_db and entity_name == "column" and plain:
        from ..knowledge_provenance import qualify_column_observations
        for row in rows:
            qualify_column_observations(row)
    elif knowledge_db and entity_name == "table":
        counts = table_counts(ws, knowledge_db)
        if plain:
            from ..knowledge_provenance import qualify_table_observations
            for row in rows:
                qualify_table_observations(row)
                if "n_rows" in row:
                    row["n_rows"] = counts.get(row.get("name"), {
                        "value": row["n_rows"], "is_estimate": None, "source": "unknown", "scope": "table"})
        else:
            for row in rows:
                for alias, metric in (body.get("aggregate") or {}).items():
                    if any(isinstance(params, dict) and params.get("field") == "n_rows"
                           for params in metric.values()):
                        row[alias] = {"value": row.get(alias), "scope": "stored_row_counts",
                                      "is_estimate": any(count["is_estimate"] is not False for count in counts.values()),
                                      "source": "knowledge table counts; verify with SQL"}
        result["row_count_note"] = "n_rows 可能是目录估计或有界计数；is_estimate 为 true 或未知时，准确行数必须用 SQL 核实。"
    if hidden:
        result["columns"] = [name for name in columns if name not in hidden]
        for row in rows:
            for name in hidden:
                row.pop(name, None)
    return result


@knowledge_read
def query_knowledge(
    ws: hb.HeavenBase,
    db_id: str,
    entity: str,
    where: dict[str, Any] | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Return knowledge-base records matching an exact filter.

    The structured counterpart to the top-k similarity readers above: same records, but
    filtered and paged in stable entity-id order instead of ranked by cosine distance.
    The extra fetched row detects a partial page; next_args reaches remaining records.

    Args:
        ws: Workspace holding this database's knowledge.
        db_id: The only database whose knowledge this call can read.
        entity: Friendly entity name; one of :data:`QUERY_ENTITIES`.
        where: Mongo-style filter mapping over that entity's own fields, or ``None``.
        limit: Caller's row cap, clamped into ``1 .. QUERY_LIMIT_MAX``.
        offset: Non-negative offset into the ordered exact matches.

    Returns:
        dict[str, Any]: Matching rows with embedding fields stripped and ids renamed,
        plus returned/offset/limit, truncated/complete and next_args metadata.

    Raises:
        ValueError: ``entity`` names no known entity type, or ``where`` filters a field that
            entity does not have; both messages list the valid names.
    """
    n = max(1, min(int(limit), QUERY_LIMIT_MAX))
    offset = int(offset)
    records = query_records(
        ws, QUERY_ENTITIES, entity, where=where, limit=n + 1,
        limit_max=QUERY_LIMIT_MAX + 1, scope=("db_id", db_id), offset=offset,
    )
    more = len(records) > n
    rows = records[:n]
    if (entity or "").strip().lower() == "enum_value":
        from ..knowledge_provenance import annotate_enum_rows
        annotate_enum_rows(ws, db_id, rows)
    elif (entity or "").strip().lower() == "table":
        from ..knowledge_provenance import table_row_count, qualify_table_observations
        for row in rows:
            qualify_table_observations(row)
            if "n_rows" in row:
                row["n_rows"] = table_row_count(row)
    elif (entity or "").strip().lower() == "column":
        from ..knowledge_provenance import qualify_column_observations
        for row in rows:
            qualify_column_observations(row)
    elif (entity or "").strip().lower() == "rule":
        for row in rows:
            if rule_owner(row.get("tags")):
                row["saved_by_user"] = True
                row["personal_identity"] = personal_rule_identity(row, ws)
    return {"rows": rows, "offset": offset, "limit": n, "returned": len(rows),
            "truncated": more, "complete": offset == 0 and not more,
            "next_args": {"db_id": db_id, "entity": entity, "where": where or {},
                          "limit": n, "offset": offset + len(rows)} if more else None}


# Log an empty vocabulary once per database, not once per business request.
_EMPTY_SYNONYM_REPORTED: set[str] = set()


def _no_synonyms(db_id: str) -> None:
    """Report, once per db_id, that this database has no synonym rows at all.

    Distinguish an unpopulated vocabulary from a populated store that simply has
    no matching synonym. A thread race can at worst print this diagnostic twice.
    """
    if db_id in _EMPTY_SYNONYM_REPORTED:
        return
    _EMPTY_SYNONYM_REPORTED.add(db_id)
    print(f"[knowledge] resolve_synonyms found ZERO synonyms for db={db_id!r} — every question "
          f"on this database is returned VERBATIM, so expand_synonyms is a no-op here. "
          f"save_synonym is the only writer of this table. Reported once per database.",
          file=sys.stderr, flush=True)


@knowledge_read
def resolve_synonyms(
    ws: hb.HeavenBase,
    db_id: str,
    text: str,
) -> str:
    """
    Replace known synonyms in a natural language query with their canonical names.
    Simple string substitution pass before SQL generation.

    A database with no stored synonyms gets ``text`` back unchanged and is reported once on
    stderr by :func:`_no_synonyms`; the return value is unaffected either way.
    """
    synonyms = (
        ws.query(SynonymEntity)
        .where({"db_id": {"$eq": db_id}})
        .select("synonym", "canonical")
        .execute()
        .rows()
    )
    if not synonyms:
        _no_synonyms(db_id)
    for s in synonyms:
        text = text.replace(s["synonym"], s["canonical"])
    return text
