"""Schema query tools: db_info, tab_info, col_info, fuzzy_enum, fd_check."""
from __future__ import annotations

import os
import re
import time
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any
import heavenbase as hb
import sqlalchemy as sa
from ..knowledge_generation import knowledge_read
from ..knowledge_provenance import qualify_column_observations, qualify_table_observations, table_row_count
from ..retrieval import search_vectors
from ..schema import ColumnEntity, DatabaseEntity, EnumValueEntity, TableEntity
from .sql import _engine, _quote_ident

if TYPE_CHECKING:
    from ..profile_runtime import ActiveProfileView

#: Columns one empty-pool probe may scan, and rows it may read per column. A LIKE has no index
#: to use, so each column costs a scan; the cap keeps a miss on a wide schema bounded instead of
#: turning one tool call into a full-database sweep.
_PROBE_MAX_COLS = 3
_PROBE_TIMEOUT_SEC = 5.0


def _probe_limits():
    columns = int(os.environ.get("RUBIKSQL_VALUE_PROBE_MAX_COLUMNS", _PROBE_MAX_COLS))
    seconds = float(os.environ.get("RUBIKSQL_VALUE_PROBE_TIMEOUT_SECONDS", _PROBE_TIMEOUT_SEC))
    if columns < 1 or not 0 < seconds < float("inf"):
        raise ValueError("value probe limits must be positive and finite")
    return columns, seconds


def _column_from_sample(row: dict[str, Any]) -> bool:
    metadata = row.get("knowledge_metadata") or {}
    sampling = (row.get("profile_metrics") or {}).get("sampling") or {}
    return bool(row.get("from_sample") or metadata.get("enum_from_sample")
                or sampling.get("sampled") or sampling.get("exact") is False)


def _live_value_probe(ws, db_id, keyword, tables, cols, top_k, *, query, dialect="sqlite", catalog=None, column_rows=None,
                      indexed_columns=None, sampled_columns=(), rank_columns=None, native_probe=None, probe_sql=None):
    """Bounded literal search through the caller's normal read-only executor.

    Report attempted, failed and omitted columns separately: a partial search cannot
    establish absence. No cardinality or value-length restriction applies here.
    """
    from difflib import SequenceMatcher
    from sqlglot import exp
    from ..identifiers import RelationIdentifier

    max_columns, seconds = _probe_limits()
    deadline = time.monotonic() + seconds
    report = {"scanned_columns": [], "failed_columns": [], "unscanned_columns": [], "queries": [],
              "column_limit": max_columns, "scan_start_budget_seconds": seconds,
              "timeout_scope": "Remaining round deadline reaches statement timeout/client cancellation, including fetch."}
    try:
        rows = column_rows if column_rows is not None else ws.query(ColumnEntity).where({"db_id": {"$eq": db_id}}).execute().rows()
    except Exception:
        report["scope_error"] = "column_metadata_unavailable"
        return [], report
    scope = [r for r in rows if not r.get("disabled")
             and (r.get("datatype_anno") == "CATEGORICAL"
                  or any(t in (r.get("datatype_orig") or "").upper()
                         for t in ("CHAR", "TEXT", "STRING", "CLOB")))
             and (not tables or r["table_name"] in tables)
             and (not cols or r["name"] in cols)]
    complete = (set(indexed_columns) - set(sampled_columns)) if indexed_columns is not None else set()
    report["fully_indexed_columns_skipped"] = sum((row["table_name"], row["name"]) in complete for row in scope)
    scope = [row for row in scope if (row["table_name"], row["name"]) not in complete]
    if rank_columns is not None and scope:
        scope = rank_columns(scope)
    default_escape = dialect in {"hive", "clickhouse"}
    if default_escape:
        escaped = keyword.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    else:
        escaped = keyword.replace("!", "!!").replace("%", "!%").replace("_", "!_")
    hits = []
    for index, row in enumerate(scope):
        identity = {"table_name": row["table_name"], "col_name": row["name"]}
        remaining = deadline - time.monotonic()
        reason = ("column_limit" if index >= max_columns else
                  "time_budget" if remaining <= 0 else "result_limit" if len(hits) >= top_k else "")
        if reason:
            report["unscanned_columns"].append({**identity, "reason": reason})
            continue
        query_started = time.perf_counter()
        query_record = {**identity, "remaining_seconds": remaining, "method": "like", "error": False}
        try:
            result = native_probe(row, keyword, top_k, max(0.001, remaining)) if native_probe is not None else None
            if result is not None and result.get("skipped"):
                query_record["method"] = "skipped"
                report["unscanned_columns"].append({**identity, "reason": result["skipped"]})
                continue
            if result is None:
                sql = probe_sql(row, keyword, top_k) if probe_sql is not None else None
                if sql is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        report["unscanned_columns"].append({**identity, "reason": "time_budget"})
                        continue
                    result = query(sql, timeout_sec=remaining)
            if result is None:
                relation = RelationIdentifier.from_stable_id(row["table_name"])
                table = exp.Table(this=exp.Identifier(this=relation.relation, quoted=True))
                if relation.schema:
                    table.set("db", exp.Identifier(this=relation.schema, quoted=True))
                if catalog and relation.schema:
                    table.set("catalog", exp.Identifier(this=catalog, quoted=True))
                col = exp.Column(this=exp.Identifier(this=row["name"], quoted=True))
                condition = exp.Like(this=col.copy(), expression=exp.Literal.string(f"%{escaped}%"))
                if not default_escape:
                    condition = exp.Escape(this=condition, expression=exp.Literal.string("!"))
                sql = exp.select(col.as_("v")).distinct().from_(table).where(condition).limit(top_k).sql(dialect=dialect)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    report["unscanned_columns"].append({**identity, "reason": "time_budget"})
                    continue
                result = query(sql, timeout_sec=remaining)
            if result.get("error"):
                query_record["error"] = True
                report["failed_columns"].append({**identity, "reason": "query_failed"})
                continue
            query_record["method"] = result.get("method", "like")
            report["scanned_columns"].append(identity)
            if result.get("truncated"):
                report.setdefault("truncated_columns", []).append(identity)
            for found in result.get("rows", []):
                val = next(iter(found.values()), None)
                if val is not None:
                    value = str(val)
                    hits.append({**identity, "value": value, "via": result.get("via", "substring"), "from_sample": False,
                                 "score": round(SequenceMatcher(None, keyword.lower(), value.lower()).ratio(), 4)})
        except Exception:
            query_record["error"] = True
            report["failed_columns"].append({**identity, "reason": "query_failed"})
        finally:
            query_record["elapsed_ms"] = (time.perf_counter() - query_started) * 1000
            report["queries"].append(query_record)
    hits.sort(key=lambda r: (-r["score"], r["table_name"], r["col_name"], r["value"]))
    return hits[:top_k], report


def _probe_values(url: str, ws: hb.HeavenBase, db_id: str, keyword: str,
                  tables: set[str], cols: set[str], top_k: int) -> list[dict[str, Any]]:
    """Read candidate cell values straight from the database, for columns with no stored enum.

    ``EnumValueEntity`` only holds columns with at most 100 distinct values (see
    ``register.register_database``), so every high-cardinality column — the fact table's name
    columns, which are what a question usually points at — has an empty pool and no amount of
    vector search can find anything in it. This reads the live table instead: a bounded
    ``LIKE '%keyword%'`` over the same CATEGORICAL columns the indexer considered, on the
    read-only engine every other tool here uses.

    It buys coverage, not semantics. A literal probe cannot cross ``已发货`` → ``shipped``; that
    jump needs the embedding, and the columns where it is needed are low-cardinality and thus
    already indexed. The two paths are complementary, which is why this one runs only when the
    indexed path came back with nothing.

    Args:
        url (str): SQLAlchemy URL of the business database. ``_engine`` forces read-only.
        ws (hb.HeavenBase): Workspace holding this database's ``ColumnEntity`` rows.
        db_id (str): Database to scope to.
        keyword (str): The term to look for, matched as a substring, case-insensitively.
        tables (set[str]): Restrict to these tables; empty means any.
        cols (set[str]): Restrict to these columns; empty means any.
        top_k (int): Stop once this many values have been collected.

    Returns:
        list[dict[str, Any]]: ``{table_name, col_name, value, score, via}`` per hit, best first,
        where ``score`` is string similarity to the keyword and ``via`` is ``"substring"`` so the
        caller can see these did not come from the vector index. Empty when nothing matched, the
        schema has no categorical column in scope, or the database cannot be read — a probe that
        fails must degrade to the old empty answer, never to an exception.
    """
    from difflib import SequenceMatcher

    try:
        rows = ws.query(ColumnEntity).where({"db_id": {"$eq": db_id}}).execute().rows()
    except Exception:                                            # noqa: BLE001
        return []
    scope = [(r["table_name"], r["name"]) for r in rows
             if (r.get("datatype_anno") == "CATEGORICAL")
             and (not tables or r["table_name"] in tables)
             and (not cols or r["name"] in cols)]
    if not scope:
        return []

    # LIKE's own wildcards have to be neutralised or a keyword containing % or _ silently
    # matches far more than the model asked for.
    esc = keyword.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    out: list[dict[str, Any]] = []
    try:
        engine = _engine(url)
        with engine.connect() as conn:
            for table, col in scope[:_PROBE_MAX_COLS]:
                try:
                    found = conn.execute(sa.text(
                        f"SELECT DISTINCT {_quote_ident(col)} AS v FROM {_quote_ident(table)} "
                        f"WHERE {_quote_ident(col)} LIKE :kw ESCAPE '\\' LIMIT :lim"
                    ), {"kw": f"%{esc}%", "lim": top_k}).fetchall()
                except Exception:                                # noqa: BLE001
                    continue                                     # one unreadable column, not a failure
                for (val,) in found:
                    if val is None:
                        continue
                    out.append({
                        "table_name": table, "col_name": col, "value": str(val),
                        "score": round(SequenceMatcher(None, keyword.lower(),
                                                       str(val).lower()).ratio(), 4),
                        "via": "substring",
                    })
                if len(out) >= top_k:
                    break
    except Exception:                                            # noqa: BLE001
        return []
    # Ties on `score` are broken by (table, col, value) so repeated calls agree with each other;
    # DISTINCT gives no order guarantee and the caller compares these lists across processes.
    out.sort(key=lambda x: (-x["score"], x["table_name"], x["col_name"], x["value"]))
    return out[:top_k]


def _col_row(c: dict) -> dict:
    """Strip internal fields from a column record for agent consumption."""
    return {
        "name":     c["name"],
        "type":     c.get("datatype_orig", ""),
        "is_pk":    c.get("is_pk", False),
        "fk_ref":   c.get("fk_ref", "") or "",
        "desc":     c.get("desc", "") or "",
        **({"personal_description": c["personal_description"]} if c.get("personal_description") else {}),
    }


_BRIEF_CAP = 160
_BRIEF_MARK = " …(full: get_tab_info)"
_MEANING_LABEL = "Meaning (on conflict, trust above): "
#: Workspaces built before 2026-08-06 store the long-form label; serving swaps it for the
#: short one so an old sandbox reads like a new build until its knowledge is rebuilt.
_LEGACY_MEANING_HEADER = ("Meaning (auto-generated summary; if it conflicts with the "
                          "description above, trust the description): ")


def _brief_doc(doc: str) -> str:
    """User ruling (08-06): serve the stored bytes — parts keep their stored newlines, the
    label lives in storage, and the only surgery is the length cut, backed off to the last
    whole word because a truncated "USD" reads as the different word "US".
    """
    doc = (doc or "").strip().replace(_LEGACY_MEANING_HEADER, _MEANING_LABEL)
    if len(doc) <= _BRIEF_CAP:
        return doc
    cut = doc[:_BRIEF_CAP]
    if not cut[-1].isspace() and not doc[_BRIEF_CAP].isspace():
        m = re.match(r"[\s\S]*\s", cut)
        if m:
            cut = m.group(0)
    return cut.rstrip() + _BRIEF_MARK


def _table_desc(row: dict) -> str:
    """Compose the served table description: official docs + LLM profile."""
    doc = (row.get("desc") or "").strip()
    prof = (row.get("profile_desc") or "").strip()
    if doc and prof:
        return f"{doc} — {prof}"
    return doc or prof



@knowledge_read
def db_info(ws: hb.HeavenBase, db_id: str) -> dict[str, Any]:
    """Full schema: all tables with column names, types, PK/FK, and semantic desc.
    Sufficient to write SQL. Does NOT include profile_desc — use get_col_info for that."""
    tables = (
        ws.query(TableEntity)
        .where({"db_id": {"$eq": db_id}, "disabled": {"$eq": False}})
        .select("name", "desc", "profile_desc", "n_rows", "pks", "knowledge_metadata")
        .execute()
        .rows()
    )
    if not tables:
        return {"error": f"No schema found for db_id='{db_id}'"}

    result = []
    for t in tables:
        t = qualify_table_observations(t)
        cols = (
            ws.query(ColumnEntity)
            .where({"db_id": {"$eq": db_id}, "table_name": {"$eq": t["name"]}, "disabled": {"$eq": False}})
            .select("name", "datatype_orig", "is_pk", "fk_ref", "desc")
            .execute()
            .rows()
        )
        # Brief 是生产唯一形态(08-06 打平): 列文档一律地图化,全文在 get_tab_info。
        col_rows = [_col_row(c) for c in cols]
        for c in col_rows:
            full = c["desc"]
            c["desc"] = _brief_doc(full)
            if c["desc"] != full:
                # An abbreviated row cannot establish delivery of the own text.
                c.pop("personal_description", None)
        result.append({
            "table":   t["name"],
            # Served desc composes the two layers, mirroring how a reader wants them:
            # official docs first, LLM profile appended. Either alone serves as-is.
            "desc":    _table_desc(t),
            "n_rows":  table_row_count(t),
            "pks":     t.get("pks", []),
            "columns": col_rows,
            **({"personal_description": t["personal_description"]} if t.get("personal_description") else {}),
        })
    out: dict[str, Any] = {"db_id": db_id, "tables": result}
    # Database-level overview (cross-table disambiguation, grain map). Added only when a
    # profile exists, so databases without one keep today's byte-identical payload.
    try:
        overview_rows = (
            ws.query(DatabaseEntity)
            .where({"db_id": {"$eq": db_id}})
            .select("profile_desc")
            .execute()
            .rows()
        )
    except Exception:  # noqa: BLE001 — a pre-DatabaseEntity workspace that could not be
        # migrated (e.g. opened read-only) must degrade to "no overview", never break
        # get_db_info for the whole database.
        overview_rows = []
    overview = (overview_rows[0].get("profile_desc") or "").strip() if overview_rows else ""
    if overview:
        out["overview"] = overview
    return out


@knowledge_read
def tab_info(ws: hb.HeavenBase, db_id: str, table_name: str) -> dict[str, Any]:
    """Single-table variant of get_db_info. Use when you only need one table's schema."""
    tables = (
        ws.query(TableEntity)
        .where({"db_id": {"$eq": db_id}, "name": {"$eq": table_name}})
        .select("name", "desc", "profile_desc", "n_rows", "pks", "knowledge_metadata")
        .execute()
        .rows()
    )
    if not tables:
        return {"error": f"Table '{table_name}' not found in db_id='{db_id}'"}

    t = qualify_table_observations(tables[0])
    cols = (
        ws.query(ColumnEntity)
        .where({"db_id": {"$eq": db_id}, "table_name": {"$eq": table_name}, "disabled": {"$eq": False}})
        .select("name", "datatype_orig", "is_pk", "fk_ref", "desc")
        .execute()
        .rows()
    )
    return {
        "table":   t["name"],
        "desc":    _table_desc(t),
        "n_rows":  table_row_count(t),
        "pks":     t.get("pks", []),
        "columns": [_col_row(c) for c in cols],
        **({"personal_description": t["personal_description"]} if t.get("personal_description") else {}),
    }


def _fuzzy_suggest(candidates: list[str], query: str, top_k: int = 3, thres: float = 0.3) -> list[str]:
    from difflib import SequenceMatcher
    scored = [(c, SequenceMatcher(None, query.lower(), c.lower()).ratio()) for c in candidates]
    return [c for c, s in sorted(scored, key=lambda x: -x[1]) if s >= thres][:top_k]


@knowledge_read
def col_info(
    ws: hb.HeavenBase,
    db_id: str,
    table_name: str,
    col_name: str = "",
    *,
    active_profile: ActiveProfileView | None = None,
) -> Any:
    """Column profile_desc only (value formats, nulls, ranges, sentinels). Structural fields
    (type, PK, FK, desc) are in get_db_info / get_tab_info — not repeated here.

    Measured lines (Values / Range / NULL / Rows / Docs-vs-data) are executed facts — where the
    documented text disagrees with them, trust the measurement. The standing rule is stated ONCE
    to the model, in the served ``get_col_info`` description (``server.py``, pinned by
    ``tests/mcp_contract_baseline.json``); this docstring mirrors it for the Python caller,
    which reads the profile through this function instead.

    - col_name omitted or "": return profile_desc for every column in the table
    - col_name provided: return profile_desc for that single column (fuzzy name correction built in)
    - active_profile provided: keep its sealed text/version as profile_desc; expose
      newer unsealed enrichment separately as maintenance_profile, never relabel it
      as evidence from that snapshot.
    """
    def catalog_rows(entity, fields, **filters):
        reader = getattr(ws, "catalog_rows", None)
        if callable(reader):
            return reader(entity, db_id, fields, **filters)
        where = {"db_id": {"$eq": db_id}, **{key: {"$eq": value} for key, value in filters.items()}}
        return ws.query(entity).where(where).select(*fields).execute().rows()

    # Exact names do not require loading every visible table/column name.
    exact_table = catalog_rows(TableEntity, ["name"], name=table_name)
    msgs = []
    resolved_table = table_name
    if not exact_table:
        name_reader = getattr(ws, "visible_table_names", None)
        all_tables = name_reader(db_id) if callable(name_reader) else None
        if all_tables is None:
            all_tables = [row["name"] for row in catalog_rows(TableEntity, ["name"])]
        suggestions = _fuzzy_suggest(all_tables, table_name)
        if not suggestions:
            closest = _fuzzy_suggest(all_tables, table_name, top_k=10, thres=0.0)
            return {"error": f"Table '{table_name}' not found in db_id='{db_id}'. "
                    f"Available: {closest} (total: {len(all_tables)}). "
                    "Use get_db_info to browse visible tables."}
        resolved_table = suggestions[0]
        msgs.append(f"Table '{table_name}' not found. Closest match: '{resolved_table}'.")

    # no col_name → return profile_desc for all columns in the table
    if not col_name:
        cols = catalog_rows(ColumnEntity, ["name", "profile_desc", "profile_metrics"],
                            table_name=resolved_table, disabled=False)
        cols = [qualify_column_observations(c) for c in cols]
        if active_profile is None:
            profile_rows = [
                {"name": c["name"], "profile_desc": c.get("profile_desc") or ""}
                for c in cols
            ]
        else:
            profile_rows = []
            for column in cols:
                active = active_profile.profile_for(resolved_table, column["name"])
                item = {
                        "name": column["name"],
                        "profile_desc": "" if active is None else active.profile_text,
                }
                if column.get("profile_metrics"):
                    item["maintenance_profile"] = {
                        "observation": "maintenance_unsealed",
                        "text": column.get("profile_desc") or "",
                    }
                profile_rows.append(item)
        result: Any = {
            "table": resolved_table,
            "columns": profile_rows,
        }
        if active_profile is not None:
            result["profile_version"] = active_profile.version_id
            result["snapshot_id"] = active_profile.snapshot_id
        if msgs:
            result["warnings"] = msgs
        return result

    # specific col_name → resolve with fuzzy correction
    cols = catalog_rows(ColumnEntity, ["name", "table_name", "profile_desc", "profile_metrics"],
                        table_name=resolved_table, name=col_name)
    resolved_col = col_name
    if not cols:
        all_cols = [row["name"] for row in catalog_rows(ColumnEntity, ["name"], table_name=resolved_table)]
        suggestions = _fuzzy_suggest(all_cols, col_name)
        if not suggestions:
            return {"error": f"Column '{col_name}' not found in '{resolved_table}'. Available: {all_cols}"}
        resolved_col = suggestions[0]
        msgs.append(f"Column '{col_name}' not found. Closest match: '{resolved_col}'.")
        cols = catalog_rows(ColumnEntity, ["name", "table_name", "profile_desc", "profile_metrics"],
                            table_name=resolved_table, name=resolved_col)
    if not cols:
        return {"error": f"Column '{resolved_col}' not found in '{resolved_table}'"}
    c = qualify_column_observations(cols[0])
    active = (
        None
        if active_profile is None
        else active_profile.profile_for(resolved_table, c["name"])
    )
    result = {
        "name": c["name"],
        "table_name": c["table_name"],
        "profile_desc": (
            c.get("profile_desc") or ""
            if active_profile is None
            else "" if active is None else active.profile_text
        ),
    }
    if active_profile is not None:
        result["profile_version"] = active_profile.version_id
        result["snapshot_id"] = active_profile.snapshot_id
        if c.get("profile_metrics"):
            result["maintenance_profile"] = {
                "observation": "maintenance_unsealed", "text": c.get("profile_desc") or "",
            }
    if msgs:
        result = {"warnings": msgs, **result}
    return result


#: A pure-glyph stored value ('∞', '=', '#', '+') has no spelling to match, so the hybrid
#: score's string term is a flat penalty carrying zero signal: max hybrid = 0.6×cos, and the
#: 0.45 floor then demands cos ≥ 0.75 — nearly impossible. Measured on the 08-06 full run:
#: the toxicology bond family (double/single/triple bond → '=', '-', '#') burned 91
#: search_values calls for zero results while '=' sat in the pool at cos 0.479. Such values
#: score by pure cosine instead, over their own slightly lower floor (symbols are rare, so
#: the noise risk of 0.40 is small; '#' measured 0.415). Digits and letters are NOT symbols —
#: "infinite" must not surface '1' (cos 0.49) just because its string term is also zero.
_SYMBOL_THRES = 0.40


def _is_symbol_value(value: str) -> bool:
    """True when the value contains no ASCII letter or digit anywhere ('∞', '=', '*²')."""
    return bool(value) and not any(c.isascii() and c.isalnum() for c in value)


@knowledge_read
def fuzzy_enum_values(
    ws: hb.HeavenBase,
    db_id: str,
    keyword: str,
    table_names: list[str] | None = None,
    col_names: list[str] | None = None,
    top_k: int = 10,
    thres: float = 0.45,
    alpha: float = 0.4,
    strong: float = 0.75,
    url: str | None = None,
    value_query=None,
    dialect: str = "sqlite",
    catalog: str | None = None,
    value_index=None,
    read_guard=None,
    timings: dict[str, float] | None = None,
    probe_rank=None,
    native_probe=None,
    probe_sql=None,
) -> dict[str, Any]:
    """
    Vector-search actual cell values (enum values) to find which values in the
    database semantically match the given keyword.

    Hybrid score = alpha * string_similarity + (1 - alpha) * vector_cosine, in [0, 1];
    1.0 ≈ exact. Matches below `thres` are dropped. If the best score is below `strong`,
    the result carries strong_match=False plus a note so the
    caller falls back to get_col_info + direct SQL instead of trusting a weak hit.

    When a read-only source is available, also perform a bounded literal `LIKE` read
    even if another indexed column already matched. This covers columns missing from the
    index due to cardinality, long values or sampling. `matches` carries entries tagged
    `via="substring"`. Those are candidate spellings found by containment, not by meaning.

    Returns {strong_match, best_score, matches:[{table_name, col_name, value, score,
    semantic_score, spelling_score}], note?}.
    """
    from difflib import SequenceMatcher
    from ..embedding import embed

    timings = timings if timings is not None else {}
    guard = read_guard or (lambda phase: nullcontext())
    call_started = time.perf_counter()

    # The ×10 oversample is the rerank pool, not an index workaround: the hybrid score below
    # can promote a weak vector match with a strong string match, so the vector stage has to
    # hand down more than top_k rows. HB applies the complete structured filter
    # before exact Top-K; Rubik owns only the subsequent spelling/semantic blend.
    tables = set(table_names or ())
    cols = set(col_names or ())
    filters: list[dict[str, Any]] = []
    if tables:
        filters.append({"table_name": {"$in": sorted(tables)}})
    if cols:
        filters.append({"col_name": {"$in": sorted(cols)}})
    where: dict[str, Any] | None
    if len(filters) == 1:
        where = filters[0]
    elif filters:
        where = {"$and": filters}
    else:
        where = None
    phase_started = time.perf_counter()
    query_vector = embed(keyword)
    embedded_at = time.perf_counter()
    if value_index is not None:
        candidates = value_index.search(db_id, query_vector, top_k * 10, tables, cols)
    else:
        with guard("vector"):
            candidates = search_vectors(ws, EnumValueEntity, db_id, "value_vec",
                                        query_vector, top_k * 10, where=where)
    timings["embedding_ms"] = (embedded_at - phase_started) * 1000
    timings["search_vectors_ms"] = (time.perf_counter() - embedded_at) * 1000
    phase_started = time.perf_counter()
    try:
        if value_index is not None:
            column_rows = value_index.columns(db_id)
        else:
            with guard("columns"):
                column_rows = ws.query(ColumnEntity).where({"db_id": {"$eq": db_id}}).execute().rows()
    except Exception:
        column_rows = []
    timings["column_read_ms"] = (time.perf_counter() - phase_started) * 1000
    sampled_columns = {(r["table_name"], r["name"]) for r in column_rows if _column_from_sample(r)}
    # Search candidates are Top-K, so they cannot establish which entire columns
    # have no index. Read just stored enum column identities for that statement.
    phase_started = time.perf_counter()
    try:
        if value_index is not None:
            enum_columns = value_index.identities(db_id)
        else:
            with guard("enum_identities"):
                enum_columns = (ws.query(EnumValueEntity).where({"db_id": {"$eq": db_id}})
                                .select("table_name", "col_name").execute().rows())
        indexed_columns = {(r["table_name"], r["col_name"]) for r in enum_columns}
    except Exception:
        indexed_columns = None
    timings["enum_identity_read_ms"] = (time.perf_counter() - phase_started) * 1000
    scoped_columns = {(r["table_name"], r["name"]) for r in column_rows
                      if not r.get("disabled") and (not tables or r["table_name"] in tables)
                      and (not cols or r["name"] in cols)}
    def identities(values):
        return [{"table_name": table, "col_name": col} for table, col in sorted(values)]

    def str_sim(a: str, b: str) -> float:
        return SequenceMatcher(None, a.lower(), b.lower()).ratio()

    phase_started = time.perf_counter()
    scored = []
    for row in candidates:
        vec = float(row.get("score") or 0.0)          # native cosine similarity
        ss  = str_sim(keyword, row["value"])
        hybrid = vec if _is_symbol_value(row["value"]) else alpha * ss + (1.0 - alpha) * vec
        scored.append({
            "table_name": row["table_name"],
            "col_name":   row["col_name"],
            "value":      row["value"],
            "score":      round(hybrid, 4),
            "semantic_score": round(vec, 4),
            "spelling_score": round(ss, 4),
            "from_sample": bool(row.get("from_sample") or
                                (row["table_name"], row["col_name"]) in sampled_columns),
        })
    # Stable sort over a deterministic input order (cosine desc, then object_id), so the
    # many ties that `round(..., 4)` manufactures resolve the same way in every process.
    scored.sort(key=lambda x: x["score"], reverse=True)
    scored = [s for s in scored
              if s["score"] >= (_SYMBOL_THRES if _is_symbol_value(s["value"]) else thres)
              ][:top_k]
    best = scored[0]["score"] if scored else 0.0

    result: dict[str, Any] = {
        "strong_match": best >= strong,
        "best_score":   round(best, 4),
        "matches":      scored,
        "from_sample": any(row["from_sample"] for row in scored),
        "not_indexed_columns": None if indexed_columns is None else identities(scoped_columns - indexed_columns),
        "incomplete_index_columns": None if indexed_columns is None else identities(scoped_columns & sampled_columns & indexed_columns),
        "index_coverage": "unknown" if indexed_columns is None else "stored_column_identities",
    }
    if best < strong:
        result["note"] = (
            f"No confident value match for {keyword!r} (best={best:.2f} < {strong}). "
            "An index miss does not prove that a value is absent: high cardinality, long values "
            "or sampling can leave values out of the index. "
            "Use get_col_info(table, col) to read the stored format, then filter directly."
        )
    timings["scoring_ms"] = (time.perf_counter() - phase_started) * 1000
    # Preserve the complete original vector output separately from additions.
    # The same snapshot is the phase-2 equivalence boundary, before either merge.
    if value_index is not None:
        result["vector_matches"] = list(scored)
        phase_started = time.perf_counter()
        literal_rows = value_index.literal(db_id, keyword, tables, cols, top_k)
        vector_identities = {(row["table_name"], row["col_name"], row["value"]) for row in scored}
        literal_hits = [{"table_name": row["table_name"], "col_name": row["col_name"], "value": row["value"],
                         "score": round(str_sim(keyword, row["value"]), 4), "via": "index_substring",
                         "from_sample": bool(row.get("from_sample") or (row["table_name"], row["col_name"]) in sampled_columns)}
                        for row in literal_rows
                        if (row["table_name"], row["col_name"], row["value"]) not in vector_identities]
        result["literal_matches"] = literal_hits
        if literal_hits:
            merged = scored + literal_hits
            merged.sort(key=lambda row: (-row["score"], row["table_name"], row["col_name"], row["value"]))
            result["matches"] = merged[:top_k]
            result["best_score"] = result["matches"][0]["score"]
            result["strong_match"] = result["best_score"] >= strong
            result["from_sample"] = any(row["from_sample"] for row in result["matches"])
            result["note"] = result.get("note", "") + " Matches tagged index_substring are literal spellings in stored values, not proof of meaning or source completeness."
        timings["index_substring_ms"] = (time.perf_counter() - phase_started) * 1000
    # A strong match in an indexed column cannot cover a different unindexed column.
    # Keep the source lookup independent of vector confidence and merge its real results.
    timings["before_probe_ms"] = (time.perf_counter() - call_started) * 1000
    if value_query or url:
        if value_query is None:
            from .sql import query_readonly
            value_query = lambda sql, timeout_sec: query_readonly(url, sql, timeout_sec=timeout_sec)
        phase_started = time.perf_counter()
        probe, report = _live_value_probe(ws, db_id, keyword, tables, cols, top_k,
                                         query=value_query, dialect=dialect, catalog=catalog, column_rows=column_rows,
                                         indexed_columns=indexed_columns, sampled_columns=sampled_columns,
                                         rank_columns=(lambda rows: probe_rank(rows, query_vector)) if probe_rank else None,
                                         native_probe=native_probe, probe_sql=probe_sql)
        timings["live_probe_ms"] = (time.perf_counter() - phase_started) * 1000
        result["probe"] = report
        result["probe_matches"] = probe
        if probe:
            existing = {(r["table_name"], r["col_name"], r["value"]) for r in probe}
            merged = probe + [r for r in result["matches"] if (r["table_name"], r["col_name"], r["value"]) not in existing]
            merged.sort(key=lambda r: (-r["score"], r["table_name"], r["col_name"], r["value"]))
            result["matches"] = merged[:top_k]
            result["best_score"] = result["matches"][0]["score"]
            result["strong_match"] = result["best_score"] >= strong
            result["note"] = (
                "Matches tagged via=substring, fulltext or match were read from the database just now "
                "using the reported lookup method: they are candidate spellings, not a confirmed answer. Pick the one "
                "the question means and verify with run_sql before relying on it."
            )
            result["from_sample"] = any(row["from_sample"] for row in result["matches"])
        result["note"] = result.get("note", "") + (
            " Probe reports scanned, failed and unscanned columns; limits or errors can leave "
            "columns unread. An index miss does not prove that a value is absent. "
            "Use table_names/col_names to search an omitted column directly."
        )
    if result["from_sample"]:
        result["note"] = result.get("note", "") + (
            " Indexed matches include values from a sample; this is not a complete value list. "
            "Use source SQL for counts, distinct values and absence claims."
        )
    if not result["matches"]:
        result["note"] = result.get("note", "") + " 不在索引里不代表不存在；未扫描列和样本外取值仍需直接查询数据源。"
    return result


def fd_check(
    url: str,
    table: str,
    x_cols: list[str],
    y_cols: list[str],
) -> dict[str, Any]:
    """
    Check whether X functionally determines Y (X → Y) in a table.

    For every distinct combination of X values, there must be exactly one
    distinct combination of Y values.  Returns holds=True if the FD holds,
    False otherwise with a count of violating X-groups.

    ``table``, ``x_cols`` and ``y_cols`` arrive from the model via the
    ``check_functional_dependency`` tool, so every identifier is quoted through
    ``_quote_ident`` (which doubles embedded quotes) before it reaches the statement, and the
    engine is the read-only one — a malformed identifier can only produce a SQL error, never
    a write. The NULL substitute is the string literal ``''``; ``""`` is a *quoted identifier*
    that only resolves to a string by SQLite's legacy double-quote fallback.
    """
    x_expr = ", ".join(_quote_ident(c) for c in x_cols)
    # Concatenate Y columns into a single comparable string
    y_concat = " || '§' || ".join(f"COALESCE(CAST({_quote_ident(c)} AS TEXT), '')" for c in y_cols)

    sql = f"""
        SELECT COUNT(*) AS violation_groups
        FROM (
            SELECT {x_expr}
            FROM {_quote_ident(table)}
            GROUP BY {x_expr}
            HAVING COUNT(DISTINCT {y_concat}) > 1
        ) t
    """
    engine = _engine(url)
    try:
        with engine.connect() as conn:
            violations = conn.execute(sa.text(sql)).scalar() or 0
    except Exception as e:
        return {"error": str(e)}
    finally:
        engine.dispose()

    holds = violations == 0
    x_str = ", ".join(x_cols)
    y_str = ", ".join(y_cols)
    return {
        "holds": holds,
        "violation_groups": violations,
        "msg": (
            f"({x_str}) → ({y_str}) holds in '{table}'"
            if holds else
            f"({x_str}) → ({y_str}) violated: {violations} X-group(s) map to multiple Y values"
        ),
    }


@knowledge_read
def fuzzy_enum(
    ws: hb.HeavenBase,
    db_id: str,
    keyword: str,
    table_names: list[str] | None = None,
    top_k: int = 10,
    include_profile: bool = False,
) -> list[dict[str, Any]]:
    """
    Vector-search column descriptions to find columns whose values likely
    match the given keyword (enum/categorical lookup).
    include_profile additionally returns each hit's empirical profile_desc
    (k-bounded — this is the search shortlist, never the whole schema).
    Ranked by HB according to the workspace's exhaustive retrieval requirement;
    there is no fallback — a broken vector store raises rather than answering from nowhere.
    """
    from ..embedding import embed
    tables = set(table_names or ())
    fields = ["object_id", "table_name", "name", "datatype_orig", "datatype_anno", "desc"]
    if include_profile:
        fields.append("profile_desc")
    rows = search_vectors(ws, ColumnEntity, db_id, "desc_vec",
        embed(keyword), top_k,
        where={"table_name": {"$in": sorted(tables)}} if tables else None)
    return [{f: row.get(f) for f in fields} for row in rows]
