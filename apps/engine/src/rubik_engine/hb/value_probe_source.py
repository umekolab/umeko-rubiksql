"""Native value probes inside the asking source's existing relation scope.

Only existing MySQL single-column FULLTEXT indexes are used. Elasticsearch text
and untokenized string probes use the same source runtime's closed read-only HTTP
operation list, with server execution and collection limits. No index or customer
schema is created or altered. Other SQL probes use the normal guarded query
callback supplied by main_runtime; these hits are spelling candidates.
"""
from __future__ import annotations

import math
import time

from rubiksql_hb.identifiers import RelationIdentifier
from rubiksql_hb.redaction import public_error_text


def _scope(source, row):
    relation = RelationIdentifier.from_stable_id(row["table_name"])
    if not source.match_visible(row["table_name"]):
        raise PermissionError("value probe relation is outside the current source scope")
    if not isinstance(row.get("name"), str) or not row["name"]:
        raise ValueError("value probe requires a source column")
    return relation


def _mysql_fulltext(source, relation, column, seconds):
    import sqlalchemy as sa

    cache = getattr(source, "_value_probe_fulltext", None)
    if cache is None:
        source._value_probe_fulltext = cache = {}
    key = (relation.schema, relation.relation)
    if key not in cache:
        # The normal source inspector retains TLS/auth. The trusted table comes
        # from permitted KB column metadata, never from unparsed caller SQL.
        with source._handle.statement_timeout(seconds):
            indexes = sa.inspect(source._handle.engine).get_indexes(relation.relation, schema=relation.schema)
        cache[key] = {tuple(index.get("column_names") or ()) for index in indexes
                      if str((index.get("dialect_options") or {}).get("mysql_prefix") or index.get("type") or "").upper() == "FULLTEXT"}
    return (column,) in cache[key]


def literal_probe_sql(source, row, keyword, top_k):
    """Build ES literal pattern syntax without an unnecessary ESCAPE clause.

    Plain LIKE has no escape character in X-Pack SQL. For literal %/_ use RLIKE,
    escaping its finite automaton metacharacters, so those characters stay data.
    Other source kinds return None and retain the core's existing SQL builder.
    """
    if source.kind != "elasticsearch":
        return None
    from sqlglot import exp

    relation = _scope(source, row)
    runtime = getattr(getattr(source, "_handle", None), "runtime", None)
    flavor = getattr(runtime, "flavor_name", None)
    if not flavor:
        conn = getattr(getattr(source, "spec", None), "connection", None) or {}
        flavor = conn.get("sql_flavor_resolved") or conn.get("sql_flavor") or "xpack"
        if flavor == "auto":
            flavor = "xpack"
    dialect = "trino" if flavor == "xpack" else "hive"
    table = relation.to_sql(dialect)
    column = exp.Identifier(this=row["name"], quoted=True).sql(dialect=dialect)
    if "%" in keyword or "_" in keyword:
        special = frozenset('.?+*|{}[]()"\\#@&<>~')
        escaped = "".join("\\" + char if char in special else char for char in keyword)
        pattern = exp.Literal.string(".*" + escaped + ".*").sql(dialect=dialect)
        condition = f"{column} RLIKE {pattern}"
    else:
        pattern = exp.Literal.string("%" + keyword + "%").sql(dialect=dialect)
        condition = f"{column} LIKE {pattern}"
    return f"SELECT DISTINCT {column} AS v FROM {table} WHERE {condition} LIMIT {int(top_k)}"


def probe_value(source, column_row, keyword, top_k, timeout_sec, *, query):
    """Return {rows:[{v}], via, method,...}; None means use literal SQL fallback.

    ``query`` is the host's existing guarded exec_sql callback, including its
    relation scope and real timeout. Native search is not substring equivalence;
    the returned ``via`` must be kept in the model-visible candidate evidence.
    ES never falls back to SQL here: both its native text and literal string
    requests carry timeout/terminate_after, without requiring cancel privileges.
    """
    if isinstance(timeout_sec, bool) or not math.isfinite(float(timeout_sec)) or timeout_sec <= 0:
        raise ValueError("value probe timeout must be positive and finite")
    relation = _scope(source, column_row)
    seconds = min(float(timeout_sec), float(source.sql_timeout_s))
    started = time.monotonic()
    try:
        if source.kind == "mysql":
            if not _mysql_fulltext(source, relation, column_row["name"], seconds):
                return None
            remaining = seconds - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError("FULLTEXT capability lookup exhausted the value probe budget")
            from sqlglot import exp
            column = exp.Identifier(this=column_row["name"], quoted=True).sql(dialect="mysql")
            text = exp.Literal.string(keyword).sql(dialect="mysql")
            table = relation.to_sql("hive")
            sql = f"SELECT DISTINCT {column} AS v FROM {table} WHERE MATCH({column}) AGAINST ({text} IN NATURAL LANGUAGE MODE) LIMIT {int(top_k)}"
            result = query(sql, timeout_sec=remaining)
            return {**result, "via": "fulltext", "method": "mysql_existing_fulltext"}
        if source.kind != "elasticsearch":
            return None
        from .database.elasticsearch.client import LiteralRequest, MatchRequest, Op, _failed_shards, flatten_source
        from .database.elasticsearch.dbapi import cancel_tasks

        runtime = source._handle.runtime
        datatype = (column_row.get("datatype_orig") or "").upper()
        native_text = datatype in {"TEXT", "MATCH_ONLY_TEXT", "SEARCH_AS_YOU_TYPE"}
        if not native_text and not (datatype in {"KEYWORD", "CONSTANT_KEYWORD", "WILDCARD", "STRING"}
                                    or "CHAR" in datatype):
            # Avoid SQL LIKE fallback: SQL plugins do not consistently expose
            # search timeout/terminate_after. Unsupported categorical types are
            # explicitly unscanned instead of running an unbounded probe.
            return {"rows": [], "skipped": "unsupported_bounded_literal_probe_type"}
        # Cancellation is additional protection when the account can already
        # obtain it. MRS short-circuits inside confirm_cancel_capability, and a
        # denied/unknown result never prevents this bounded search.
        confirm = getattr(runtime, "confirm_cancel_capability", None)
        remaining = seconds - (time.monotonic() - started)
        confirm_budget = min(2.0, max(0.0, remaining / 5))
        if runtime.can_cancel is None and callable(confirm) and confirm_budget >= 0.1:
            confirm(confirm_budget)
        seconds -= time.monotonic() - started
        if seconds <= 0:
            raise TimeoutError("Elasticsearch value probe budget exhausted")
        limit = max(1, min(int(top_k), 1000))
        client = runtime.client()
        opaque = runtime.next_opaque_id()
        try:
            request = MatchRequest if native_text else LiteralRequest
            data = client.call(Op.SEARCH_MATCH if native_text else Op.SEARCH_LITERAL, index=relation.relation,
                               body=request(column_row["name"], keyword, limit, seconds),
                               timeout_s=seconds, opaque_id=opaque).body or {}
            if data.get("timed_out"):
                raise TimeoutError("Elasticsearch native text probe timed out")
            if _failed_shards(data):
                raise RuntimeError("Elasticsearch value probe returned partial shard results")
            hits = (data.get("hits") or {}).get("hits") or []
            values = []
            seen = set()
            for hit in hits:
                value = flatten_source(hit.get("_source") or {}, column_row["name"])
                for stored in value if isinstance(value, list) else [value]:
                    if (isinstance(stored, str) and stored not in seen
                            and (native_text or keyword in stored)):
                        values.append({"v": stored})
                        seen.add(stored)
            return {"rows": values[:limit], "truncated": data.get("terminated_early") is True or len(hits) >= limit,
                    "via": "match" if native_text else "substring",
                    "method": "elasticsearch_native_text_match" if native_text else "elasticsearch_native_literal"}
        except Exception as exc:
            from .database.elasticsearch.errors import EsError, classify
            if runtime.can_cancel is True and (isinstance(exc, TimeoutError) or (
                    isinstance(exc, EsError) and classify(exc, runtime.flavor_name) == "timeout")):
                cancel_tasks(client, opaque, strict=True)
            raise
        finally:
            client.close()
    except Exception as exc:
        return {"error": public_error_text(exc, secrets=source._handle.secrets), "rows": []}
