"""Recorded evidence graph of a saved answer, never a model's thoughts.

Only saved run events, frames, delivered knowledge and numeric provenance are
read. SQL is parsed but never executed. An inferred edge describes a matching
reference or value, and does not establish why a model made a choice. The
graph carries data only: every explanation sentence is written by the
presentation model and checked against these records.
"""
from __future__ import annotations

import json
import re
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import wraps
from pathlib import Path

import sqlglot
from sqlglot import exp

from ..errors import NotFound
from ..storage.events import resolve_knowledge_payloads
from .number_provenance import _decode, number_provenance
from .calculation_evidence import calculation_rows


# These are search work limits, independent of request concurrency. Breadth-first
# traversal offers short recorded alternatives first; reaching a limit does not
# establish that no other FK path exists.
FK_MAX_DEPTH = 6
FK_MAX_STATES = 256
FK_MAX_ALTERNATIVES = 1
_DIALECT = ContextVar("reasoning_chain_dialect", default=None)
_ANALYSIS_ISSUES = ContextVar("reasoning_chain_analysis_issues", default=None)


def _dialect_for_kind(kind):
    return {"sqlite": "sqlite", "postgres": "postgres", "postgresql": "postgres",
            "mysql": "mysql", "mariadb": "mysql", "hive": "hive",
            "spark": "spark", "trino": "trino", "presto": "presto",
            "clickhouse": "clickhouse", "duckdb": "duckdb", "oracle": "oracle",
            "mssql": "tsql", "sqlserver": "tsql", "snowflake": "snowflake",
            "bigquery": "bigquery"}.get(str(kind or "").lower())


def _analysis_issue(part, error):
    issues = _ANALYSIS_ISSUES.get()
    if issues is not None:
        # Do not copy exception messages: parser/provider messages may contain
        # arbitrary SQL or source detail. The exact recorded SQL is kept below.
        issue = {"part": part, "error_type": type(error).__name__}
        if issue not in issues:
            issues.append(issue)


@contextmanager
def _analysis_part(part):
    """An optional explanation failing must not discard recorded run evidence."""
    try:
        yield
    except Exception as error:
        _analysis_issue(part, error)


def _analyse(default):
    """Isolate each SQL analysis and allow an observed record's own dialect."""
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            token = _DIALECT.set(kwargs.pop("dialect")) if "dialect" in kwargs else None
            try:
                return function(*args, **kwargs)
            except Exception as error:
                _analysis_issue(function.__name__, error)
                return default(*args, **kwargs) if callable(default) else deepcopy(default)
            finally:
                if token is not None:
                    _DIALECT.reset(token)
        return wrapped
    return decorate


def _chain_context(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        dialect_token = _DIALECT.set(None)
        issues_token = _ANALYSIS_ISSUES.set([])
        try:
            return function(*args, **kwargs)
        finally:
            _DIALECT.reset(dialect_token)
            _ANALYSIS_ISSUES.reset(issues_token)
    return wrapped


def _parse_one(text):
    return sqlglot.parse_one(text, read=_DIALECT.get(), error_level=sqlglot.ErrorLevel.RAISE)


def _load(value, default):
    if value is None or value == "":
        return deepcopy(default)
    if not isinstance(value, str):
        return deepcopy(value)
    try:
        return json.loads(value)
    except ValueError:
        return deepcopy(default)


def _unique(items):
    return list(dict.fromkeys(items))


def _technical_observation(payload):
    """Recognize recorded maintenance envelopes, not their business meaning."""
    if payload.get("kind") != "description":
        return False
    content = str(payload.get("content") or payload.get("description") or "").lstrip()
    return content.startswith("Maintenance observations") or content.startswith(("{", "["))


def _recorded_label(payload):
    """Use a recorded short name; prose, statistics and JSON are not names."""
    candidates = []
    for source in (payload, payload.get("identity") or {}, payload.get("metadata") or {}):
        for key in ("business_name", "display_name", "label", "chinese_name"):
            if source.get(key):
                candidates.append(source[key])
    if not _technical_observation(payload):
        candidates.extend([payload.get("description"), payload.get("content")])
    for value in candidates:
        if not isinstance(value, str):
            continue
        value = value.strip()
        # This is a presentation bound on a name, not truncation of evidence.
        # The complete delivered source is retained in data.content.
        if value and len(value) <= 64 and not re.search(r"[\r\n{}\[\],，;；。!?！？:]|Maintenance observations", value):
            return value
    return None


def _sql(expression):
    return expression.sql(dialect=_DIALECT.get()) if expression is not None else ""


def _conjuncts(expression):
    if isinstance(expression, exp.And):
        return [*_conjuncts(expression.this), *_conjuncts(expression.expression)]
    if isinstance(expression, exp.Paren):
        return _conjuncts(expression.this)
    return [expression]


def _unparsed_sql(text):
    return {"sql": text, "parsed": False, "tables": [], "columns": [], "joins": [],
             "filters": [], "date_ranges": [], "group_by": [], "aggregates": [],
             "order_by": [], "limit": None, "distinct": False, "count_distinct": False}


@_analyse(_unparsed_sql)
def _parse_sql(text):
    """Keep exact SQL separately; normalized expressions are explanatory facts."""
    empty = _unparsed_sql(text)
    try:
        statements = sqlglot.parse(text, read=_DIALECT.get(), error_level=sqlglot.ErrorLevel.RAISE)
        if len(statements) != 1 or not isinstance(statements[0], exp.Query):
            return empty
        tree = statements[0]
        from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
        from sqlglot.optimizer.scope import traverse_scope
        _, mode = _identity_policy()
        if mode in {"lower", "upper", "insensitive"}:
            normalize_identifiers(tree, dialect=_DIALECT.get())
    except (sqlglot.errors.SqlglotError, ValueError, TypeError):
        return empty
    scopes = list(traverse_scope(tree))
    physical_nodes = {id(source) for scope in scopes for _, source in scope.selected_sources.values() if isinstance(source, exp.Table)}
    tables = [table for table in tree.find_all(exp.Table) if id(table) in physical_nodes]
    physical = _unique(_relation_identity(table).stable_id for table in tables)
    columns = []
    for scope in scopes:
        selected = [source for _, source in scope.selected_sources.values() if isinstance(source, exp.Table)]
        aliases = _sql_aliases(selected)
        scoped_physical = list(aliases.values())
        for column in scope.columns:
            ref = _sql_column_endpoint(column, aliases, scoped_physical, physical) or column.name
            if ref not in columns:
                columns.append(ref)
    filters = []
    for where in tree.find_all(exp.Where):
        for part in _conjuncts(where.this):
            filters.append({"expression": _sql(part), "columns": _unique(c.name for c in part.find_all(exp.Column)),
                            "values": [v.this for v in part.find_all(exp.Literal)]})
    date_ranges = []
    # Date literals and date functions are recorded syntax, not a guess about
    # a column's business meaning. Non-date BETWEEN remains an ordinary filter.
    for condition in filters:
        if re.search(r"\b(?:date|datetime|strftime|julianday|unixepoch|current_date|current_timestamp)\b|\d{4}-\d{2}-\d{2}", condition["expression"], re.I):
            date_ranges.append({**deepcopy(condition),
                                "literal_dates": re.findall(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2})?", condition["expression"]),
                                "resolved_dates_known": _literal_date_boundaries(condition["expression"])})
    joins = [{"expression": _sql(join), "table": _sql(join.this),
              "kind": " ".join(str(join.args.get(k) or "") for k in ("side", "kind")).strip() or "INNER",
              "on": _sql(join.args.get("on")),
              "using": [_sql(item) for item in join.args.get("using") or []]} for join in tree.find_all(exp.Join)]
    distinct = any(select.args.get("distinct") is not None for select in tree.find_all(exp.Select))
    return {**empty, "parsed": True, "tables": physical, "columns": columns, "joins": joins,
            "filters": filters, "date_ranges": date_ranges,
            "group_by": [_sql(item) for group in tree.find_all(exp.Group) for item in group.expressions],
            "aggregates": _unique(_sql(item) for item in tree.find_all(exp.AggFunc)),
            "order_by": [_sql(item) for order in tree.find_all(exp.Order) for item in order.expressions],
            "limit": _sql(tree.args.get("limit").expression) if tree.args.get("limit") is not None else None,
            "distinct": distinct,
            "count_distinct": any(isinstance(count.this, exp.Distinct) for count in tree.find_all(exp.Count))}


@_analyse(None)
def _literal_date_boundaries(expression):
    """A DATE(column) transform does not hide a literal comparison boundary."""
    tree = _parse_one(expression)
    dates = [item for item in tree.find_all(exp.Literal) if re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2})?", str(item.this))]
    return bool(dates) and all(isinstance(item.parent, (exp.EQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Between)) for item in dates) and not re.search(r"\bCURRENT_(?:DATE|TIMESTAMP|TIME)\b|['\"]now['\"]", expression, re.I)


@_analyse([])
def _knowledge_refs(payload, *, schema=None):
    """Match recorded identifiers and SQL expressions, never semantic guesses."""
    refs = set()
    table, column = payload.get("table"), payload.get("column")
    if table and not column:
        refs.add(_physical_reference(table, schema=schema))
    if column:
        refs.add(_physical_reference(table, column, schema=schema))
    identity = payload.get("identity") or {}
    describes = identity.get("describes") or {}
    if isinstance(describes, dict) and describes.get("table"):
        if not describes.get("column"):
            refs.add(_physical_reference(describes["table"], schema=schema))
        else:
            refs.add(_physical_reference(describes["table"], describes["column"], schema=schema))
    content = str(payload.get("content") or "")
    # SQL examples and SQL fragments can provide exact parsed references.
    for text in [content, *re.findall(r"```(?:sql)?\s*([\s\S]*?)```", content, re.I)]:
        if re.match(r"\s*(?:SELECT|WITH)\b", text, re.I):
            parsed = _parse_sql(text)
            refs.update(_sql_adoption_refs(parsed, schema))
    # Plain descriptions often contain a qualified identifier or formula.
    if not _technical_observation(payload):
        refs.update(_recorded_reference(match, schema) for match in re.findall(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b", content))
    refs.update(_recorded_reference(item, schema) for item in (payload.get("metadata") or {}).get("references", []) if isinstance(item, str))
    refs.discard(None)
    specific_tables = set()
    for ref in refs:
        try:
            specific_tables.add(_endpoint_parts(ref)[0])
        except (ValueError, TypeError, sqlglot.errors.SqlglotError):
            pass
    return sorted(ref for ref in refs if ref not in specific_tables)


def _column_observation(data):
    """Extract declared type and explicitly scoped format from the saved text."""
    content = str(data.get("content") or data.get("description") or "")
    metadata = data.get("metadata") or {}
    declared = metadata.get("declared_type") or data.get("type")
    match = re.search(r'declared type "([^"\n]+)"', content)
    if not declared and match:
        declared = match[1]
    format_ = metadata.get("inferred_format")
    if not isinstance(format_, dict):
        match = re.search(r"^inferred_format:\s*(\{[^\n]+\})\s*$", content, re.M)
        format_ = _load(match[1], {}) if match else {}
    return {"declared_type": declared, "recorded_format": format_}


def _recorded_schema(knowledge):
    """Decode only schema shapes actually delivered in knowledge records."""
    columns, links, tables = [], [], set()
    def link(origin, target, source_id, knowledge_id):
        if not isinstance(origin, str) or not isinstance(target, str) or "." not in origin or "." not in target:
            return
        try:
            tables.update((_endpoint_parts(origin)[0], _endpoint_parts(target)[0]))
        except (ValueError, TypeError, sqlglot.errors.SqlglotError):
            return
        item = {"from": origin, "to": target, "source_id": source_id, "knowledge_id": knowledge_id}
        if item not in links:
            links.append(item)
    def schema_table(value, fallback, source_id, knowledge_id, physical_source_id):
        if not isinstance(value, dict):
            return
        table = value.get("table") or value.get("table_name") or fallback
        if not table and any(key in value for key in ("columns", "key_endpoints", "incoming_foreign_keys")):
            table = value.get("name")
        if table:
            physical_table = str(table)
            table = str(table)
            tables.add(table)
            for column in value.get("columns") or []:
                if not isinstance(column, dict) or not column.get("name"):
                    continue
                columns.append({"table": table, "physical_table": physical_table, "column": str(column["name"]),
                                "declared_type": column.get("type") or column.get("declared_type"),
                                "label": _recorded_label({**column, "content": column.get("desc")}),
                                "source_id": source_id, "knowledge_id": knowledge_id,
                                "physical_source_id": physical_source_id})
                if column.get("fk_ref"):
                    link(table + "." + str(column["name"]), column["fk_ref"], source_id, knowledge_id)
            for endpoint in value.get("key_endpoints") or []:
                if isinstance(endpoint, dict) and endpoint.get("name") and endpoint.get("fk_ref"):
                    link(str(endpoint.get("table_name") or table) + "." + str(endpoint["name"]), endpoint["fk_ref"], source_id, knowledge_id)
            for endpoint in value.get("incoming_foreign_keys") or []:
                if isinstance(endpoint, dict) and endpoint.get("table_name") and endpoint.get("column_name"):
                    link(str(endpoint["table_name"]) + "." + str(endpoint["column_name"]), endpoint.get("fk_ref"), source_id, knowledge_id)
        nested = value.get("tables")
        if isinstance(nested, list):
            for child in nested:
                schema_table(child, None, source_id, knowledge_id, physical_source_id)
        elif isinstance(nested, dict):
            for name, child in nested.items():
                schema_table(child, name, source_id, knowledge_id, physical_source_id)
    for entry in knowledge:
        data, source_id = entry["data"], entry["id"]
        physical_source_id = data.get("source_id")
        knowledge_id, table, column = data.get("id"), data.get("table"), data.get("column")
        if table:
            tables.add(str(table))
        if table and column:
            columns.append({"table": str(table), "physical_table": str(table), "column": str(column),
                            "declared_type": _column_observation(data)["declared_type"],
                            "label": _recorded_label(data), "source_id": source_id, "knowledge_id": knowledge_id,
                            "physical_source_id": physical_source_id})
        content = str(data.get("content") or "")
        decoded = _load(content, {})
        schema_table(decoded, table, source_id, knowledge_id, physical_source_id)
        # get_db_info also delivers all table summaries in one text envelope
        # without a top-level table. Each relation line supplies its own scope.
        relation_lines = [(match[1], match[2]) for match in re.finditer(r'relation "([^"\n]+)"([^\n]*)', content)]
        if not relation_lines and table and not column:
            relation_lines = [(str(table), content)]
        for relation, text in relation_lines:
            tables.add(relation)
            for pattern, incoming in ((r"Declared foreign-key references:\s*(\{[^\n]+?\})", False), (r"Declared foreign-key incoming references \(referenced by\):\s*(\{[^\n]+?\})", True)):
                for match in re.finditer(pattern, text):
                    references = _load(match[1], {})
                    if isinstance(references, dict):
                        for name, target in references.items():
                            link(str(name) if incoming or "." in str(name) else relation + "." + str(name), target, source_id, knowledge_id)
        metadata_links = (data.get("metadata") or {}).get("foreign_keys") or {}
        if table and isinstance(metadata_links, dict):
            for name, target in metadata_links.items():
                link(str(name) if "." in str(name) else str(table) + "." + str(name), target, source_id, knowledge_id)
    return {"tables": tables, "columns": columns, "links": links}


def _identity_policy(schema=None):
    from ..sources.identifier_case import identifier_policy
    schema = schema or {}
    return identifier_policy(_DIALECT.get(), source_kind=schema.get("source_kind"), mode=schema.get("identifier_case"))


def _relation_identity(value, schema=None):
    from rubiksql_hb.identifiers import RelationIdentifier
    from ..sources.identifier_case import sql_identifier_key
    _, mode = _identity_policy(schema)
    if isinstance(value, exp.Table):
        part = lambda key: sql_identifier_key(value.args[key], mode) if value.args.get(key) is not None else None
        return RelationIdentifier(part("this"), part("db"), part("catalog"))
    return RelationIdentifier.from_stable_id(str(value))


def _canonical_table(table, recorded_tables, *, schema=None):
    _, mode = _identity_policy(schema)
    key = str.casefold if mode == "insensitive" else lambda value: value
    try:
        relation = _relation_identity(table, schema)
        matches = set()
        for value in recorded_tables:
            candidate = _relation_identity(value, schema)
            if key(candidate.relation) != key(relation.relation):
                continue
            if relation.schema is not None and key(candidate.schema or "") != key(relation.schema):
                continue
            if relation.catalog is not None and key(candidate.catalog or "") != key(relation.catalog):
                continue
            matches.add(candidate.stable_id)
        if relation.schema is None:
            qualified = {value for value in matches if _relation_identity(value, schema).schema is not None}
            matches = qualified or matches
        return next(iter(matches)) if len(matches) == 1 else None if matches else relation.stable_id
    except (TypeError, ValueError):
        return None


def _endpoint_parts(value):
    from rubiksql_hb.identifiers import RelationIdentifier
    column = sqlglot.parse_one(str(value), read=_DIALECT.get())
    if not isinstance(column, exp.Column) or len(column.parts) < 2:
        raise ValueError("not a physical column endpoint")
    parts = [part.name for part in column.parts]
    relation = RelationIdentifier(parts[-2], parts[-3] if len(parts) > 2 else None,
                                  parts[-4] if len(parts) > 3 else None)
    return relation.stable_id, parts[-1]


def _canonical_endpoint(value, recorded_tables, schema=None):
    from rubiksql_hb.identifiers import RelationIdentifier
    from ..sources.identifier_case import column_key
    table, column = _endpoint_parts(value)
    table = _canonical_table(table, recorded_tables, schema=schema)
    if table is None:
        return None
    kind, _ = _identity_policy(schema)
    column = column_key(kind, column) if kind else column
    return table + "." + RelationIdentifier(column).stable_id


def _sql_aliases(tables, recorded_tables=(), schema=None):
    from ..sources.identifier_case import sql_identifier_key
    _, mode = _identity_policy(schema)
    aliases = {}
    for table in tables:
        alias = table.args.get("alias")
        key = sql_identifier_key(alias.this if alias is not None else table.this, mode)
        identity = _canonical_table(table, recorded_tables, schema=schema)
        aliases[key] = None if key in aliases else identity
    return aliases


def _sql_column_endpoint(column, aliases, physical, recorded_tables, schema=None):
    from rubiksql_hb.identifiers import RelationIdentifier
    from ..sources.identifier_case import sql_identifier_key
    kind, mode = _identity_policy(schema)
    qualifier = column.args.get("table")
    table = aliases.get(sql_identifier_key(qualifier, mode)) if qualifier is not None else physical[0] if len(physical) == 1 else None
    if table is None:
        return None
    relation = _relation_identity(table, schema)
    for key, value in (("db", relation.schema), ("catalog", relation.catalog)):
        if column.args.get(key) is not None and (value is None or sql_identifier_key(column.args[key], mode) != value):
            return None
    name = sql_identifier_key(column.this, mode, kind=kind, column=True)
    return _canonical_endpoint(table + "." + RelationIdentifier(name).stable_id, recorded_tables, schema)


def _physical_reference(table, column=None, *, schema=None):
    from rubiksql_hb.identifiers import RelationIdentifier
    from ..sources.identifier_case import column_key
    kind, mode = _identity_policy(schema)
    relation = _relation_identity(table, schema).stable_id if table else None
    if mode == "insensitive" and relation is not None:
        relation = relation.casefold()
    if column is None:
        return relation
    column = column_key(kind, str(column)) if kind else str(column)
    name = RelationIdentifier(column).stable_id
    return relation + "." + name if relation else name


def _sql_reference_expression(value, schema=None):
    from ..sources.identifier_case import sql_identifier_key
    from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
    kind, mode = _identity_policy(schema)
    tree = _parse_one(value)
    if mode in {"lower", "upper", "insensitive"}:
        normalize_identifiers(tree, dialect=_DIALECT.get() or kind)
    for column in tree.find_all(exp.Column):
        for key in ("catalog", "db", "table", "this"):
            identifier = column.args.get(key)
            if isinstance(identifier, exp.Identifier):
                name = sql_identifier_key(identifier, mode, kind=kind, column=key == "this")
                column.set(key, exp.to_identifier(name, quoted=bool(identifier.args.get("quoted"))))
    return _sql(tree)


def _recorded_reference(value, schema=None):
    from rubiksql_hb.identifiers import RelationIdentifier
    _, mode = _identity_policy(schema)
    value = str(value).strip()
    try:
        tree = _parse_one(value)
        if isinstance(tree, (exp.Column, exp.Identifier)):
            parts = tree.parts if isinstance(tree, exp.Column) else [tree]
            return ".".join(RelationIdentifier(part.name.casefold() if mode == "insensitive" else part.name).stable_id for part in parts)
        return _sql_reference_expression(value, schema)
    except (TypeError, ValueError, sqlglot.errors.SqlglotError):
        pass
    return value.casefold() if mode == "insensitive" else value


def _sql_adoption_refs(parsed, schema=None):
    refs = {_physical_reference(table, schema=schema) for table in parsed["tables"]}
    for value in parsed["columns"]:
        try:
            table, column = _endpoint_parts(value)
        except (TypeError, ValueError, sqlglot.errors.SqlglotError):
            table, column = None, value
        refs.add(_physical_reference(table, column, schema=schema))
    for item in parsed["filters"]:
        with _analysis_part("_sql_adoption_refs"):
            refs.add(_sql_reference_expression(item["expression"], schema))
    refs.discard(None)
    return refs


# Retain recorded-identity analysis used by product regression tests.
# The model-led presentation path does not call these choice helpers.
@_analyse({})
def _joined_scope_paths(sql, start_tables, recorded_tables, *, schema=None):
    """Keep date alternatives inside explicitly connected current SQL tables."""
    tree = _parse_one(sql)
    graph = {}
    for select in tree.find_all(exp.Select):
        from_ = select.args.get("from_") or select.args.get("from")
        base = from_.this if from_ is not None else None
        if not isinstance(base, exp.Table):
            continue
        joins = select.args.get("joins") or []
        physical = [base, *(join.this for join in joins if isinstance(join.this, exp.Table))]
        from ..sources.identifier_case import sql_identifier_key
        _, mode = _identity_policy(schema)
        aliases = _sql_aliases(physical, recorded_tables, schema)
        def alias_key(table):
            alias = table.args.get("alias")
            return sql_identifier_key(alias.this if alias is not None else table.this, mode)
        prior = {aliases.get(alias_key(base))}
        for join in joins:
            if not isinstance(join.this, exp.Table):
                continue
            target = aliases.get(alias_key(join.this))
            on = join.args.get("on")
            refs = {aliases.get(sql_identifier_key(column.args["table"], mode)) for column in on.find_all(exp.Column) if column.table} if on is not None else set()
            origins = (refs & prior) - {target, None} if target in refs else set()
            if join.args.get("using") and len(prior - {None}) == 1:
                origins = prior - {target, None}
            if target:
                for origin in origins:
                    evidence = {"expression": _sql(join), "on": _sql(on), "using": [_sql(item) for item in join.args.get("using") or []]}
                    graph.setdefault(origin, []).append((target, evidence))
                    graph.setdefault(target, []).append((origin, evidence))
            prior.add(target)
    paths = {canonical: [] for table in start_tables if table
             and (canonical := _canonical_table(table, recorded_tables, schema=schema)) is not None}
    queue = list(paths)
    while queue:
        table = queue.pop(0)
        for target, evidence in graph.get(table, []):
            if target not in paths:
                paths[target] = [*paths[table], evidence]
                queue.append(target)
    return paths



@_analyse([])
def _measure_column_alternatives(sql, actual, schema):
    """Offer actual numeric amount-family fields, without assigning semantics."""
    tree = _parse_one(actual["expression"])
    sums = list(tree.find_all(exp.Sum))
    if len(sums) != 1 or not isinstance(sums[0].this, exp.Column):
        return []
    column = sums[0].this
    from .reasoning_chain_candidates import _formula_schema_context
    context = _formula_schema_context(actual["expression"], sql, schema, _DIALECT.get(),
                                      source_kind=schema.get("source_kind"), identifier_case=schema.get("identifier_case"))
    if context is None:
        return []
    _, _, resolve, identity, mode, columns = context
    current = resolve(column)
    if current is None:
        return []
    current_identity = identity(current)
    def eligible(item):
        numeric = bool(re.search(r"\b(?:INTEGER|INT|BIGINT|SMALLINT|REAL|FLOAT|DOUBLE|DECIMAL|NUMERIC|NUMBER|MONEY)\b", str(item.get("declared_type") or ""), re.I))
        family = bool(re.search(r"(?:^|_)amount$", item["column"], re.I) or "金额" in item["column"] or "金额" in str(item.get("label") or ""))
        return numeric and family and identity(item)[0] == current_identity[0]
    if not eligible(current):
        return []
    alternatives, seen = [], set()
    for item in columns:
        if identity(item) == current_identity or not eligible(item) or identity(item) in seen:
            continue
        if sum(identity(other) == identity(item) for other in columns) != 1:
            continue
        seen.add(identity(item))
        item = {**{key: value for key, value in item.items() if key not in {"physical_table", "physical_source_id"}},
                "table": item.get("physical_table", item["table"])}
        other = tree.copy()
        other_column = next(other.find_all(exp.Sum)).this
        quoted = bool(column.this.args.get("quoted")) or mode == "lower" and item["column"] != item["column"].lower() or mode == "upper" and item["column"] != item["column"].upper()
        other_column.set("this", exp.to_identifier(item["column"], quoted=quoted))
        alternatives.append({"expression": _sql(other), "denominators": [_sql(part.expression) for part in other.find_all(exp.Div)],
                             "alternative_origin": "recorded_measure_column_choice", "executed": False,
                             "match_basis": "same_table_numeric_amount_name_family", "current_column": current, "other_column": item})
    return alternatives



@_analyse([])
def _observed_fk_routes(knowledge, parsed, schema=None):
    """Find bounded shortest-first alternatives from recorded foreign keys."""
    graph = {}
    sources = {}
    schema = schema if schema is not None else _recorded_schema(knowledge)
    for reference in schema["links"]:
        origin = _canonical_endpoint(reference["from"], schema["tables"], schema)
        target = _canonical_endpoint(reference["to"], schema["tables"], schema)
        if origin is None or target is None:
            continue
        a, b = _endpoint_parts(origin)[0], _endpoint_parts(target)[0]
        if not a or not b:
            continue
        edge = (origin, target)
        if (b, edge) not in graph.get(a, []):
            graph.setdefault(a, []).append((b, edge))
            graph.setdefault(b, []).append((a, edge))
        sources.setdefault(edge, set()).add(reference["source_id"])
    if not parsed["tables"]:
        return []
    actual_tables = [_canonical_table(table, schema["tables"], schema=schema) for table in parsed["tables"]]
    anchor, target = actual_tables[0], actual_tables[-1]
    if not anchor or not target:
        return []
    if anchor == target:
        return []
    queue = deque([(anchor, [anchor], [])])
    states, alternatives = 1, []
    while queue:
        current, tables, path = queue.popleft()
        if len(path) >= FK_MAX_DEPTH:
            continue
        for next_table, recorded_edge in graph.get(current, []):
            if next_table in tables:
                continue
            if states >= FK_MAX_STATES:
                return alternatives
            states += 1
            next_tables, next_path = [*tables, next_table], [*path, recorded_edge]
            if next_table == target:
                if next_tables != actual_tables:
                    alternatives.append({"route": "；".join(a + " = " + b for a, b in next_path),
                             "tables": next_tables, "source_ids": sorted({source for item in next_path for source in sources[item]}),
                             "alternative_origin": "recorded_foreign_key_path", "inferred": True, "executed": False})
                    if len(alternatives) >= FK_MAX_ALTERNATIVES:
                        return alternatives
            else:
                queue.append((next_table, next_tables, next_path))
    return alternatives



@_analyse(None)
def _route_signature(sql):
    tree = _parse_one(sql)
    signature = []
    for select in tree.find_all(exp.Select):
        from_ = select.args.get("from_") or select.args.get("from")
        base = from_.this if from_ is not None else None
        joins = select.args.get("joins") or []
        physical = [table for table in [base, *(join.this for join in joins)] if isinstance(table, exp.Table)]
        aliases = _sql_aliases(physical)
        for join in joins:
            copy = join.copy()
            for column in copy.find_all(exp.Column):
                endpoint = _sql_column_endpoint(column, aliases, list(aliases.values()), ())
                if endpoint is None:
                    return None
                table, name = _endpoint_parts(endpoint)
                relation = _relation_identity(table)
                for key, value in (("catalog", relation.catalog), ("db", relation.schema), ("table", relation.relation), ("this", name)):
                    column.set(key, exp.to_identifier(value, quoted=True) if value is not None else None)
            for table in copy.find_all(exp.Table):
                relation = _relation_identity(table)
                for key, value in (("catalog", relation.catalog), ("db", relation.schema), ("this", relation.relation)):
                    table.set(key, exp.to_identifier(value, quoted=True) if value is not None else None)
                table.set("alias", None)
            # Equality direction does not create a second join relationship.
            for equal in copy.find_all(exp.EQ):
                if _sql(equal.this) > _sql(equal.expression):
                    left, right = equal.this.copy(), equal.expression.copy()
                    equal.set("this", right)
                    equal.set("expression", left)
            signature.append(_sql(copy))
    return tuple(signature)



@_chain_context
def build_chain(db, data_dir: Path, run_id: str, *, provenance: dict | None = None, documents_enabled: bool = True) -> dict:
    """Build a stable, read-only evidence graph for a saved completed answer."""
    found = db.one("SELECT * FROM runs WHERE id=?", (run_id,))
    if found is None:
        raise NotFound("run 不存在")
    current = dict(found)
    provenance = deepcopy(provenance if provenance is not None else number_provenance(db, data_dir, run_id))
    runs, seen = [current], {run_id}
    parent = current.get("parent_run_id")
    history_missing = False
    while parent and parent not in seen:
        prior = db.one("SELECT * FROM runs WHERE id=?", (parent,))
        if prior is None:
            history_missing = True
            break
        prior = dict(prior)
        seen.add(parent)
        runs.insert(0, prior)
        parent = prior.get("parent_run_id")
    events, frames = [], {}
    for run in runs:
        native = run["id"]
        delivered = []
        batch = []
        for record in db.query("SELECT seq,type,payload_json FROM run_events WHERE run_id=? ORDER BY seq", (native,)):
            payload = _load(record["payload_json"], {})
            if record["type"] == "fact.knowledge":
                delivered.append(payload)
            batch.append({"run_id": native, "seq": record["seq"], "type": record["type"], "payload": payload})
        resolve_knowledge_payloads(db, native, delivered)
        events.extend(batch)
        for record in db.query("SELECT * FROM frames WHERE run_id=? ORDER BY created_at,frame_id", (native,)):
            frame = dict(record)
            frames[native, frame["frame_id"]] = frame

    nodes, edges, data_notes = [], [], []
    by_id, result_index, call_index = {}, {}, {}
    def node(identity, kind, seq, data, *, hidden=False):
        if identity in by_id:
            return by_id[identity]
        item = {"id": identity, "kind": kind, "seq": seq, "hidden": hidden, "data": data}
        nodes.append(item)
        by_id[identity] = item
        return item
    def edge(origin, target, kind, label, *, inferred=False):
        item = {"from": origin, "to": target, "kind": kind, "label": label}
        if inferred:
            item["inferred"] = True
            item["first_layer"] = False
        if item not in edges and origin != target:
            edges.append(item)
    def data_note(target, kind, text, evidence, *, details_text=None):
        item = {"id": f"data-note:{len(data_notes) + 1}", "node_id": target,
                "kind": kind, "text": text, "evidence": deepcopy(evidence)}
        if details_text is not None:
            item["details_text"] = details_text
        data_notes.append(item)

    source_kinds, source_identifier_kinds, node_dialects = {}, {}, {}
    run_scopes = {run["id"]: _load(run.get("scope_json"), {}) for run in runs}

    def dialect_for(native, source_id=None):
        # Read only the saved source kind, never connection details or a live DB.
        ids = [source_id] if source_id else run_scopes.get(native, {}).get("source_ids") or []
        dialects = set()
        for source in ids:
            if source not in source_kinds:
                row = db.one("SELECT kind FROM sources WHERE id=?", (source,))
                source_kinds[source] = _dialect_for_kind(row["kind"]) if row else None
                source_identifier_kinds[source] = row["kind"] if row else None
            dialects.add(source_kinds[source])
        return next(iter(dialects)) if len(dialects) == 1 else None

    def identifier_schema_for(native, source_id=None):
        ids = [source_id] if source_id else run_scopes.get(native, {}).get("source_ids") or []
        kinds = {source_identifier_kinds.get(source) for source in ids}
        return {"source_kind": next(iter(kinds)) if len(kinds) == 1 else None}

    @contextmanager
    def analysis_node(target):
        issues = []
        token = _ANALYSIS_ISSUES.set(issues)
        try:
            with _analysis_part("sql_analysis"):
                yield
        finally:
            _ANALYSIS_ISSUES.reset(token)
            if issues:
                item = by_id.get(target)
                if item:
                    item["data"]["analysis_status"] = "partial" if item["data"].get("parsed") else "not_analysed"
                    item["data"]["analysis_issues"] = issues
                data_note(target, "sql_analysis_incomplete", "部分 SQL 分析未完成；不能据此判定没有其他口径选择", {"parts": issues})

    question_id = f"{run_id}:question"
    question = str(current.get("question") or "")
    node(question_id, "question", 0, {"question": question})
    history = _load(current.get("history_json"), [])
    for index, item in enumerate(history):
        if not isinstance(item, dict) or item.get("role") not in {"user", "assistant"}:
            continue
        saved = {key: item[key] for key in ("role", "content", "sql") if key in item}
        identity = f"{run_id}:history:{index}"
        node(identity, "history", 0, saved)
        edge(identity, question_id, "history", "已保存的历史上下文")
    if history_missing:
        data_note(question_id, "missing_history", "关联的早期澄清记录不可用，无法补全其内容", {"parent_run_id": parent})

    calls = {}
    results = {}
    for event in events:
        key = (event["run_id"], event["payload"].get("call_id"))
        if event["type"] == "tool.call":
            calls[key] = event["payload"]
        elif event["type"] == "tool.result":
            results[key] = event["payload"]
    event_order = {(e["run_id"], e["seq"]): i for i, e in enumerate(events)}
    knowledge, sql_nodes, successful_results, rendered_envelopes = [], [], [], {}
    clarification_ids = []
    for event in events:
        kind, payload, native, seq = event["type"], event["payload"], event["run_id"], event["seq"]
        identity = f"{native}:{kind.removeprefix('fact.')}:{seq}"
        key = (native, payload.get("call_id"))
        if kind in {"user.question", "user.answer"}:
            item = node(identity, "clarification", seq, {**deepcopy(payload), "record_run_id": native})
            edge(clarification_ids[-1] if kind == "user.answer" and clarification_ids else question_id, identity, "clarification", "已记录的澄清")
            clarification_ids.append(identity)
        elif kind == "fact.knowledge":
            saved = deepcopy(payload)
            saved["record_run_id"] = native
            rendered_ref = (native, payload.get("rendered_text_ref"))
            if rendered_ref[1] and "rendered_text" in saved:
                if rendered_ref in rendered_envelopes:
                    saved.pop("rendered_text")
                    saved["rendered_text_node_id"] = rendered_envelopes[rendered_ref]
                else:
                    rendered_envelopes[rendered_ref] = identity
            node_dialects[identity] = dialect_for(native, payload.get("source_id"))
            saved["references"] = []
            saved["adopted"] = False
            saved["adopted_by"] = []
            saved["origin"] = payload.get("source") or (payload.get("identity") or {}).get("original_source") or "未知"
            if _technical_observation(payload):
                saved["observation_type"] = "maintenance"
            item = node(identity, "knowledge", seq, saved)
            with analysis_node(identity):
                saved["references"] = _knowledge_refs(payload, schema=identifier_schema_for(native, payload.get("source_id")),
                                                       dialect=node_dialects[identity])
            edge(question_id, identity, "retrieval", "记录表明知识已送达")
            knowledge.append(item)
            for container in (payload.get("metadata") or {}, payload.get("identity") or {}):
                conflicts = container.get("conflicts") or container.get("contradictions")
                if conflicts:
                    data_note(identity, "persisted_contradiction", "已送达知识保存了冲突记录；具体记录见详情", {"knowledge_id": payload.get("id"), "conflicts": conflicts})

    def result_node(native, seq, frame, origin, detail=None):
        detail = detail if isinstance(detail, dict) else {}
        frame_id = frame.get("frame_id") if frame else None
        meta = _load(frame.get("result_meta_json"), {}) if frame else detail.get("metadata") or {}
        columns = _load(frame.get("columns_json"), []) if frame else detail.get("columns") or meta.get("columns") or []
        rows = _load(frame.get("rows_json"), []) if frame else detail.get("rows") or detail.get("items") or []
        count = frame.get("row_count") if frame else detail.get("row_count", meta.get("row_count"))
        truncated = bool((frame or {}).get("truncated") or meta.get("rows_truncated") or meta.get("possibly_truncated") or meta.get("row_limit_reached") or meta.get("payload_limit_reached"))
        identity = f"{native}:result:{frame_id}" if frame_id else origin + ":result"
        saved = {"run_id": native, "frame_id": frame_id, "result_id": meta.get("result_id"),
                 "columns": columns, "sample_rows": rows[:5], "row_count": count,
                 "preview_row_count": min(5, len(rows)), "preview_only": count is None or count > min(5, len(rows)),
                 "truncated": truncated, "metadata": meta}
        item = node(identity, "result", seq, saved)
        edge(origin, identity, "result", "执行结果")
        for value in (frame_id, meta.get("result_id")):
            if value:
                result_index[native, value] = identity
        if truncated:
            data_note(identity, "truncated_result", "结果记录存在截断，当前可见行不是完整数据", {"frame_id": frame_id, "metadata": meta})
        if meta.get("row_count_exact") is False:
            data_note(identity, "inexact_row_count", "记录的总行数不是精确计数", {"row_count": count, "metadata": meta})
        successful_results.append(item)
        return item

    pending_failures = 0
    for event in events:
        kind, payload, native, seq = event["type"], event["payload"], event["run_id"], event["seq"]
        identity = f"{native}:{kind.removeprefix('fact.')}:{seq}"
        key = native, payload.get("call_id")
        if kind == "fact.sql":
            _DIALECT.set(dialect_for(native, payload.get("source_id")))
            node_dialects[identity] = _DIALECT.get()
            with analysis_node(identity):
                available_knowledge = [entry for entry in knowledge if event_order[(entry["data"]["record_run_id"], entry["seq"])] < event_order[native, seq]]
                schema = _recorded_schema(available_knowledge)
                schema.update(identifier_schema_for(native, payload.get("source_id")))
                result = results.get(key, {})
                failed = bool(payload.get("error") or payload.get("rejected") or result.get("ok") is False)
                parsed = _parse_sql(str(payload.get("text") or ""))
                saved = {**deepcopy(payload), **parsed, "run_id": native, "success": not failed, "retry_count": pending_failures}
                pending_failures = pending_failures + 1 if failed else 0
                item = node(identity, "sql", seq, saved, hidden=failed)
                sql_nodes.append(item)
                call_index[key] = identity
                preceding_clarifications = [entry for entry in nodes if entry["kind"] == "clarification" and event_order.get((entry["data"].get("record_run_id"), entry["seq"]), len(events)) < event_order[native, seq]]
                edge(preceding_clarifications[-1]["id"] if preceding_clarifications else question_id, identity, "attempt" if failed else "query", "未成功的分支" if failed else "执行的查询")
                if failed:
                    continue
                refs = _sql_adoption_refs(parsed, schema)
                for entry in available_knowledge:
                    # Delivered knowledge from a later event cannot explain this SQL.
                    common = sorted(refs.intersection(entry["data"]["references"]))
                    if common:
                        entry["data"]["adopted"] = True
                        entry["data"]["adopted_by"].append(identity)
                        edge(entry["id"], identity, "definition", "引用相交，推断采用；不能证明实际意图", inferred=True)
                frame = frames.get((native, result.get("frame_id")))
                if frame is None:
                    candidates = [f for (rid, _), f in frames.items() if rid == native and f.get("sql") == parsed["sql"]]
                    frame = candidates[0] if len(candidates) == 1 else None
                detail, _ = _decode(result.get("detail", ""))
                output = result_node(native, seq, frame, identity, detail)
                call_index[native, str(payload.get("call_id")) + ":result"] = output["id"]
                if any(not condition["resolved_dates_known"] for condition in parsed["date_ranges"]):
                    data_note(identity, "unresolved_date_function", "实际日期函数条件：" + "；".join(c["expression"] for c in parsed["date_ranges"] if not c["resolved_dates_known"]) + "；实际日历日期和数据库时区未记录，无法自动确定", {"date_ranges": parsed["date_ranges"]})
                for condition in parsed["filters"]:
                    for previous in successful_results[:-1]:
                        values = [v for row in previous["data"]["sample_rows"] for v in (row.values() if isinstance(row, dict) else row if isinstance(row, list) else [])]
                        overlap = [value for value in condition["values"] if any(str(value) == str(v) for v in values)]
                        if overlap:
                            edge(previous["id"], identity, "value_filter", "筛选常量与先前结果相同，推断复用", inferred=True)
        elif kind == "tool.result" and calls.get(key, {}).get("name") == "calculate":
            detail, _ = _decode(payload.get("detail", ""))
            report = deepcopy(payload.get("calculation") or detail or {})
            report = report if isinstance(report, dict) else {}
            saved = {**report, "tool": "calculate", "runtime": "calculate", "run_id": native,
                     "call_id": payload.get("call_id"), "arguments": deepcopy(calls[key].get("args") or {})}
            rows = calculation_rows(report)
            node(identity, "calculate", seq, saved, hidden=not rows)
            call_index[key] = identity
            if rows:
                values = [[row["value"]] for row in rows]
                output = result_node(native, seq, None, identity,
                                     {"columns": ["value"], "rows": values, "row_count": len(values)})
                # Calculator results already live in the tool record and have no frame to page.
                output["data"].update(rows=values, preview_only=False)
                call_index[native, str(payload.get("call_id")) + ":result"] = output["id"]
        elif kind == "tool.result" and (payload.get("python_run") is not None or calls.get(key, {}).get("name") == "run_python"):
            call = calls.get(key, {})
            detail, _ = _decode(payload.get("detail", ""))
            report = deepcopy(payload.get("python_run") or detail or {})
            if not isinstance(report, dict):
                report = {}
            report.setdefault("code", (call.get("args") or {}).get("code", ""))
            report.setdefault("inputs", [])
            report.setdefault("outputs", [])
            for output in report["outputs"]:
                if isinstance(output.get("preview"), list):
                    output["preview"] = output["preview"][:5]
            report["input_ids"] = (call.get("args") or {}).get("input_ids", [])
            report["run_id"] = native
            report["call_id"] = payload.get("call_id")
            item = node(identity, "python", seq, report, hidden=payload.get("ok") is False)
            call_index[key] = identity
            for value in report["input_ids"]:
                match = next((rid for (owner, ref), rid in result_index.items() if ref == value and owner in seen), None)
                if match:
                    edge(match, identity, "input", "Python 的已记录输入")
            for output in report["outputs"]:
                frame = frames.get((native, output.get("frame_id")))
                result_node(native, seq, frame, identity, {"columns": output.get("columns", []), "rows": output.get("preview", []), "row_count": output.get("row_count"), "metadata": {"result_id": output.get("result_id")}})
            for input_ in report["inputs"]:
                # completeness is saved either as a word or as a record {"status", "complete", ...}.
                completeness = input_.get("completeness")
                status = completeness.get("status") if isinstance(completeness, dict) else completeness
                partial = status in ("partial", "truncated") or isinstance(completeness, dict) and completeness.get("complete") is False
                if input_.get("notice") or partial or isinstance(input_.get("row_count"), int) and isinstance(input_.get("loaded_row_count"), int) and input_["loaded_row_count"] < input_["row_count"]:
                    data_note(identity, "truncated_python_input", "Python 输入记录为部分加载或带有范围提示", input_)
        elif kind == "fact.action":
            action_kind = str(payload.get("kind") or "unknown")
            if action_kind == "clarification":
                # user.question is the final served wording; retain this action
                # only as a record if that final envelope is unavailable.
                if any(e["run_id"] == native and e["type"] == "user.question" for e in events):
                    continue
                item = node(identity, "clarification", seq, {**deepcopy(payload), "record_run_id": native})
                clarification_ids.append(identity)
            else:
                item = node(identity, "action", seq, {**deepcopy(payload), "run_id": native}, hidden=True)
            edge(call_index.get(key, question_id), identity, "action", "执行动作记录")

    for native in (r["id"] for r in runs):
        cached = db.one("SELECT result_json FROM diagnosis_contradictions WHERE run_id=?", (native,))
        if cached:
            saved = _load(cached["result_json"], {})
            data = saved.get("data") or (saved.get("evidence") or {}).get("data") or saved
            if isinstance(data, dict) and data.get("conflicts"):
                data_note(question_id, "persisted_contradiction", "已有知识检查保存了冲突记录；具体记录见详情", {"run_id": native, "status": data.get("status", "未知"), "conflicts": data["conflicts"]})

    def source_node(source):
        native = source.get("run_id") or run_id
        for ref in (source.get("result_id"), source.get("frame_id")):
            if (native, ref) in result_index:
                return result_index[native, ref]
        key = native, source.get("call_id")
        if source.get("tool") == "run_python" and key in call_index:
            return call_index[key]
        if (native, str(source.get("call_id")) + ":result") in call_index:
            return call_index[native, str(source.get("call_id")) + ":result"]
        # An older or explicitly consumed historical frame may have no SQL fact.
        # Provenance already scopes that source; do not inspect unrelated runs.
        frame = frames.get((native, source.get("frame_id")))
        if frame is None and source.get("frame_id"):
            saved = db.one("SELECT * FROM frames WHERE run_id=? AND frame_id=?", (native, source["frame_id"]))
            frame = dict(saved) if saved else None
        sql = source.get("sql") or (frame or {}).get("sql")
        if frame is not None or sql:
            identity = f"{native}:sql:source:{source.get('frame_id') or source.get('call_id') or source.get('step', 0)}"
            source_dialect = dialect_for(native, source.get("source_id") or (frame or {}).get("source_id"))
            with analysis_node(identity):
                parsed = _parse_sql(str(sql or ""), dialect=source_dialect)
                node(identity, "sql", source.get("step", 0), {**parsed, "run_id": native, "success": None, "retry_count": 0, "record_source": "numeric_provenance"})
            return result_node(native, source.get("step", 0), frame, identity)["id"]
        identity = f"{native}:source:{len(nodes)}"
        node(identity, "result", source.get("step", 0), {"source": deepcopy(source), "execution_unknown": True})
        return identity

    def link_source(source, target):
        linked = source.get("linked_number")
        if isinstance(linked, dict) and linked.get("formula"):
            identity = target + ":operand:" + str(len(nodes))
            calculation(linked["formula"], identity, source.get("step", 0))
            edge(identity, target, "operand", "复用前一个有来源的计算")
            return
        origin = source_node(source)
        edge(origin, target, "cell", "来源单元格：" + str(source.get("column") or "未知列") + "，行 " + str(source.get("row_index", "未知")))
        if source.get("visibility") == "complete":
            data_note(target, "unseen_source", "数字匹配到完整保存结果；不能证明回答时模型看过该行", {"source": source})

    def calculation(formula, identity, seq):
        item = node(identity, "calculation", seq, deepcopy(formula))
        for operand in formula.get("operands") or []:
            link_source(operand, identity)
        for group in formula.get("operand_candidates") or []:
            for source in group:
                if isinstance(source, dict):
                    edge(source_node(source), identity, "candidate", "未消除歧义的公式操作数候选", inferred=True)
                    if source.get("visibility") == "complete":
                        data_note(identity, "unseen_source", "候选操作数来自完整保存结果；不能证明回答时模型看过该行", {"source": source})
        return item

    for index, number in enumerate(provenance.get("numbers") or []):
        identity = f"{run_id}:number:{index}"
        category = number.get("category") or "not_found"
        node(identity, "number", index, deepcopy(number))
        if number.get("formula"):
            calc_id = f"{run_id}:calculation:{index}"
            calculation(number["formula"], calc_id, index)
            edge(calc_id, identity, "calculation", "公式给出的数字候选")
        for source in number.get("sources") or []:
            link_source(source, identity)
        for source in number.get("candidates") or []:
            if isinstance(source, dict) and source.get("formula"):
                calc_id = identity + ":candidate:" + str(len(nodes))
                calculation(source["formula"], calc_id, index)
                edge(calc_id, identity, "candidate", "未消除歧义的公式候选", inferred=True)
            elif isinstance(source, dict):
                edge(source_node(source), identity, "candidate", "未消除歧义的来源候选", inferred=True)
                if source.get("visibility") == "complete":
                    data_note(identity, "unseen_source", "候选数字来源在完整保存结果中；不能证明回答时模型看过该行", {"source": source})
        if category in {"ambiguous", "not_found"}:
            data_note(identity, category, "数字存在多个来源候选，尚未消除歧义" if category == "ambiguous" else "回答数字没有找到可支持的来源", {"shown": number.get("shown"), "start": number.get("start"), "end": number.get("end"), "category": category})

    for limitation in provenance.get("limitations") or []:
        text = limitation if isinstance(limitation, str) else json.dumps(limitation, ensure_ascii=False)
        data_note(question_id, "provenance_limitation", "数字来源记录说明：" + text, {"limitation": limitation})

    def order(item):
        if item["kind"] == "question":
            return (-2, 0, 0)
        if item["kind"] == "history":
            return (-1, int(item["id"].rsplit(":", 1)[-1]), 0)
        if item["kind"] in {"number", "calculation"}:
            return (len(events) + 2, item["seq"], 1 if item["kind"] == "number" else 0)
        native = item["data"].get("record_run_id") or item["data"].get("run_id")
        index = event_order.get((native, item["seq"]), len(events))
        return (index, 1 if item["kind"] == "result" else 0, 0)
    nodes.sort(key=order)
    unavailable = not events and not frames
    chain = {"version": 1, "run_id": run_id, "status": "unavailable" if unavailable else current["status"], "nodes": nodes,
             "edges": edges, "assumptions": [], "data_notes": data_notes}
    if documents_enabled:
        from .reasoning_chain_documents import recorded_document_steps
        document_steps = recorded_document_steps(event for event in events if event["run_id"] == run_id)
        if document_steps:
            chain["document_steps"] = document_steps
    # Keep the checker's recorded report separate from numeric support. A check
    # never turns an unmatched answer number into a supported source by itself.
    number_check = next((event["payload"] for event in reversed(events)
                         if event["run_id"] == run_id and event["type"] == "answer.number_check"), None)
    if isinstance(number_check, dict):
        chain["number_check"] = deepcopy({key: number_check[key] for key in
                                         ("sent", "pending", "outcome", "elapsed_ms", "checks", "changes", "calculations")
                                         if key in number_check})
    from .reasoning_chain_candidates import recorded_business_names
    with _analysis_part("recorded_business_names"):
        names = recorded_business_names(knowledge, _recorded_schema(knowledge))
        if names:
            chain["business_names"] = names
    if not unavailable:
        from .reasoning_chain_presentation import prepare_presentation
        completed = next((event["payload"] for event in reversed(events)
                          if event["run_id"] == run_id and event["type"] == "done"), {})
        return prepare_presentation(chain, completed.get("main_frame_id"))
    return chain
