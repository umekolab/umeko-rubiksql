"""Recorded business names (physical name -> recorded Chinese label).

Labels come only from delivered knowledge records; nothing is guessed.
"""
from __future__ import annotations

import re

import sqlglot
from sqlglot import exp


def _description(data):
    for key in ("description", "desc", "content"):
        value = data.get(key)
        if isinstance(value, str) and value.strip() and not value.lstrip().startswith(("Maintenance observations", "{", "[")):
            return value.strip()
    return ""


def _recorded_names(knowledge, schema):
    names = []
    for entry in knowledge:
        data = entry["data"]
        if not data.get("table"):
            continue
        ref = ".".join(str(data[key]) for key in ("table", "column") if data.get(key))
        values = {}
        for source in (data, data.get("identity") or {}, data.get("metadata") or {}):
            for key in ("business_name", "display_name", "label", "chinese_name"):
                if isinstance(source.get(key), str) and source[key].strip():
                    values[key] = source[key].strip()
        description = _description(data)
        if not values and description and len(description) <= 64 and not re.search(r"[\r\n{}\[\],，;；。!?！？:=]", description):
            values["label"] = description
        if values or description:
            names.append({"reference": ref, **values, "description": description,
                          "source_id": entry["id"], "knowledge_id": data.get("id")})
    for column in schema["columns"]:
        if column.get("label"):
            names.append({"reference": column["table"] + "." + column["column"],
                          "label": column["label"], "source_id": column["source_id"],
                          "knowledge_id": column.get("knowledge_id")})
    return names


def recorded_business_names(knowledge, schema):
    result = []
    for item in _recorded_names(knowledge, schema):
        label = next((item.get(key) for key in ("business_name", "display_name", "label", "chinese_name") if item.get(key)), None)
        name = {"name": item["reference"], "label": label, "source_id": item.get("source_id"), "knowledge_id": item.get("knowledge_id")}
        if label and name not in result:
            result.append(name)
    return result


# Pure recorded-identity analysis retained for product regression coverage.
def _parse(text, dialect=None):
    try:
        return sqlglot.parse_one(text, read=dialect)
    except (sqlglot.errors.SqlglotError, ValueError, TypeError):
        return None



def _body(tree):
    return tree.this if isinstance(tree, exp.Alias) else tree


def _key(tree):
    # SQLGlot normalizes SQL syntax; preserve qualified names and literal case.
    return _body(tree).sql()



def _formula_schema_context(expression, sql, schema, dialect, *, source_kind=None, identifier_case=None):
    """Resolve uniquely against physical records, never display-name fold keys."""
    tree, query = _parse(expression, dialect), _parse(sql, dialect)
    if tree is None or query is None:
        return None
    from rubiksql_hb.identifiers import RelationIdentifier
    from ..sources.identifier_case import column_key, identifier_policy, sql_identifier_key
    from sqlglot.optimizer.scope import traverse_scope

    # A bare dialect may represent several products (notably ES/MySQL). Missing
    # source facts therefore use exact matching rather than inventing a mode.
    kind, mode = identifier_policy(dialect, source_kind=source_kind, mode=identifier_case)
    physical_key = (lambda value: value.casefold()) if mode == "insensitive" else (lambda value: value)
    def token(identifier, *, column=False):
        return sql_identifier_key(identifier, mode, kind=kind, column=column)
    evidence_sources = {record.get("source_id"): record.get("physical_source_id") for record in schema["columns"]}
    def source_identity(record):
        source = record.get("physical_source_id") or evidence_sources.get(record.get("source_id"))
        # Legacy schemas/cached nodes may omit the stable source ID. Keep that
        # identity unknown in this schema; a delivery ID is only provenance.
        return source
    def column_identity(record):
        relation = RelationIdentifier.from_stable_id(record.get("physical_table", record["table"]))
        key = (source_identity(record), *(physical_key(part) if part is not None else None
                                         for part in (relation.catalog, relation.schema, relation.relation)))
        column = column_key(kind, record["column"]) if kind else record["column"]
        return key, column
    def physical_identity(record):
        relation = RelationIdentifier.from_stable_id(record.get("physical_table", record["table"]))
        column = column_key(kind, record["column"]) if kind else record["column"]
        return source_identity(record), relation.catalog, relation.schema, relation.relation, column
    try:
        grouped = {}
        for record in schema["columns"]:
            grouped.setdefault(physical_identity(record), []).append(record)
        columns = []
        for records in grouped.values():
            selected = dict(records[0])
            for field in ("declared_type", "label"):
                if not selected.get(field):
                    selected[field] = next((record[field] for record in records if record.get(field)), None)
            if len(records) > 1:
                provenance = []
                for record in records:
                    for origin in record.get("provenance") or [{"source_id": record.get("source_id"), "knowledge_id": record.get("knowledge_id")}]:
                        if origin not in provenance:
                            provenance.append(dict(origin))
                selected["provenance"] = provenance
            columns.append(selected)
        scopes = [scope for scope in traverse_scope(query)
                  if any(_key(projection) == _key(tree) for projection in scope.expression.selects)]
        if len(scopes) != 1:
            return None
        bindings = []
        for node, source in scopes[0].selected_sources.values():
            if not isinstance(source, exp.Table) or not isinstance(source.this, exp.Identifier):
                continue
            alias = source.args.get("alias")
            bindings.append((token(alias.this if alias is not None else source.this), source))
        def resolve(column):
            candidates = []
            for alias, table in bindings:
                qualifier = column.args.get("table")
                if qualifier is not None and token(qualifier) != alias:
                    continue
                if column.args.get("db") is not None and (table.args.get("db") is None or token(column.args["db"]) != token(table.args["db"])):
                    continue
                for record in columns:
                    relation, name = column_identity(record)
                    if relation[3] != token(table.this) or name != token(column.this, column=True):
                        continue
                    if table.args.get("db") is not None and relation[2] != token(table.args["db"]):
                        continue
                    if table.args.get("catalog") is not None and relation[1] != token(table.args["catalog"]):
                        continue
                    candidates.append(record)
            if len(candidates) != 1:
                return None
            selected = {key: value for key, value in candidates[0].items() if key not in {"physical_table", "physical_source_id"}}
            selected["table"] = candidates[0].get("physical_table", selected["table"])
            return selected
        return tree, scopes[0], resolve, column_identity, mode, columns
    except (ValueError, TypeError, KeyError, sqlglot.errors.SqlglotError):
        return None



def _formula_variants(expression, sql, schema, dialect, *, source_kind=None, identifier_case=None):
    """Keep subtraction, aggregation, denominator and output identity intact."""
    context = _formula_schema_context(expression, sql, schema, dialect,
                                      source_kind=source_kind, identifier_case=identifier_case)
    if context is None:
        return []
    tree, scope, resolve, column_identity, mode, _ = context
    try:
        operand_pairs = []
        for ratio in scope.expression.find_all(exp.Div):
            denominator_columns = list(ratio.expression.find_all(exp.Column))
            if len(denominator_columns) != 1:
                continue
            denominator = resolve(denominator_columns[0])
            for subtraction in ratio.this.find_all(exp.Sub):
                if isinstance(subtraction.this, exp.Column) and denominator is not None:
                    current = resolve(subtraction.this)
                    if current is not None and column_identity(current)[0] == column_identity(denominator)[0]:
                        operand_pairs.append((column_identity(current), denominator))
    except (ValueError, TypeError, KeyError, sqlglot.errors.SqlglotError):
        return []
    variants = []
    for index, subtraction in enumerate(tree.find_all(exp.Sub)):
        column = subtraction.this
        if not isinstance(column, exp.Column):
            continue
        current = resolve(column)
        if current is None:
            continue
        for identity, other in operand_pairs:
            if identity != column_identity(current) or identity == column_identity(other):
                continue
            alternative = tree.copy()
            quoted = bool(column.this.args.get("quoted")) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", other["column"])
            quoted = quoted or mode == "lower" and other["column"] != other["column"].lower() or mode == "upper" and other["column"] != other["column"].upper()
            list(alternative.find_all(exp.Sub))[index].this.set("this", exp.to_identifier(other["column"], quoted=quoted))
            rendered = alternative.sql(dialect=dialect)
            if any(item["expression"] == rendered for item in variants):
                continue
            variants.append({"expression": rendered, "source_id": other["source_id"],
                             "knowledge_id": other.get("knowledge_id"), "current_column": current, "other_column": other,
                             "alternative_origin": "recorded_formula_operand_choice", "executed": False,
                             "match_basis": "same_recorded_ratio_denominator_and_subtraction_columns",
                             "provenance": {"sql_expression": expression, "current_column": current, "other_column": other,
                                            "preserved": ["output_alias", "subtraction_other_operand", "aggregation", "denominator"],
                                            "business_equivalence": "not_established"}})
    return variants

