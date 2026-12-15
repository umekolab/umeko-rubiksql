"""One schema-level MySQL metadata read, with durable bounded pages.

SQLAlchemy's MySQL reflection obtains a SHOW CREATE per relation. Here the
information_schema catalog supplies the same stored names, type text, comments
and ordered constraints without reflecting each table again. The installed
SQLAlchemy parser still converts COLUMN_TYPE, so formatting follows its types.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.mysql.reflection import MySQLTableDefinitionParser, ReflectedState

from .allowlist import expand_rules, parse_rules
from .introspect import ColumnInfo, Schema, TableInfo
from .identifier_case import case_sensitive


# Bound result materialization and checkpoint units; this is not a table limit.
PAGE_SIZE = 1000

_TABLES = """SELECT TABLE_SCHEMA AS schema_name, TABLE_NAME AS table_name, TABLE_TYPE AS table_type,
    TABLE_COMMENT AS table_comment, TABLE_COLLATION AS table_collation,
    TABLE_ROWS AS table_rows, UPDATE_TIME AS update_time, CREATE_TIME AS create_time,
    DATA_LENGTH AS data_length, INDEX_LENGTH AS index_length, ENGINE AS engine
    FROM information_schema.TABLES WHERE TABLE_SCHEMA=:schema
    ORDER BY TABLE_NAME LIMIT :page_size OFFSET :offset"""

_COLUMNS = """SELECT c.TABLE_NAME AS table_name, c.COLUMN_NAME AS column_name,
    c.COLUMN_TYPE AS column_type, c.IS_NULLABLE AS is_nullable,
    c.COLUMN_DEFAULT AS column_default, c.COLUMN_COMMENT AS column_comment,
    c.CHARACTER_SET_NAME AS character_set_name, c.COLLATION_NAME AS collation_name,
    co.IS_DEFAULT AS collation_is_default,
    c.EXTRA AS extra, c.ORDINAL_POSITION AS ordinal_position
    FROM information_schema.COLUMNS AS c
    LEFT JOIN information_schema.COLLATIONS AS co ON co.COLLATION_NAME=c.COLLATION_NAME
    WHERE c.TABLE_SCHEMA=:schema AND c.TABLE_NAME IN :names
    ORDER BY c.TABLE_NAME, c.ORDINAL_POSITION LIMIT :page_size OFFSET :offset"""

_KEYS = """SELECT TABLE_NAME AS table_name, CONSTRAINT_NAME AS constraint_name,
    COLUMN_NAME AS column_name, ORDINAL_POSITION AS ordinal_position,
    REFERENCED_TABLE_SCHEMA AS referred_schema, REFERENCED_TABLE_NAME AS referred_table,
    REFERENCED_COLUMN_NAME AS referred_column
    FROM information_schema.KEY_COLUMN_USAGE
    WHERE TABLE_SCHEMA=:schema AND TABLE_NAME IN :names
    AND (CONSTRAINT_NAME='PRIMARY' OR REFERENCED_TABLE_NAME IS NOT NULL)
    ORDER BY TABLE_NAME, CONSTRAINT_NAME, ORDINAL_POSITION LIMIT :page_size OFFSET :offset"""

_REFERENCES = """SELECT TABLE_NAME AS table_name, CONSTRAINT_NAME AS constraint_name,
    UPDATE_RULE AS update_rule, DELETE_RULE AS delete_rule
    FROM information_schema.REFERENTIAL_CONSTRAINTS
    WHERE CONSTRAINT_SCHEMA=:schema AND TABLE_NAME IN :names
    ORDER BY TABLE_NAME, CONSTRAINT_NAME LIMIT :page_size OFFSET :offset"""


def _pages(engine, query: str, schema: str, section: str, checkpoint, *, names=None):
    offset = 0
    while True:
        params = {"schema": schema, "page_size": PAGE_SIZE, "offset": offset}
        if names is not None:
            params["names"] = names

        def read_page():
            with engine.connect() as connection:
                scoped_query = query
                if case_sensitive("mysql", dialect=engine.dialect):
                    # information_schema strings often use an insensitive collation
                    # even when physical database/table names are case-sensitive.
                    for component in ("c.TABLE_SCHEMA", "TABLE_SCHEMA", "CONSTRAINT_SCHEMA"):
                        scoped_query = scoped_query.replace(component + "=:schema", "BINARY " + component + "=BINARY :schema")
                    scoped_query = scoped_query.replace("c.TABLE_NAME IN :names", "BINARY c.TABLE_NAME IN :names")
                    if "BINARY c.TABLE_NAME" not in scoped_query:
                        scoped_query = scoped_query.replace("TABLE_NAME IN :names", "BINARY TABLE_NAME IN :names")
                statement = sa.text(scoped_query)
                if names is not None:
                    statement = statement.bindparams(sa.bindparam("names", expanding=True))
                return [dict(row) for row in connection.execute(statement, params).mappings()]

        key = json.dumps(["mysql_metadata", schema, section, offset])
        page = checkpoint.compute(key, read_page) if checkpoint is not None else read_page()
        yield from page
        if len(page) < PAGE_SIZE:
            break
        offset += PAGE_SIZE


def _column_type(parser, row: dict[str, Any], table: dict[str, Any]) -> str:
    # Parse a local column definition, not a query or a table's CREATE statement.
    # The name is fixed: only the reflected type is used from the parser result.
    definition = "  " + parser.preparer.quote_identifier("rubik_column") + " " + str(row["column_type"])
    collation = row.get("collation_name")
    # MySQL Inspector reflects views through DESCRIBE, which omits collation.
    if table.get("table_type") != "VIEW" and collation:
        if collation != table.get("table_collation") and row.get("character_set_name"):
            definition += " CHARACTER SET " + str(row["character_set_name"])
        # MySQL SHOW CREATE keeps non-primary collations even when they are
        # also the table default. Preserve its 0900 cross-default exception.
        non_primary = str(row.get("collation_is_default", "No")).casefold() != "yes"
        if non_primary or collation == "utf8mb4_0900_ai_ci" and collation != table.get("table_collation"):
            definition += " COLLATE " + str(collation)
    state = ReflectedState()
    parser._parse_column(definition, state)
    if not state.columns:
        raise ValueError("MySQL column type could not be reflected")
    return str(state.columns[0]["type"])


def _table_from_record(record):
    payload = dict(record)
    payload["columns"] = [ColumnInfo(**column) for column in payload["columns"]]
    return TableInfo(**payload)


def introspect_mysql(engine, spec, *, checkpoint=None, on_table=None, allow_missing_tables=False) -> Schema:
    """Read only configured schemas; detail queries include only selected tables.

    Pages and final table records live in the existing per-build checkpoint.
    Successful pages survive failure of any later query; a resumed call consumes
    those observations instead of starting another source read.
    """
    kd = spec.kind_def
    rules = parse_rules("\n".join(spec.allowlist), kd.allowlist, kd.caps.pseudo_schema)
    table_rows: dict[tuple[str, str], dict[str, Any]] = {}
    catalog = []
    for schema in dict.fromkeys(rule.schema for rule in rules):
        for row in _pages(engine, _TABLES, schema, "tables", checkpoint):
            identity = (str(row.get("schema_name") or schema), str(row["table_name"]))
            table_rows[identity] = row
            catalog.append(identity)
    selected = expand_rules(
        rules, catalog, case_sensitive=case_sensitive(spec.kind, connection=spec.connection, dialect=engine.dialect),
        allow_empty=allow_missing_tables, style=kd.allowlist,
    )
    selected_by_schema: dict[str, list[str]] = defaultdict(list)
    for schema, name in selected:
        selected_by_schema[schema].append(name)

    parser = MySQLTableDefinitionParser(engine.dialect, engine.dialect.identifier_preparer)
    metadata: dict[tuple[str, str], dict[str, Any]] = {}
    for schema, names in selected_by_schema.items():
        columns: dict[str, list[dict[str, Any]]] = defaultdict(list)
        keys: dict[str, list[dict[str, Any]]] = defaultdict(list)
        references = {}
        for row in _pages(engine, _COLUMNS, schema, "columns", checkpoint, names=names):
            columns[str(row["table_name"])].append(row)
        for row in _pages(engine, _KEYS, schema, "keys", checkpoint, names=names):
            keys[str(row["table_name"])].append(row)
        for row in _pages(engine, _REFERENCES, schema, "references", checkpoint, names=names):
            references[(str(row["table_name"]), str(row["constraint_name"]))] = row
        for name in names:
            metadata[(schema, name)] = {"columns": columns[name], "keys": keys[name], "references": references}

    tables = []
    total = len(selected)
    for index, (schema, name) in enumerate(selected):
        if on_table is not None:
            on_table(f"{schema}.{name}", index, total)

        def read_table():
            row = table_rows[(schema, name)]
            details = metadata[(schema, name)]
            primary_key = []
            foreign_by_name = {}
            for key in details["keys"]:
                if key["constraint_name"] == "PRIMARY":
                    primary_key.append(str(key["column_name"]))
                elif key.get("referred_table") is not None:
                    constraint_name = str(key["constraint_name"])
                    if constraint_name not in foreign_by_name:
                        ref = details["references"].get((name, constraint_name), {})
                        options = {
                            option: ref[field] for option, field in (("onupdate", "update_rule"), ("ondelete", "delete_rule"))
                            if ref.get(field) not in (None, "NO ACTION")
                        }
                        foreign_by_name[constraint_name] = {
                            "name": constraint_name, "constrained_columns": [],
                            "referred_schema": key.get("referred_schema") or schema,
                            "referred_table": str(key["referred_table"]),
                            "referred_columns": [], "options": options,
                        }
                    fk = foreign_by_name[constraint_name]
                    fk["constrained_columns"].append(str(key["column_name"]))
                    fk["referred_columns"].append(str(key["referred_column"]))
            foreign_keys = list(foreign_by_name.values())
            fk_refs = {}
            for fk in foreign_keys:
                target = f'{fk["referred_schema"]}.{fk["referred_table"]}'
                for local, remote in zip(fk["constrained_columns"], fk["referred_columns"], strict=True):
                    fk_refs.setdefault(local, f"{target}.{remote}")
            is_view = row["table_type"] == "VIEW"
            raw_comment = None if is_view else row.get("table_comment")
            reflected_columns = []
            for column in details["columns"]:
                column_name = str(column["column_name"])
                # The existing view DESCRIBE path does not return comments.
                comment = None if is_view else column.get("column_comment")
                reflected_columns.append(ColumnInfo(
                    name=column_name, type=_column_type(parser, column, row),
                    nullable=column["is_nullable"] == "YES", pk=column_name in primary_key,
                    fk_ref=fk_refs.get(column_name), comment=str(comment).strip() or None if comment is not None else None,
                    raw_comment=comment, default=column.get("column_default"),
                ))
            count = row.get("table_rows")
            change = {key: row.get(key) for key in ("update_time", "create_time", "table_rows", "data_length", "index_length", "engine")}
            return asdict(TableInfo(
                schema=schema, name=name, columns=reflected_columns, is_view=is_view,
                comment=str(raw_comment).strip() or None if raw_comment is not None else None,
                raw_comment=raw_comment, primary_key=primary_key, foreign_keys=foreign_keys,
                row_count_estimate=int(count) if count is not None else None, source_change=change,
            ))

        key = json.dumps(["mysql_table", schema, name])
        saved = checkpoint.compute(key, read_table) if checkpoint is not None else read_table()
        tables.append(_table_from_record(saved))
    return Schema(tables=tables)
