"""Source-owned physical name keys, separate from SQL token normalization.

MySQL's dialect reads lower_case_table_names during its ordinary initialization.
Unknown MySQL settings use exact matching: lack of metadata cannot widen access.
"""
from __future__ import annotations

from collections.abc import Mapping


def sql_case(traits, connection=None, *, dialect=None, source_info=None):
    mode = traits.identifier_case
    if mode != "mysql-server":
        return mode
    values = source_info or {}
    setting = values.get("lower_case_table_names")
    if setting is None:
        setting = getattr(dialect, "_casing", None)
    if setting is None and isinstance(connection, Mapping):
        setting = connection.get("lower_case_table_names")
    return "insensitive" if setting in (1, 2, "1", "2") else "exact"


def case_sensitive(kind, *, meta=None, connection=None, dialect=None, source_info=None):
    from .kinds import get

    stored = getattr(meta, "case_sensitive_names", None)
    if get(kind).sql.identifier_case == "mysql-server" and isinstance(stored, bool):
        return stored
    return sql_case(get(kind).sql, connection, dialect=dialect, source_info=source_info) != "insensitive"


def handle_case_sensitive(handle, kind):
    return case_sensitive(kind, dialect=getattr(getattr(handle, "engine", None), "dialect", None),
                          source_info=getattr(handle, "source_info", None))


def source_case(source):
    from .kinds import get

    traits = get(source.kind).sql
    if traits.identifier_case != "mysql-server":
        return traits.identifier_case
    handle = getattr(source, "_handle", None)
    stored = getattr(getattr(source, "meta", None), "case_sensitive_names", None)
    dialect = getattr(getattr(handle, "engine", None), "dialect", None)
    info = getattr(handle, "source_info", None) or {}
    mode = sql_case(get(source.kind).sql, getattr(getattr(source, "spec", None), "connection", None),
                    dialect=dialect, source_info=info)
    # Published metadata supplies a server observation before a query handle opens.
    observed = info.get("lower_case_table_names")
    if observed is None:
        observed = getattr(dialect, "_casing", None)
    if get(source.kind).sql.identifier_case == "mysql-server" and observed not in (0, 1, 2, "0", "1", "2") and stored is False:
        return "insensitive"
    return mode


def column_key(kind, value):
    # Existing column consumers casefolded all non-MySQL names; MySQL columns
    # retain that rule independently of lower_case_table_names.
    return value.casefold()


def sql_identifier_key(identifier, mode, *, kind=None, column=False):
    """Normalize a SQL token, retaining the quoted/physical-name distinction."""
    name = identifier.name
    from .kinds import REGISTRY
    if mode == "insensitive" or column and kind in REGISTRY and REGISTRY[kind].sql.identifier_case == "mysql-server":
        return name.casefold()
    if identifier.args.get("quoted"):
        return name
    return name.lower() if mode == "lower" else name.upper() if mode == "upper" else name


def identifier_policy(dialect=None, *, source_kind=None, mode=None):
    """Use known source facts; ambiguous or absent product information is exact."""
    from .kinds import REGISTRY
    inferred = {"postgres": "postgresql", "postgresql": "postgresql", "oracle": "oracle",
                "clickhouse": "clickhouse", "sqlite": "sqlite", "hive": "hive", "trino": "trino"}
    kind = source_kind if source_kind in REGISTRY else inferred.get(dialect)
    return kind, mode or (sql_case(REGISTRY[kind].sql) if kind and REGISTRY[kind].sql.identifier_case == "mysql-server" else "insensitive" if kind else "exact")


def configured_tables(spec, meta, *, mode=None):
    """Intersect a published catalog with the current configured source scope.

    Published knowledge is an observation, never an authority to expand the
    current allowlist. Local file sources retain their complete file catalog.
    """
    from .allowlist import parse_rules, expand_rules
    from .kinds import get

    # Non-MySQL scopes also exist without a connection specification (for
    # example a prepared SQLite workspace). Their published catalog is unchanged.
    kind = get(spec.kind if spec is not None else meta.source_kind)
    if kind.sql.identifier_case != "mysql-server":
        return list(meta.tables)
    rules = parse_rules("\n".join(spec.allowlist), kind.allowlist, kind.caps.pseudo_schema)
    exact = case_sensitive(spec.kind, meta=meta) if mode is None else mode != "insensitive"
    selected = set(expand_rules(rules, [(table.schema or kind.caps.pseudo_schema or "", table.name)
                                      for table in meta.tables], case_sensitive=exact, allow_empty=True,
                                style=kind.allowlist))
    return [table for table in meta.tables if (table.schema or kind.caps.pseudo_schema or "", table.name) in selected]


def configured_meta(spec, meta, *, mode=None):
    """Return a read view; never mutate a cached or on-disk knowledge version."""
    from dataclasses import replace
    tables = configured_tables(spec, meta, mode=mode)
    return replace(meta, tables=tables, source_metadata=meta.source_metadata if len(tables) == len(meta.tables) else {})


class ConfiguredWorkspace:
    """Apply the current source's table membership before metadata row reads."""

    def __init__(self, workspace, meta, narrowed):
        from rubiksql_hb.identifiers import RelationIdentifier
        self.workspace = workspace
        self.configured_table_names = {RelationIdentifier(table.name, table.schema or None).stable_id for table in narrowed.tables}
        self.configured_restricted = len(narrowed.tables) != len(meta.tables)
        self._catalog = meta
        self._exact = case_sensitive(meta.source_kind, meta=meta)

    def _permitted_reference(self, reference):
        from rubiksql_hb.identifiers import RelationIdentifier
        try:
            relation = RelationIdentifier.from_stable_id(reference)
        except (TypeError, ValueError):
            return False
        key = (lambda value: value) if self._exact else str.casefold
        matches = [table for table in self._catalog.tables if key(table.name) == key(relation.relation)
                   and (relation.schema is None or key(table.schema or "") == key(relation.schema))]
        return len(matches) == 1 and RelationIdentifier(matches[0].name, matches[0].schema or None).stable_id in self.configured_table_names

    def __getattr__(self, name):
        return getattr(self.workspace, name)

    def schema_names(self, source_id):
        """Narrow the shared name generation without changing its cached rows."""
        names = getattr(self.workspace, "schema_names", None)
        if callable(names):
            tables, columns = names(source_id)
        else:
            from ..hb.projected_rows import source_rows
            tables = source_rows(self.workspace, self.entities.Table, source_id, ["name"])
            columns = source_rows(self.workspace, self.entities.Column, source_id, ["table_name", "name"])
        return ([dict(row) for row in tables if row["name"] in self.configured_table_names],
                [dict(row) for row in columns if row["table_name"] in self.configured_table_names])

    def rows(self, entity, where=None, select=None, limit=None):
        name = entity.__name__
        if name == "DatabaseEntity" and self.configured_restricted:
            return []
        if name in {"TableEntity", "ColumnEntity", "EnumValueEntity", "SynonymEntity"}:
            field = "name" if name == "TableEntity" else "table_name"
            scope = {field: {"$in": sorted(self.configured_table_names)}}
            where = {"$and": [scope, where]} if where else scope
        hidden = None
        fields = list(select) if select is not None else None
        if self.configured_restricted and name in {"RuleEntity", "ExampleEntity"}:
            hidden = "tags" if name == "RuleEntity" else "tables"
            if fields is not None and hidden not in fields:
                fields.append(hidden)
            else:
                hidden = None
        options = {"select": fields}
        if limit is not None:
            options["limit"] = limit
        rows = self.workspace.rows(entity, where, **options)
        if self.configured_restricted and name == "RuleEntity":
            from rubiksql_hb.tools.knowledge import description_target
            rows = [row for row in rows if not (target := description_target(row.get("tags") or []))
                    or self._permitted_reference(target.get("table"))]
        elif self.configured_restricted and name == "ExampleEntity":
            rows = [row for row in rows if all(self._permitted_reference(table) for table in row.get("tables") or [])]
        return [{key: value for key, value in row.items() if key != hidden} for row in rows] if hidden else rows


def configured_view(workspace, meta, spec):
    narrowed = configured_meta(spec, meta)
    if len(narrowed.tables) == len(meta.tables):
        return workspace, narrowed
    return ConfiguredWorkspace(workspace, meta, narrowed), narrowed
