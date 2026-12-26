"""Request-local source, permission and model adapters for main tool bodies."""
from __future__ import annotations

import copy
import json
import logging
import time
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from types import SimpleNamespace
from typing import Any
from rubiksql_hb.embedding import application_embedding
from rubiksql_hb.rule_failures import record_rule_failure
from rubiksql_hb.identifiers import RelationIdentifier
from rubiksql_hb.model_render import personal_origin_text
from rubiksql_hb.redaction import public_error_envelope, public_error_text
from rubiksql_hb.tools.schema import fuzzy_enum_values as _core_fuzzy_enum_values
from rubiksql_hb.tools.knowledge import description_target, personal_rule_identity, rule_origin, rule_owner as rule_owner_of
from rubiksql_hb.tools.sql import ExternalRelationScope
from ..sources.kinds import get as get_kind
from ..sources.kinds.engine import resolve
from .column_index import search_columns_exact
from .persisted_generation import writing_generation
from .chroma_freshness import native_write

log = logging.getLogger(__name__)
_SOURCE = ContextVar("main_tool_source")
_OWNER = ContextVar("main_tool_rule_owner", default="")
_RUN_DESCRIPTIONS = ContextVar("main_tool_run_descriptions", default=())
_RUN_SYNONYMS = ContextVar("main_tool_run_synonyms", default=())
_RUN_EXAMPLES = ContextVar("main_tool_run_examples", default=())

_CROSS_SCOPE_FIELDS = {"profile_desc", "profile_metrics", "knowledge_metadata"}


def _application_where(condition):
    """Preserve the existing get_rules exclusion shorthand before adding scope.

    This exact app request is supported by _MainQuery; $nin is not a registered
    HB operator and is deliberately not accepted elsewhere in the grammar.
    """
    if (isinstance(condition, dict) and set(condition) == {"object_id"}
            and isinstance(condition["object_id"], dict)
            and set(condition["object_id"]) == {"$nin"}):
        return {"$not": {"object_id": {"$in": condition["object_id"]["$nin"]}}}
    return condition


def _check_scoped_expression(value, *, copied_descriptions=False):
    """Mixed-scope profiles may be read after projection, never queried before it."""
    fields = _CROSS_SCOPE_FIELDS | {"desc"} if copied_descriptions else _CROSS_SCOPE_FIELDS
    if isinstance(value, dict):
        for key, nested in value.items():
            if key in fields:
                raise PermissionError("filtering shared profile fields requires access to all source tables")
            if key in {"field", "group_by", "order", "order_by"}:
                names = nested if isinstance(nested, list) else [nested]
                if any(isinstance(name, str) and name.lstrip("-") in fields for name in names):
                    raise PermissionError("aggregating shared profile fields requires access to all source tables")
            _check_scoped_expression(nested, copied_descriptions=copied_descriptions)
    elif isinstance(value, list):
        for nested in value:
            _check_scoped_expression(nested, copied_descriptions=copied_descriptions)


@dataclass(frozen=True)
class _ProductRelation(RelationIdentifier):
    """The core quotes relations for four identifier dialects (oracle / sqlite / trino / hive).

    Each product source kind names the one whose quoting it shares (``SqlTraits.core_identifier_dialect``:
    PostgreSQL quotes like trino, MySQL / ClickHouse like hive); ``quote_as`` carries it, so the core's
    ``to_sql(<driver dialect>)`` renders the right quotes without knowing the product kinds.
    """
    quote_as: str | None = None

    def to_sql(self, dialect):
        return RelationIdentifier.to_sql(self, self.quote_as or _core_identifier_dialect(dialect))


def _core_identifier_dialect(dialect):
    """A kind name or fixed sqlglot dialect -> that kind's core identifier dialect; anything else passes through."""
    from ..sources.kinds import REGISTRY

    for kd in REGISTRY.values():
        if dialect in (kd.kind, kd.sql.sqlglot_dialect):
            return resolve(kd.sql.core_identifier_dialect, {})
    return dialect


def _relation_refs(source):
    kd = get_kind(source.kind)
    quote_as = resolve(kd.sql.core_identifier_dialect, source.spec.connection)
    return tuple(_ProductRelation(t.name, t.schema or None, quote_as=quote_as) for t in source.visible_tables)


def _project_row(row, *, copied_descriptions=False):
    row = copy.deepcopy(row)
    if isinstance(row.get("profile_metrics"), dict):
        row["profile_metrics"].pop("same_name_comparisons", None)
    for field in (("profile_desc", "desc") if copied_descriptions else ("profile_desc",)):
        if isinstance(row.get(field), str):
            # desc may now contain a copied profile. Apply the same projection
            # even when callers select desc without profile_desc or metadata.
            own = row[field].split("Automatically assembled from schema and supplied documentation:", 1)[0]
            row[field] = "\n".join(line for line in own.splitlines() if not line.startswith("same_name_comparisons:"))
    return row


class _ScopedFrame:
    def __init__(self, frame, copied_descriptions=False, *, restricted=True, overlay=None, hidden_fields=()):
        self._frame = frame
        self._copied_descriptions = copied_descriptions
        self._restricted = restricted
        self._overlay = overlay
        self._hidden_fields = hidden_fields

    def rows(self):
        rows = self._frame.rows()
        if self._restricted:
            rows = [_project_row(row, copied_descriptions=self._copied_descriptions) for row in rows]
        rows = [self._overlay(row) for row in rows] if self._overlay else rows
        return [{key: value for key, value in row.items() if key not in self._hidden_fields} for row in rows] if self._hidden_fields else rows

    def to_dict(self, *args, **kwargs):
        original = self._frame.to_dict(*args, **kwargs)
        rows = self.rows()
        columns = [column for column in original["columns"] if column not in self._hidden_fields]
        if original.get("rows") and isinstance(original["rows"][0], list):
            rows = [[row.get(column) for column in columns] for row in rows]
        return {**original, "columns": columns, "rows": rows}

    def __getattr__(self, name):
        return getattr(self._frame, name)


class _MainQuery:
    def __init__(self, query, restricted=False, copied_descriptions=False, overlay=None, hidden_fields=()):
        self._query = query
        self._restricted = restricted
        self._copied_descriptions = copied_descriptions
        self._overlay = overlay
        self._hidden_fields = hidden_fields

    def execute(self, *args, **kwargs):
        frame = self._query.execute(*args, **kwargs)
        return _ScopedFrame(frame, self._copied_descriptions, restricted=self._restricted, overlay=self._overlay,
                            hidden_fields=self._hidden_fields) if self._restricted or self._overlay else frame

    def __getattr__(self, name):
        method = getattr(self._query, name)
        if not callable(method):
            return method
        def invoke(*args, **kwargs):
            hidden_fields = self._hidden_fields
            if self._overlay and name == "select":
                hidden_fields = ()
                if "desc" in args and "object_id" not in args:
                    args = (*args, "object_id")
                    hidden_fields = ("object_id",)
            if self._restricted and name in {"where", "having", "group_by", "aggregate", "order_by"}:
                _check_scoped_expression(list(args), copied_descriptions=self._copied_descriptions)
                _check_scoped_expression(kwargs, copied_descriptions=self._copied_descriptions)
            if name == "where" and args and isinstance(args[0], dict):
                args = (_application_where(args[0]), *args[1:])
            result = method(*args, **kwargs)
            return _MainQuery(result, self._restricted, self._copied_descriptions, self._overlay, hidden_fields) if hasattr(result, "execute") else result
        return invoke


class _RuleGenerationQuery:
    """Replay a native rule read if its ownership snapshot changed in flight."""

    def __init__(self, create, generation, query, steps=()):
        self._create, self._generation = create, generation
        self._query, self._steps = query, steps

    def execute(self, *args, **kwargs):
        while True:
            generation = self._generation()
            query = self._create()
            for name, positional, named in self._steps:
                query = getattr(query, name)(*positional, **named)
            frame = query.execute(*args, **kwargs)
            if self._generation() == generation:
                return frame

    def __getattr__(self, name):
        method = getattr(self._query, name)
        if not callable(method):
            return method
        def invoke(*args, **kwargs):
            positional, named = copy.deepcopy((args, kwargs))
            result = method(*args, **kwargs)
            if hasattr(result, "execute"):
                return _RuleGenerationQuery(self._create, self._generation, result,
                                            (*self._steps, (name, positional, named)))
            return result
        return invoke


def _consistent_rule_read(method):
    @wraps(method)
    def read(self, entity, *args, **kwargs):
        if (self._entity(entity).__name__ != "RuleEntity" or
                not callable(getattr(self.workspace, "cache_generation", None))):
            return method(self, entity, *args, **kwargs)
        while True:
            generation = self.cache_generation("rules")
            result = method(self, entity, *args, **kwargs)
            if self.cache_generation("rules") == generation:
                return result
    return read


def relation_id(table: Any) -> str:
    return RelationIdentifier(relation=table.name, schema=table.schema or None).stable_id


class MainWorkspace:
    """Map main classes to this version's dimension and scope before queries.

    ``rule_owner`` set (a user's key, or "" for nobody): rules other users saved are
    removed before every rule query, so retrieval, trigger hooks and query_knowledge
    never return them and they never take a Top-K slot.
    """
    def __init__(self, workspace, *, source_id: str | None = None, allowed: set[str] | None = None, hide_overview: bool = False,
                 rule_owner: str | None = None, configured_restriction: bool = False,
                 public_catalog: bool = False):
        self.public_catalog = public_catalog
        self.workspace = workspace
        self._raw = workspace._ws
        self.source_id = source_id
        self.allowed = allowed
        self.hide_overview = hide_overview
        self.rule_owner = rule_owner
        self.configured_restriction = configured_restriction
        self._foreign: list[str] | None = None
        self._descriptions: dict[str, dict[Any, dict]] | None = None

    def _load_descriptions(self):
        """Resolve the asking user's targets for the current source epochs."""
        self._descriptions = {"TableEntity": {}, "ColumnEntity": {}}
        if not self.source_id:
            return
        # Host-selected run descriptions are request scoped. They must win over
        # baked metadata and never enter cached_metadata or the shared workspace.
        run_items = () if self.public_catalog else _RUN_DESCRIPTIONS.get()
        for raw in run_items:
            if not isinstance(raw, dict):
                continue
            sid = raw.get("source_id") or raw.get("logical_source_id")
            if sid is not None and str(sid) != str(self.source_id):
                continue
            table = raw.get("table_name", raw.get("table"))
            if not isinstance(table, str) or not table.strip():
                continue
            column = raw.get("column_name", raw.get("column"))
            kind = "column" if isinstance(column, str) and column.strip() else "table"
            column = column.strip() if kind == "column" else None
            content = raw.get("content", raw.get("desc", ""))
            if content is None:
                content = ""
            item = {"content": str(content), "origin": "run"}
            index = self._descriptions["ColumnEntity" if column else "TableEntity"]
            raw_table = table
            candidates = [raw_table]
            if "." not in raw_table:
                candidates.append(RelationIdentifier(schema="main", relation=raw_table).stable_id)
            # A desc-only projection can identify a row solely by object_id.
            from .projected_rows import source_rows
            entity = self.workspace.entities.Column if column else self.workspace.entities.Table
            for candidate in candidates:
                index[(candidate, column)] = item
                filters = dict(table_name=candidate, name=column) if column else dict(name=candidate)
                for match in source_rows(self.workspace, entity, self.source_id, ["object_id"], equal=filters):
                    index[("id", str(match["object_id"]))] = item
        if not self.rule_owner:
            return
        cached = getattr(self.workspace, "cached_metadata", None)
        if callable(cached):
            personal = cached("descriptions", (self.source_id, self.rule_owner), self._description_map)
            for entity_name, values in personal.items():
                for key, value in values.items():
                    self._descriptions[entity_name].setdefault(key, value)
        else:
            personal = self._description_map()
            for entity_name, values in personal.items():
                for key, value in values.items():
                    self._descriptions[entity_name].setdefault(key, value)

    def _description_map(self):
        from .projected_rows import source_rows
        result = {"TableEntity": {}, "ColumnEntity": {}}
        read_owners = getattr(self.workspace, "rule_owners", None)
        read_rules = getattr(self.workspace, "rule_metadata", None)
        rules = (read_owners(self.source_id).get(self.rule_owner, ()) if callable(read_owners) else
                 read_rules(self.source_id) if callable(read_rules) else source_rows(
            self.workspace, self.workspace.entities.Rule, self.source_id, ["object_id", "db_id", "title", "tags", "desc"]))
        targets = [(target, {**personal_rule_identity(row, self), "content": row.get("desc") or ""}) for row in rules
                   if rule_owner_of(row.get("tags")) == self.rule_owner and (target := description_target(row.get("tags")))]
        for entity_name, entity, kind in (("TableEntity", self.workspace.entities.Table, "table"),
                                           ("ColumnEntity", self.workspace.entities.Column, "column")):
            wanted = {(target["table"], target["column"]): desc for target, desc in targets if target["kind"] == kind}
            if not wanted:
                continue
            fields = ["object_id", "name"] + (["table_name"] if kind == "column" else [])
            for key, description in wanted.items():
                filters = {"name": key[0]} if kind == "table" else {"table_name": key[0], "name": key[1]}
                rows = source_rows(self.workspace, entity, self.source_id, fields, equal=filters)
                for row in rows:
                    result[entity_name][("id", str(row["object_id"]))] = description
                    result[entity_name][key] = description
        return result

    def _overlay(self, entity):
        name = entity.__name__
        if name not in {"TableEntity", "ColumnEntity"} or not self.source_id:
            return None
        self._load_descriptions()
        overrides = self._descriptions[name]
        if not overrides:
            return None

        def replace(row):
            if "desc" not in row:
                return row
            if row.get("object_id") is not None:
                key = ("id", str(row["object_id"]))
            else:
                key = (row.get("name"), None) if name == "TableEntity" else (row.get("table_name"), row.get("name"))
            # Host run descriptions are keyed by logical table/column names,
            # while persisted rows also carry an opaque object_id. Fall back to
            # the stable schema names when no owner rule has an id-keyed entry.
            if key not in overrides:
                key = ((row.get("name"), None) if name == "TableEntity"
                       else (row.get("table_name"), row.get("name")))
            if key not in overrides:
                return row
            # Run overlays are authoritative. An empty value explicitly clears a
            # baked description during a rebuild or deletion catch-up.
            item = copy.deepcopy(overrides[key])
            description, origin = item["content"], item["origin"]
            if origin == "run":
                return {**row, "personal_description": item, "desc": description}
            item["public_content"] = row.get("desc") or ""
            heading = "Personal description (higher priority)" if origin in {"hand", "confirmed"} else "Personal description"
            return {**row, "personal_description": item, "desc": (
                f"Public description:\n{row.get('desc') or ''}"
                f"\n\n{heading}:\n{personal_origin_text(origin)}\n{description}"
            )}
        return replace

    def _foreign_rules(self, entity) -> list[str]:
        # Keep the product's generation-aware ownership cache and bind any
        # configured table exclusion to this facade's exact allowed set.
        restricted = self.configured_restriction and self.allowed is not None
        def hidden(row):
            owner = rule_owner_of(row.get("tags"))
            target = description_target(row.get("tags") or []) if restricted else None
            return ((self.rule_owner is not None and owner is not None and owner != self.rule_owner)
                    or bool(target and target.get("table") not in self.allowed))
        if callable(getattr(self.workspace, "cached_metadata", None)) or self._foreign is None:
            read = getattr(self.workspace, "rule_metadata", None)
            if callable(read) and self.source_id is not None:
                def load():
                    owners = getattr(self.workspace, "rule_owners", None)
                    if callable(owners) and not restricted:
                        return sorted(str(row["object_id"]) for owner, rows in owners(self.source_id).items()
                                      if self.rule_owner is not None and owner is not None and owner != self.rule_owner for row in rows)
                    return sorted(str(row["object_id"]) for row in read(self.source_id) if hidden(row))
                key = (self.source_id, self.rule_owner, "foreign")
                if restricted:
                    key += ("configured", tuple(sorted(self.allowed)))
                self._foreign = self.workspace.cached_metadata("rules", key, load)
            else:
                query = self._raw.query(entity)
                if self.source_id is not None:
                    query = query.where({"db_id": {"$eq": self.source_id}})
                rows = query.select("object_id", "tags").execute().rows()
                self._foreign = sorted(str(row["object_id"]) for row in rows if hidden(row))
        return self._foreign

    def cache_generation(self, group):
        read = getattr(self.workspace, "cache_generation", None)
        return read(group) if callable(read) else None

    def _configured_rule_rows(self, rows):
        if not self.configured_restriction or self.allowed is None:
            return rows
        return [row for row in rows
                if not (target := description_target(row.get("tags") or []))
                or target.get("table") in self.allowed]

    def own_rule_rows(self, db_id):
        read = getattr(self.workspace, "rule_metadata", None)
        if not callable(read) or db_id != self.source_id:
            return None
        def load():
            owners = getattr(self.workspace, "rule_owners", None)
            if callable(owners):
                return owners(db_id).get(self.rule_owner, []) if self.rule_owner else []
            return [row for row in read(db_id) if self.rule_owner and rule_owner_of(row.get("tags")) == self.rule_owner]
        return self._configured_rule_rows(self.workspace.cached_metadata("rules", (db_id, self.rule_owner, "own"), load))

    def rule_trigger_rows(self, db_id):
        read = getattr(self.workspace, "rule_metadata", None)
        if not callable(read) or db_id != self.source_id:
            return None
        return self._configured_rule_rows(self.workspace.cached_metadata("rules", (db_id, self.rule_owner, "triggers"), lambda: [
            row for row in read(db_id) if row.get("triggers") and
            (self.rule_owner is None or rule_owner_of(row.get("tags")) in (None, self.rule_owner))]))

    def rule_trigger_matches(self, db_id, text, exclude_ids=None):
        if self.source_id is not None and self.source_id != db_id:
            return []
        rows = self._read_sidecar(lambda sidecar: sidecar.match_triggers(db_id, text, exclude_ids=exclude_ids))
        if rows is None:
            return None
        return self._configured_rule_rows([row for row in rows if self.rule_owner is None or rule_owner_of(row.get("tags")) in (None, self.rule_owner)])

    def sampled_columns(self, db_id):
        if self.source_id is not None and db_id != self.source_id:
            return set()
        sampled = self._read_sidecar(lambda sidecar: sidecar.sampled_columns(db_id))
        if sampled is not None:
            return sampled if self.allowed is None else {key for key in sampled if key[0] in self.allowed}
        def load():
            from .projected_rows import source_rows
            rows = source_rows(self.workspace, self.workspace.entities.Column, db_id,
                               ["table_name", "name", "knowledge_metadata", "profile_metrics"])
            return {(row.get("table_name"), row.get("name")) for row in rows
                    if (row.get("knowledge_metadata") or {}).get("enum_from_sample") or
                    (row.get("profile_metrics") or {}).get("from_sample") or
                    ((row.get("profile_metrics") or {}).get("sampling") or {}).get("sampled")}
        cached = getattr(self.workspace, "cached_metadata", None)
        sampled = cached("names", (db_id, "sampled"), load) if callable(cached) else load()
        return sampled if self.allowed is None else {key for key in sampled if key[0] in self.allowed}

    def table_counts(self, db_id):
        if self.source_id is not None and db_id != self.source_id:
            return {}
        counts = self._read_sidecar(lambda sidecar: sidecar.table_counts(db_id))
        if counts is not None:
            return counts if self.allowed is None else {name: row for name, row in counts.items() if name in self.allowed}
        def load():
            from .projected_rows import source_rows
            from rubiksql_hb.knowledge_provenance import table_row_count
            return {row["name"]: table_row_count(row) for row in source_rows(
                self.workspace, self.workspace.entities.Table, db_id, ["name", "n_rows", "knowledge_metadata"])}
        cached = getattr(self.workspace, "cached_metadata", None)
        counts = cached("names", (db_id, "counts"), load) if callable(cached) else load()
        return counts if self.allowed is None else {name: row for name, row in counts.items() if name in self.allowed}

    def schema_names(self, db_id):
        tables, columns = self.workspace.schema_names(db_id)
        if self.source_id is not None and db_id != self.source_id:
            return [], []
        if self.allowed is None:
            return tables, columns
        return ([row for row in tables if row["name"] in self.allowed],
                [row for row in columns if row["table_name"] in self.allowed])

    def visible_table_names(self, db_id):
        if self.source_id is not None and self.source_id != db_id:
            return []
        def load():
            from .projected_rows import source_rows
            rows = self._read_sidecar(lambda sidecar: sidecar.rows(self.workspace.entities.Table,
                where={"db_id": {"$eq": db_id}}, fields=["name"], order=["object_id"]))
            if rows is not None:
                return [row["name"] for row in rows]
            return [row["name"] for row in source_rows(self.workspace, self.workspace.entities.Table, db_id, ["name"])]
        cached = getattr(self.workspace, "cached_metadata", None)
        names = cached("names", (db_id, "visible_tables"), load) if callable(cached) else load()
        return names if self.allowed is None else [name for name in names if name in self.allowed]

    def _sidecar(self):
        prepare = getattr(self.workspace, "knowledge_sidecar", None)
        return prepare() if callable(prepare) else None

    def _read_sidecar(self, read):
        reader = getattr(self.workspace, "read_knowledge_sidecar", None)
        if callable(reader):
            return reader(read)
        from .knowledge_index import SidecarUnavailable
        for _ in range(2):
            sidecar = self._sidecar()
            if sidecar is None:
                return None
            try:
                with sidecar.reading():
                    return read(sidecar)
            except SidecarUnavailable:
                continue
        return None

    @_consistent_rule_read
    def sidecar_records(self, entity, *, where=None, fields=None, order=None, offset=0, limit=None):
        where = _application_where(where)
        actual = self._entity(entity)
        scope = self._scope(actual)
        where = {"$and": [scope, where]} if scope and where else scope or where
        copied = actual.__name__ in {"TableEntity", "ColumnEntity"}
        if self.hide_overview:
            _check_scoped_expression(where, copied_descriptions=copied)
        overlay = self._overlay(actual)
        selected = list(fields) if fields is not None else None
        hidden_id = bool(overlay and selected is not None and "desc" in selected and "object_id" not in selected)
        if hidden_id:
            selected.append("object_id")
        rows = self._read_sidecar(lambda sidecar: sidecar.rows(
            actual, where=where, fields=selected, order=order, limit=limit, offset=offset))
        if rows is None:
            return None
        if self.hide_overview:
            rows = [_project_row(row, copied_descriptions=copied) for row in rows]
        if overlay:
            rows = [overlay(row) for row in rows]
        return [{key: value for key, value in row.items() if key != "object_id"} for row in rows] if hidden_id else rows

    @_consistent_rule_read
    def sidecar_frame(self, entity, spec):
        from rubiksql_hb.query_policy import validate_query_spec
        validate_query_spec(spec)
        actual = self._entity(entity)
        body = copy.deepcopy(spec)
        scope = self._scope(actual)
        if scope:
            body["filter"] = {"$and": [scope, body["filter"]]} if body.get("filter") else scope
        copied = actual.__name__ in {"TableEntity", "ColumnEntity"}
        if self.hide_overview:
            _check_scoped_expression({key: val for key, val in body.items() if key not in {"select", "limit", "offset"}}, copied_descriptions=copied)
        overlay = self._overlay(actual) if not body.get("aggregate") and not body.get("group_by") else None
        hidden_id = bool(overlay and "desc" in (body.get("select") or []) and "object_id" not in body["select"])
        if hidden_id:
            body["select"].append("object_id")
        frame = self._read_sidecar(lambda sidecar: sidecar.frame(actual, body))
        if frame is None:
            return None
        rows = frame["rows"]
        if self.hide_overview:
            rows = [_project_row(row, copied_descriptions=copied) for row in rows]
        if overlay:
            rows = [overlay(row) for row in rows]
        if hidden_id:
            rows = [{key: val for key, val in row.items() if key != "object_id"} for row in rows]
        return {**frame, "columns": [key for key in frame["columns"] if not hidden_id or key != "object_id"], "rows": rows}

    @_consistent_rule_read
    def sidecar_search_vectors(self, entity, db_id, field, query_vector, top_k, *, where=None, exact=None):
        where = _application_where(where)
        actual = self._entity(entity)
        if actual.__name__ not in {"RuleEntity", "ExampleEntity"}:
            return None
        scope = self._scope(actual)
        where = {"$and": [scope, where]} if scope and where else scope or where
        return self._read_sidecar(lambda sidecar: sidecar.search(actual, field, query_vector, top_k, db_id=db_id, where=where))

    def _entity(self, entity):
        return self.workspace.entities.resolve(entity)

    def _scope(self, entity) -> dict:
        clauses = []
        if self.source_id is not None:
            clauses.append({"db_id": {"$eq": self.source_id}})
        if self.allowed is not None:
            field = "name" if entity.__name__ == "TableEntity" else "table_name"
            if entity.__name__ in {"TableEntity", "ColumnEntity", "EnumValueEntity", "SynonymEntity"}:
                clauses.append({field: {"$in": sorted(self.allowed)}})
            elif entity.__name__ == "DatabaseEntity" and self.hide_overview:
                clauses.append({"object_id": {"$eq": "__outside_authorized_scope__"}})
        if entity.__name__ == "RuleEntity" and (self.rule_owner is not None or self.configured_restriction and self.allowed is not None) and (foreign := self._foreign_rules(entity)):
            clauses.append({"$not": {"object_id": {"$in": foreign}}})
        return {"$and": clauses} if clauses else {}

    def query(self, entity):
        actual = self._entity(entity)
        def create():
            query = self._raw.query(actual)
            scope = self._scope(actual)
            return query.where(scope) if scope else query
        query = create()
        if actual.__name__ == "RuleEntity" and callable(getattr(self.workspace, "cache_generation", None)):
            query = _RuleGenerationQuery(create, lambda: self.workspace.cache_generation("rules"), query)
        return _MainQuery(query, self.hide_overview, actual.__name__ in {"TableEntity", "ColumnEntity"}, self._overlay(actual))

    def catalog_rows(self, entity, db_id, fields, **filters):
        """Project only the concrete table-catalog read, retaining its scope/overlay."""
        from .projected_rows import source_rows

        actual = self._entity(entity)
        name = actual.__name__
        if name not in {"TableEntity", "ColumnEntity", "DatabaseEntity"}:
            raise ValueError("catalog projection only reads table, column and database entities")
        if self.source_id is not None and self.source_id != db_id:
            return []
        if name == "DatabaseEntity" and self.allowed is not None and self.hide_overview:
            return []
        members = {}
        if self.allowed is not None and name in {"TableEntity", "ColumnEntity"}:
            members["name" if name == "TableEntity" else "table_name"] = self.allowed
        overlay = self._overlay(actual)
        fields = list(fields)
        hidden_id = overlay is not None and "desc" in fields and "object_id" not in fields
        if hidden_id:
            fields.append("object_id")
        where = {"db_id": {"$eq": db_id}, **{key: {"$eq": value} for key, value in filters.items()}}
        # This facade applies projection and overlays below, once.
        membership = {key: {"$in": sorted(value)} for key, value in members.items()}
        condition = {"$and": [where, membership]} if membership else where
        rows = self._read_sidecar(lambda sidecar: sidecar.rows(actual, where=condition, fields=fields, order=["object_id"]))
        if rows is None:
            rows = source_rows(self.workspace, actual, db_id, fields, equal=filters, members=members)
        if self.hide_overview:
            rows = [_project_row(row, copied_descriptions=name in {"TableEntity", "ColumnEntity"}) for row in rows]
        if overlay:
            rows = [overlay(row) for row in rows]
        return [{key: value for key, value in row.items() if key != "object_id"} for row in rows] if hidden_id else rows

    def query_json(self, entity, spec):
        from rubiksql_hb.query_policy import validate_query_spec

        validate_query_spec(spec)
        actual = self._entity(entity)
        spec = copy.deepcopy(spec)
        copied_descriptions = actual.__name__ in {"TableEntity", "ColumnEntity"}
        if self.hide_overview:
            _check_scoped_expression({k: v for k, v in spec.items() if k not in {"select", "limit", "offset"}},
                                     copied_descriptions=copied_descriptions)
        overlay = self._overlay(actual)
        hidden_fields = ()
        if overlay and not spec.get("aggregate") and not spec.get("group_by") and "desc" in (spec.get("select") or []) and "object_id" not in spec["select"]:
            spec["select"].append("object_id")
            hidden_fields = ("object_id",)
        def create():
            body = copy.deepcopy(spec)
            scope = self._scope(actual)
            if scope:
                body["filter"] = {"$and": [scope, body["filter"]]} if body.get("filter") else scope
            return self._raw.query_json(actual, body)
        query = create()
        if actual.__name__ == "RuleEntity" and callable(getattr(self.workspace, "cache_generation", None)):
            query = _RuleGenerationQuery(create, lambda: self.workspace.cache_generation("rules"), query)
        return _MainQuery(query, self.hide_overview, copied_descriptions, overlay, hidden_fields)

    def rows(self, entity, *args, **kwargs):
        if self._entity(entity).__name__ != "RuleEntity":
            return self._raw.rows(entity, *args, **kwargs)
        def read(where=None, select=None, limit=None):
            query = self.query(entity)
            if where:
                query = query.where(where)
            if select:
                query = query.select(*select)
            if limit is not None:
                query = query.limit(limit)
            return query.execute().rows()
        return read(*args, **kwargs)

    def upsert(self, entity, row):
        actual = self._entity(entity)
        aware = callable(getattr(self.workspace, "cache_generation", None))
        with native_write(self.workspace) if aware else nullcontext() as commit:
            with writing_generation(getattr(self.workspace, "directory", None), actual, observer=commit) if aware else nullcontext():
                written = self._raw.upsert(actual, row)
        if aware:
            self.workspace.invalidate_indexes(actual, _published=True)
        else:
            self.workspace.invalidate_indexes(actual)
        return written

    def upsert_many(self, entity, rows):
        actual = self._entity(entity)
        if callable(getattr(self.workspace, "cache_generation", None)):
            return self.workspace.upsert_many(actual, rows)
        written = self._raw.upsert_many(actual, rows)
        self.workspace.invalidate_indexes(actual)
        return written

    def delete_many(self, entity, object_ids):
        return self.workspace.delete_many(self._entity(entity), object_ids)

    def get(self, entity, object_id):
        rows = self.query(entity).where({"object_id": {"$eq": object_id}}).limit(1).execute().rows()
        return rows[0] if rows else None

    def __getattr__(self, name):
        return getattr(self._raw, name)


_EMBED_TIMER = ContextVar("main_tool_embed_timer", default=None)


@contextmanager
def bind_source(source, embed, owner: str = "", run_descriptions=None, run_synonyms=None, run_examples=None):
    """把数据源与向量模型绑定到本次工具调用；向量化请求的用时累计在上下文里，工具正文用它写分段耗时日志。

    ``owner``：提问人的规则归属键。规则检索只看得到这个人自己保存的规则和数据源本身的规则；空串 = 谁的都看不到。
    """
    token = _SOURCE.set(source)
    owner_token = _OWNER.set(owner or "")
    descriptions_token = _RUN_DESCRIPTIONS.set(tuple(run_descriptions or ()))
    synonyms_token = _RUN_SYNONYMS.set(tuple(run_synonyms or ()))
    examples_token = _RUN_EXAMPLES.set(tuple(run_examples or ()))
    timer = _EMBED_TIMER.set([0.0, 0])

    def timed_embed(text):
        started = time.perf_counter()
        try:
            return embed(text)
        finally:
            acc = _EMBED_TIMER.get()
            acc[0] += time.perf_counter() - started
            acc[1] += 1

    try:
        with application_embedding(timed_embed, source.meta.dimension):
            yield
    finally:
        _EMBED_TIMER.reset(timer)
        _OWNER.reset(owner_token)
        _RUN_DESCRIPTIONS.reset(descriptions_token)
        _RUN_SYNONYMS.reset(synonyms_token)
        _RUN_EXAMPLES.reset(examples_token)
        _SOURCE.reset(token)


def embed_seconds() -> tuple[float, int]:
    """本次工具调用里向量化请求累计用时（秒）与次数。"""
    acc = _EMBED_TIMER.get()
    return (acc[0], acc[1]) if acc else (0.0, 0)


# ---- 托管给 main 工具正文的检索实现（工具正文本身与 main 逐字一致，只换它引用的这两个名字） ----

def fuzzy_enum(ws, db_id, keyword, table_names=None, top_k=10, include_profile=False):
    """main 的 fuzzy_enum 同样的签名与返回字段；排名改用引擎常驻的列向量矩阵（见 column_index），不再每次从 Chroma 全量读。"""
    rows = search_columns_exact(ws, db_id, keyword, table_names=table_names, top_k=top_k)
    if include_profile:
        return rows
    return [{key: value for key, value in row.items() if key != "profile_desc"} for row in rows]


def fuzzy_enum_values(ws, db_id, keyword, **kwargs):
    """Version-sidecar retrieval with the original vector scorer and guarded source supplement."""
    started = time.perf_counter()
    timings = {"hb_lock_wait_ms": 0.0}
    result = None
    source = _source(db_id)
    dialect = source._handle.sqlglot_dialect if source._handle is not None else source.kind
    kwargs.setdefault("dialect", dialect)
    kd = get_kind(source.kind)
    if not kd.remote:
        from rubiksql_hb.tools.sql import query_readonly
        kwargs.setdefault("value_query", lambda sql, timeout_sec: query_readonly(
            _db_url(db_id), sql, timeout_sec=timeout_sec))
    else:
        from rubiksql_hb.tools.sql import exec_sql
        # This is the same guarded, relation-scoped executor as run_sql_base. Its
        # source driver keeps the configured finite query timeout; never open a
        # second unguarded connection or interpolate a connection URL here.
        def value_query(sql, timeout_sec):
            # Keep the strict probe deadline on this exact source connection.
            # No preview factory: it would open a different engine outside it.
            with source._handle.statement_timeout(timeout_sec):
                return exec_sql(_db_target(db_id), sql, external_scope=_external_sql_scope(db_id))
        kwargs.setdefault("value_query", value_query)
        kwargs.setdefault("catalog", getattr(source, "spec", SimpleNamespace(connection={})).connection.get("catalog")
                          if kd.caps.schema_levels == 2 else None)
    @contextmanager
    def read_guard(phase):
        raw = getattr(ws, "_raw", None)
        lock = getattr(getattr(raw, "context", None), "_lock", None)
        if lock is None:
            yield
            return
        before = time.perf_counter()
        lock.acquire()
        waited = (time.perf_counter() - before) * 1000
        timings["hb_lock_wait_ms"] += waited
        timings[phase + "_lock_wait_ms"] = timings.get(phase + "_lock_wait_ms", 0.0) + waited
        try:
            yield
        finally:
            lock.release()

    kwargs.setdefault("timings", timings)
    kwargs.setdefault("read_guard", read_guard)
    sidecar = None
    if isinstance(ws, MainWorkspace):
        from .value_search import IndexedValues, rank_probe_columns
        lookup_at = time.perf_counter()
        sidecar = ws.workspace.value_sidecar()
        timings["sidecar_get_ms"] = (time.perf_counter() - lookup_at) * 1000
        if sidecar is not None:
            kwargs.setdefault("value_index", IndexedValues(sidecar, ws))
        kwargs.setdefault("probe_rank", lambda rows, vector: rank_probe_columns(
            ws, rows, vector, kwargs.get("table_names"), kwargs.get("col_names")))
        from .value_probe_source import literal_probe_sql, probe_value
        query = kwargs["value_query"]
        kwargs.setdefault("native_probe", lambda row, word, limit, remaining: probe_value(
            source, row, word, limit, remaining, query=query))
        kwargs.setdefault("probe_sql", lambda row, word, limit: literal_probe_sql(source, row, word, limit))
    try:
        with ExitStack() as reads:
            if sidecar is not None:
                from .value_sidecar import SidecarUnavailable
                try:
                    reads.enter_context(sidecar.reading())
                except SidecarUnavailable:
                    # A write retired this snapshot after lookup. No search
                    # has started, so use the original read path for this call.
                    kwargs.pop("value_index", None)
            result = _core_fuzzy_enum_values(ws, db_id, keyword, **kwargs)
            return result
    finally:
        timings["total_ms"] = (time.perf_counter() - started) * 1000
        log.info("search_values %s", json.dumps({"source_id": db_id, "indexed": kwargs.get("value_index") is not None,
                 "returned": len(result.get("matches") or []) if isinstance(result, dict) else 0,
                 "timings": timings, "queries": (result.get("probe") or {}).get("queries", []) if isinstance(result, dict) else []},
                 ensure_ascii=False, separators=(",", ":")))


def _source(db_id):
    source = _SOURCE.get()
    if source.id != db_id:
        raise PermissionError("data source is outside the current scope")
    return source


def _ws_for(db_id):
    source = _source(db_id)
    return MainWorkspace(source.ws, source_id=source.id, allowed={relation_id(t) for t in source.visible_tables}, hide_overview=bool(source.effective_denied),
                         rule_owner=_OWNER.get(), configured_restriction=get_kind(source.kind).sql.identifier_case == "mysql-server")


def _info(source):
    observed = getattr(source, "_observed_source_info", None)
    if observed is None:
        try:
            if source._handle is None and hasattr(source, "_open_handle"):
                source._open_handle()
            handle = source._handle
            observed = handle.ensure_source_info() if hasattr(handle, "ensure_source_info") else getattr(handle, "source_info", {})
        except Exception:
            from .database.source_info import empty_source_info
            observed = empty_source_info("unavailable")
            observed["reason"] = "Source identity could not be read from the configured connection."
            if source._handle is not None and hasattr(source._handle, "source_info"):
                source._handle.source_info.update(observed)
        source._observed_source_info = observed
    dialect = source._handle.sqlglot_dialect if source._handle is not None else source.kind
    kd = get_kind(source.kind)
    from ..sources.identifier_case import source_case
    return SimpleNamespace(kind=source.kind, provider=kd.sql.scope_provider, dialect=dialect, is_external=kd.remote,
        identifier_case=source_case(source) if kd.sql.identifier_case == "mysql-server" else None,
        case_sensitive_names=source_case(source) != "insensitive",
        source_info=dict(observed or {}),
        catalog=source.spec.connection.get("catalog") if kd.caps.schema_levels == 2 else None,
        schemas=tuple(dict.fromkeys(t.schema for t in source.visible_tables if t.schema)), profile=None,
        relation_refs=_relation_refs(source))


class _Registry:
    def get(self, db_id, default=None):
        return _info(_source(db_id))


_SOURCE_REGISTRY = _Registry()


def _db_url(db_id):
    source = _source(db_id)
    if get_kind(source.kind).remote:
        return None
    from pathlib import Path
    return "sqlite:///" + Path(source.spec.connection["path"]).resolve().as_posix()


def _db_target(db_id):
    source = _source(db_id)
    return source._handle.facade if get_kind(source.kind).remote else _db_url(db_id)


def _external_sql_scope(db_id):
    source = _source(db_id)
    if not get_kind(source.kind).remote:
        return None
    info = _info(source)
    # The main SQL executor uses the facade's real dialect; its relation policy is
    # structural and knows three providers. Each kind declares its structural match
    # (MySQL / PostgreSQL / ClickHouse are "hive" = schema.table, no catalog).
    # Identifier case is passed separately from this structural provider.
    return ExternalRelationScope(provider=info.provider, relations=info.relation_refs, catalog=info.catalog,
                                 identifier_case=info.identifier_case)


def _active_profile_for(db_id):
    _source(db_id)
    return None  # apps publishes initialized knowledge versions, not exact-daily profile slots


def _public_error(error, *, code="BACKEND_OPERATION_FAILED", stage="MCP_TOOL"):
    if isinstance(error, Exception):
        record_rule_failure("storage", error)
    return public_error_envelope(error, code=code, stage=stage)


def _public_input_error(error, *, max_chars=2000):
    source = _SOURCE.get(None)
    return public_error_text(error, secrets=source._handle.secrets if source and source._handle else (), max_chars=max_chars)


def _source_target_error(db_id, error):
    return {"error": _public_error(error, code="SOURCE_OPEN_FAILED", stage="SOURCE_OPEN")}
