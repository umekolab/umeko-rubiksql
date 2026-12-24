"""Product knowledge reads: compact cards, explicit detail views and recoverable pages.

The restored core remains unchanged. Every read uses its scoped workspace, so
permissions and per-user descriptions are applied before a page or field is served.
The first catalog has a separate UTF-8 allowance for complete column documents.
Other pages retain the 16 KiB envelope and lossless field continuations.
"""
from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from rubiksql_hb.identifiers import RelationIdentifier
from rubiksql_hb.schema_relations import column_relation_indexes

from rubiksql_hb.schema import ColumnEntity, DatabaseEntity, TableEntity

from . import main_tools
from .result_paging import (MAX_RESPONSE_BYTES, DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE,
                            _json, _size, _pointer_part, _read_pointer, _next,
                            _field_page, _field_readers, _page)
from .knowledge_views import column_card, column_profile, table_card

KNOWLEDGE_TOOLS = frozenset({"search_columns", "get_db_info", "get_tab_info", "get_col_info"})
DEFAULT_CATALOG_COLUMN_CHARACTERS = 30_000
_COLUMNS = ("object_id", "db_id", "table_name", "name", "datatype_orig", "datatype_anno", "desc",
            "is_pk", "fk_ref", "profile_desc", "profile_metrics", "knowledge_metadata")
_TABLES = ("object_id", "db_id", "name", "desc", "profile_desc", "n_rows", "pks", "knowledge_metadata")


def _rows(ws, entity, db_id: str, fields: tuple[str, ...], **filters: Any) -> list[dict]:
    where = {"db_id": {"$eq": db_id}, **{key: {"$eq": value} for key, value in filters.items()}}
    return ws.query(entity).where(where).select(*fields).execute().rows()


def _load_table_catalog(ws, db_id: str) -> dict:
    # Only this concrete catalog path uses backend projection. Other queries
    # retain their existing reader, and permission/test facades can fall back.
    def read(entity, fields, **filters):
        projected = getattr(ws, "catalog_rows", None)
        return projected(entity, db_id, fields, **filters) if callable(projected) else _rows(ws, entity, db_id, fields, **filters)

    tables = read(TableEntity, _TABLES, disabled=False)
    if not tables:
        return {"error": f"No schema found for db_id='{db_id}'"}
    # Table cards consume only column identities and declared key endpoints.
    # Column descriptions/profiles are read by the selected-table/detail paths.
    catalog_columns = ("object_id", "db_id", "table_name", "name", "is_pk", "fk_ref")
    by_table, incoming = column_relation_indexes(read(ColumnEntity, catalog_columns, disabled=False))
    result = {"tables": sorted(tables, key=lambda row: row["name"]),
              "known": {row["name"] for row in tables}, "columns": by_table, "incoming": incoming}
    # Keep the core's compatibility behavior for pre-DatabaseEntity stores.
    try:
        overview_rows = read(DatabaseEntity, ("profile_desc",))
    except Exception:
        overview_rows = []
    overview = (overview_rows[0].get("profile_desc") or "").strip() if overview_rows else ""
    if overview:
        result["overview"] = overview
    return result


def _table_catalog(ws, db_id: str) -> dict:
    # Retain one public catalog per version/source, then project the request's
    # table scope and its few personal descriptions without copying the corpus.
    version = getattr(ws, "workspace", None)
    if not callable(getattr(version, "cached_metadata", None)):
        return _load_table_catalog(ws, db_id)
    from .main_runtime import MainWorkspace, _project_row
    if not isinstance(ws, MainWorkspace):
        # Compatibility facades need their own reader/scope contract.
        return _load_table_catalog(ws, db_id)
    if ws.source_id is not None and ws.source_id != db_id:
        return {"error": f"No schema found for db_id='{db_id}'"}
    allowed = ws.allowed
    # One generation-aware owner publishes this value. A second cache could
    # resurrect an old read after a concurrent writer had already cleared it.
    base = MainWorkspace(version, source_id=db_id, rule_owner=None, public_catalog=True)
    catalog = version.cached_metadata("catalog", db_id, lambda: _load_table_catalog(base, db_id))
    if catalog.get("error"):
        return catalog
    tables = catalog["tables"]
    if allowed is not None:
        tables = [row for row in tables if row["name"] in allowed]
    if not tables:
        return {"error": f"No schema found for db_id='{db_id}'"}
    if ws.hide_overview:
        tables = [_project_row(row, copied_descriptions=True) for row in tables]
    overlay = ws._overlay(ws.workspace.entities.Table)
    if overlay:
        tables = [overlay(row) for row in tables]
    known = catalog["known"] if allowed is None else catalog["known"] & allowed
    result = {"tables": tables, "known": known,
              "columns": catalog["columns"] if allowed is None else {name: rows for name, rows in catalog["columns"].items() if name in known},
              "incoming": catalog["incoming"] if allowed is None else {name: [row for row in rows if row["table_name"] in known]
                  for name, rows in catalog["incoming"].items() if name in known}}
    if not ws.hide_overview and "overview" in catalog:
        result["overview"] = catalog["overview"]
    return result


class _TableCards(Sequence):
    """Build only records reached by the existing byte-bounded pager."""

    def __init__(self, tables, catalog, relations, dialect, *, ws=None, db_id="", column_budget=0,
                 table_observation=None):
        self.tables, self.catalog = tables, catalog
        self.relations, self.dialect = relations, dialect
        self.cards: dict[int, dict] = {}
        self.ws, self.db_id = ws, db_id
        self.remaining_characters = column_budget
        self.table_observation = table_observation

    def __len__(self):
        return len(self.tables)

    def __getitem__(self, index):
        if index not in self.cards:
            # Reconstruct the same budget prefix for offset/field continuations.
            # After it fills, no later table's column documents are loaded.
            for previous in range(index):
                if not self.remaining_characters:
                    break
                if previous not in self.cards:
                    self[previous]
            row = self.tables[index]
            name = row["name"]
            card = table_card(row, self.catalog["columns"].get(name, ()))
            card["table"] = name
            card["incoming_foreign_keys"] = [
                {"table_name": column["table_name"], "column_name": column["name"], "fk_ref": column["fk_ref"]}
                for column in self.catalog["incoming"].get(name, ())
            ]
            if self.relations is not None:
                card["sql_relation"] = self.relations[name].to_sql(self.dialect)
            card["details"] = {"tool": "get_tab_info", "table_name": name}
            if self.table_observation is not None:
                # Include external size evidence before the byte-bounded pager,
                # only for cards reached on this page, never for the whole source.
                card["table_size_observation"] = self.table_observation(name)
            card["columns_complete"] = False
            if self.remaining_characters > 0:
                # Same structural fields and unabridged, owner-scoped descriptions
                # as get_tab_info. Read only tables reached before the budget fills.
                fields = ("name", "datatype_orig", "is_pk", "fk_ref", "desc")
                projected = getattr(self.ws, "catalog_rows", None)
                rows = (projected(ColumnEntity, self.db_id, fields, table_name=name, disabled=False)
                        if callable(projected) else
                        _rows(self.ws, ColumnEntity, self.db_id, fields, table_name=name, disabled=False))
                columns = [{"name": col["name"], "type": col.get("datatype_orig", ""),
                            "is_pk": col.get("is_pk", False), "fk_ref": col.get("fk_ref") or "",
                            "desc": col.get("desc") or "",
                            **({"personal_description": copy.deepcopy(col["personal_description"])}
                               if col.get("personal_description") else {})} for col in rows]
                characters = len(_json(columns))
                if characters <= self.remaining_characters:
                    card["columns"] = columns
                    card["columns_complete"] = True
                    self.remaining_characters -= characters
                else:
                    # Keep a prefix of whole tables in relevance/catalog order.
                    self.remaining_characters = 0
            self.cards[index] = card
        return self.cards[index]


def _db_catalog_page(ws, db_id: str, params: dict, *, priority_tables=(),
                     column_budget=DEFAULT_CATALOG_COLUMN_CHARACTERS, first_catalog=True,
                     table_observation=None) -> dict:
    try:
        catalog = _table_catalog(ws, db_id)
        if catalog.get("error"):
            return catalog
        spec = main_tools._SOURCE_REGISTRY.get(db_id)
        relations = None
        if spec is not None and spec.is_external:
            relations = {relation.stable_id: relation for relation in spec.relation_refs}
            if catalog["known"] - relations.keys():
                raise RuntimeError("external schema result was outside the registered relation scope")
    except Exception as error:
        return {"error": f"get_db_info failed: {main_tools._public_error(error)}"}
    wanted = set()
    for name in params.get("table_names") or []:
        if name in catalog["known"]:
            wanted.add(name)
            continue
        # Resolve bare aliases against the already permission-filtered catalog.
        # Decode stable IDs rather than splitting dots inside quoted components.
        try:
            reference = RelationIdentifier.from_stable_id(name)
            fold = (lambda value: value) if spec and getattr(spec, "case_sensitive_names", spec.dialect == "oracle") else str.casefold
            matches = {table for table in catalog["known"]
                       if reference.schema is None and
                       fold(RelationIdentifier.from_stable_id(table).relation) == fold(reference.relation)}
        except (TypeError, ValueError):
            matches = set()
        if len(matches) > 1:
            return {"error": "A requested bare table name is ambiguous in the permitted scope. "
                             "Use schema.table from get_db_info without table_names to select an exact table."}
        if not matches:
            return {"error": "Some requested tables are unavailable in the permitted scope."}
        wanted.update(matches)
    tables = [row for row in catalog["tables"] if not wanted or row["name"] in wanted]
    priority = set(priority_tables)
    # Stable sort preserves catalog order within both groups. The run freezes
    # priority at its first catalog read, so continuations retain their offsets.
    tables.sort(key=lambda row: row["name"] not in priority)
    initial = first_catalog and not params.get("offset") and not params.get("field")
    allowance = column_budget
    cards = _TableCards(tables, catalog, relations, spec.dialect if spec else None,
                        ws=ws, db_id=db_id, column_budget=allowance,
                        table_observation=table_observation)
    # One Unicode code point occupies at most four UTF-8 bytes. Count serialized
    # JSON characters, including escaping/field names, rather than prose alone.
    max_bytes = MAX_RESPONSE_BYTES + 4 * allowance if initial else MAX_RESPONSE_BYTES
    result = {"db_id": db_id, "view": "table_catalog", "tables": cards,
              "column_character_budget": allowance, "response_byte_limit": max_bytes,
              "note": "columns_complete=true includes full column documentation. Otherwise read get_tab_info. Declared keys do not prove business grain or join cardinality; has_more means this catalog is incomplete."}
    if spec is not None:
        result["source"] = {"kind": spec.kind, "dialect": spec.dialect, "readonly": True,
                            "catalog": spec.catalog, "schemas": list(spec.schemas),
                            **getattr(spec, "source_info", {})}
    if "overview" in catalog:
        result["overview"] = catalog["overview"]
    return _page(result, "tables", params, max_bytes=max_bytes)


def read_knowledge(name: str, params: dict, *, catalog_options: dict | None = None) -> dict:
    """Read an authorized source while bind_source is active; never generate prose."""
    db_id = params["db_id"]
    ws = main_tools._ws_for(db_id)
    if name == "search_columns":
        hits = main_tools.search_columns(db_id, params["keyword"], params.get("table_names") or [], params.get("top_k", 10))
        if any(row.get("error") for row in hits):
            return next(row for row in hits if row.get("error"))
        ids = [row["object_id"] for row in hits if row.get("object_id")]
        found = (ws.query(ColumnEntity).where({"object_id": {"$in": ids}})
                 .select(*_COLUMNS).execute().rows()) if ids else []
        by_id = {row["object_id"]: row for row in found}
        cards = [column_card({**row, **by_id.get(row.get("object_id"), {})}) for row in hits]
        top_k = max(1, int(params.get("top_k", 10)))
        retrieval = {"mode": "top-k similarity", "exhaustive": False, "top_k": top_k,
                     "next_args": {**params, "top_k": top_k * 2, "offset": 0} if len(hits) >= top_k else None,
                     "enumerate": {"tool": "query_knowledge", "args": {"entity": "column", "offset": 0}},
                     "note": "Only ranked candidates are shown. A lack of hits does not prove a column is absent; enumerate the permitted schema when needed."}
        return _page({"view": "column_cards", "columns": cards, "retrieval_complete": False, "retrieval": retrieval,
                      "details": "get_tab_info(table_name) reads full column docs; get_col_info(table_name,col_name,view) reads summary/values/diagnostics/full."}, "columns", params)

    if name == "get_db_info":
        return _db_catalog_page(ws, db_id, params, **(catalog_options or {}))

    table_name = params["table_name"]
    if name == "get_tab_info":
        original = main_tools.get_tab_info(db_id, table_name)
        if original.get("error"):
            return original
        tables = _rows(ws, TableEntity, db_id, _TABLES, name=original["table"])
        if tables and tables[0].get("knowledge_metadata"):
            original["table_knowledge_metadata"] = copy.deepcopy(tables[0]["knowledge_metadata"])
        observation = (catalog_options or {}).get("table_observation")
        if observation is not None:
            original["table_size_observations"] = [observation(original["table"])]
        return _page({**original, "view": "table_columns", "details": "get_col_info(table_name,col_name,view='summary'|'values'|'diagnostics'|'full')"}, "columns", params)

    if name != "get_col_info":
        raise ValueError("unknown product knowledge tool")
    view = params.get("view", "summary")
    if view not in {"summary", "values", "diagnostics", "full"}:
        raise ValueError("view must be summary, values, diagnostics, or full")
    col_name = params.get("col_name") or ""
    if view != "summary" and not col_name:
        return {"error": "Select col_name for values, diagnostics or full. Use get_tab_info to find exact column names."}
    # Keep the core's existing spelling correction/warnings, then project the
    # resolved authorized record. Product runtime currently has no active seal.
    original = main_tools.get_col_info(db_id, table_name, col_name)
    if original.get("error"):
        return original
    resolved_table = original.get("table") or original.get("table_name") or table_name
    resolved_name = original.get("name") if col_name else None
    columns = _rows(ws, ColumnEntity, db_id, _COLUMNS, table_name=resolved_table, disabled=False)
    if resolved_name:
        columns = [row for row in columns if row["name"] == resolved_name]
    records = [column_profile(row, view) for row in sorted(columns, key=lambda row: row["name"])]
    result = {"table": resolved_table, "view": view, "columns": records,
              "details": "view=values: stored top values/counts; diagnostics: checks/comparisons; full: complete stored profile and source objects. Results describe stored observations, not current live business rows. Sample statistics cannot answer full-table extremes, distinct counts, totals or absence: query the source with SQL MIN/MAX, COUNT(DISTINCT ...), COUNT(*) or a filtered existence query."}
    if original.get("warnings"):
        result["warnings"] = copy.deepcopy(original["warnings"])
    for field in ("profile_version", "snapshot_id", "maintenance_profile"):
        if field in original:
            result[field] = copy.deepcopy(original[field])
    return _page(result, "columns", params)
