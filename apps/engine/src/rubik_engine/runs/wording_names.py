"""Version-scoped wording identifiers and selective business documentation reads.

Identifier sets retain the matcher's existing folding and enum-code rules. The
workspace owns their lifetime, so later questions reuse them without retaining
rich profiles or crossing the question's visible table boundary.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Any

from ..hb.main_runtime import relation_id
from ..hb.projected_rows import source_rows
from ..sources import kinds

_CODE_VALUE = re.compile(r"[A-Z][A-Z0-9_]+")
_IDENTIFIER = re.compile(r"(?<![A-Za-z0-9_.])[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*){0,2}(?![A-Za-z0-9_.])")
_INIT_LOCK = threading.Lock()
_BUSINESS_FIELDS = {"description": None, "meaning": None}


@dataclass(frozen=True)
class ScopedNameSets:
    known: set[str]
    table_names: set[str]
    column_names: set[str]
    codes: set[str]


@dataclass
class _Names:
    known: set[str] = field(default_factory=set)
    table_names: set[str] = field(default_factory=set)
    column_names: set[str] = field(default_factory=set)
    tables: dict[str, Any] = field(default_factory=dict)
    table_targets: dict[str, list[str]] = field(default_factory=dict)
    column_targets: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    codes: set[str] | None = None
    code_generation: Any = None


def _workspace_cache(workspace: Any) -> None:
    # Production workspaces initialize these fields themselves; small adapters
    # and existing in-memory test workspaces use the same lifetime on demand.
    if not hasattr(workspace, "_wording_names_lock"):
        with _INIT_LOCK:
            if not hasattr(workspace, "_wording_names_lock"):
                workspace._wording_names = {}
                workspace._wording_names_epoch = 0
                workspace._wording_names_lock = threading.Lock()


def _load_names(source: Any, visible: list[Any]) -> _Names:
    names = _Names()
    projected = None
    if visible and getattr(source.ws, "_ws", None) is not None:
        projected = {}
        members = {"table_name": {relation_id(table) for table in visible}}
        for column in source_rows(source.ws, source.ws.entities.Column, source.id,
                                  ["table_name", "name"], members=members):
            projected.setdefault(column["table_name"], []).append(column)
    for table in visible:
        key, relation = relation_id(table), source.relation_name(table)
        names.tables[key] = table
        for value in dict.fromkeys(source._fold(name) for name in (table.name, relation)):
            names.table_targets.setdefault(value, []).append(key)
        names.known.update(source._fold(name) for name in (table.schema, table.name, relation) if name)
        names.table_names.add(source._fold(table.name))
        columns = (projected.get(key, ()) if projected is not None else
                   source.ws.rows(source.ws.entities.Column, {"table_name": {"$eq": key}}, select=["name"]))
        for column in columns:
            name = str(column.get("name") or "")
            if name:
                names.column_names.add(source._fold(name))
                for value in dict.fromkeys(source._fold(value) for value in (name, f"{table.name}.{name}", f"{relation}.{name}")):
                    names.known.add(value)
                    names.column_targets.setdefault(value, []).append((key, name))
    return names


def _load_codes(source: Any, visible: list[Any]) -> set[str]:
    codes: set[str] = set()
    if visible and getattr(source.ws, "_ws", None) is not None:
        rows = source_rows(source.ws, source.ws.entities.EnumValue, source.id, ["value"],
                           members={"table_name": {relation_id(table) for table in visible}})
        codes.update(value for row in rows if isinstance((value := row.get("value")), str) and _CODE_VALUE.fullmatch(value))
    else:
        for table in visible:
            rows = source.ws.rows(source.ws.entities.EnumValue,
                                  {"table_name": {"$eq": relation_id(table)}}, select=["value"])
            codes.update(value for row in rows if isinstance((value := row.get("value")), str) and _CODE_VALUE.fullmatch(value))
    return codes


def _names(source: Any, *, prose: bool) -> tuple[_Names, list[Any]]:
    workspace = source.ws
    _workspace_cache(workspace)
    visible = source.visible_tables
    key = (getattr(source.meta, "version", None), source.id, source.kind,
           tuple(sorted((table.schema, table.name) for table in visible)))
    # The same lock serializes the first reader, lazy enum loading, and write
    # invalidation. A source reference from an older epoch cannot repopulate it.
    with workspace._wording_names_lock:
        generation_reader = getattr(workspace, "cache_generation", None)
        generation = generation_reader("names") if callable(generation_reader) else None
        if getattr(workspace, "_wording_generation", None) != generation:
            workspace._wording_names.clear()
            workspace._wording_names_epoch += 1
            workspace._wording_generation = generation
        epoch = workspace._wording_names_epoch
        local = getattr(source, "_wording_name_cache", None)
        if local is not None and local[:2] == (epoch, key):
            names = local[2]
        else:
            names = workspace._wording_names.get(key)
            if names is None:
                names = _load_names(source, visible)
                workspace._wording_names[key] = names
            source._wording_name_cache = (epoch, key, names)
        code_generation = generation_reader("enums") if callable(generation_reader) else None
        if not prose and (names.codes is None or names.code_generation != code_generation):
            names.codes = _load_codes(source, visible)
            names.code_generation = code_generation
        return names, visible


def scoped_name_sets(source: Any, *, prose: bool) -> ScopedNameSets:
    """Names for the current visible tables; enum values are display-only/lazy."""
    names, _ = _names(source, prose=prose)
    return ScopedNameSets(names.known, names.table_names, names.column_names,
                          set() if prose else names.codes)


def business_names(scope: Any, found_names: list[str], *, relation_hints=()) -> list[dict[str, Any]]:
    """Read documentation only for found identifiers, retaining all visible ties.

    Bare names can identify columns in several tables or sources. Keep those
    records separate, with the source and qualified physical name. Explicit
    found tables or caller-supplied tool-SQL relations narrow bare column
    names; qualified columns retain their explicitly named relation.
    """
    identifiers = {match.group() for found in found_names for match in _IDENTIFIER.finditer(found)}
    if not identifiers or scope is None:
        return []
    relation_hints = tuple(relation_hints)
    result: list[dict[str, Any]] = []
    for source in scope.sources:
        names, _ = _names(source, prose=True)
        found = {source._fold(name) for name in identifiers}
        hints = {source._fold(name) for name in relation_hints}
        # SQLite's explicit main qualifier is also emitted by the existing
        # generic physical-name regex, while its metadata may use bare tables.
        if kinds.get(source.kind).sql.scope_provider == "sqlite":
            found.update(source._fold(name[5:]) for name in identifiers if name.lower().startswith("main."))
            hints.update(source._fold(name[5:]) for name in relation_hints if name.lower().startswith("main."))
        selected_tables = {key for value in found for key in names.table_targets.get(value, ())}
        evidenced_tables = selected_tables | {key for value in hints for key in names.table_targets.get(value, ())}
        column_tables: dict[str, set[str]] = {}
        for value in found:
            for key, name in names.column_targets.get(value, ()):
                if "." in value or not evidenced_tables or key in evidenced_tables:
                    column_tables.setdefault(name, set()).add(key)

        def record(key, row):
            table = names.tables[key]
            relation = source.relation_name(table)
            return {"source_id": source.id, "source": source.name, "table": relation, **row}

        table_entity = getattr(source.ws.entities, "Table", None)
        if selected_tables and table_entity is not None:
            filters = ({"equal": {"name": next(iter(selected_tables))}} if len(selected_tables) == 1
                       else {"members": {"name": selected_tables}})
            rows = source_rows(source.ws, table_entity, source.id,
                               ["name", "desc", "profile_desc", "knowledge_metadata"],
                               **filters, json_fields={"knowledge_metadata": _BUSINESS_FIELDS})
            for row in rows:
                key = row.get("name")
                if key in selected_tables:
                    table = names.tables[key]
                    result.append({**record(key, row), "name": table.name,
                                   "physical_name": source.relation_name(table)})

        # Group columns with the same table targets. This reads an ambiguous
        # bare column across 5,000 tables in one projection, while the filter
        # never includes a table/column pair that was not actually requested.
        groups: dict[frozenset[str], set[str]] = {}
        for name, keys in column_tables.items():
            groups.setdefault(frozenset(keys), set()).add(name)
        for keys, selected in groups.items():
            fields = ["name", "desc", "profile_desc", "knowledge_metadata"]
            if len(keys) == 1:
                only = next(iter(keys))
                filters = {"equal": {"table_name": only}, "members": {"name": selected}}
            else:
                fields = ["table_name", *fields]
                filters = {"members": {"table_name": set(keys), "name": selected}}
            rows = source_rows(source.ws, source.ws.entities.Column, source.id, fields,
                               **filters, json_fields={"knowledge_metadata": _BUSINESS_FIELDS})
            for row in rows:
                key = only if len(keys) == 1 else row.get("table_name")
                if key in keys and row.get("name") in selected:
                    result.append({**record(key, row),
                                   "physical_name": f"{source.relation_name(names.tables[key])}.{row['name']}"})
    return result
