"""上传说明的只读范围预检：真实表/视图名称与原文精确匹配，不调用模型。"""

from __future__ import annotations

import re
import time
from dataclasses import replace
from pathlib import Path
from threading import Event

import sqlalchemy as sa

from ..errors import Unprocessable
from ..knowledge.parsers import CSV_TABLE, decode_text, parse_description_file
from . import kinds, open_database
from .allowlist import expand_rules, parse_rules
from .introspect import _physical_name, _remote_relations, _sqlite_relations
from .kinds import local_file
from .spec import SourceSpec
from .identifier_case import case_sensitive, handle_case_sensitive

# A whole identifier token, including an optional schema; never a substring or the
# tail of a different qualified name. Punctuation/backticks around it are fine.
_IDENTIFIER = re.compile(r"(?<![\w$.])[\w$]+(?:\.[\w$]+)?(?![\w$]|\.[\w$])", re.UNICODE)
_SYSTEM_SCHEMAS = {"information_schema", "pg_catalog", "pg_toast", "sys", "system", "mysql", "performance_schema"}


def discover_relations(handle, spec: SourceSpec, check, *, table_enumeration=None) -> list[tuple[str, str, bool]]:
    """只取名称，复用现有内省对视图和 Oracle 物理名的处理。"""
    check()
    raw_inspector = sa.inspect(handle.engine)
    if table_enumeration is not None:
        raw_inspector = table_enumeration.wrap(raw_inspector)

    class NamesInspector:
        # Check between every driver operation, including tables -> views. An
        # in-flight driver call still relies on the connection/query timeout.
        def __getattr__(self, name):
            attribute = getattr(raw_inspector, name)
            if not callable(attribute):
                return attribute

            def call(*args, **kwargs):
                check()
                result = attribute(*args, **kwargs)
                check()
                return result

            return call

    inspector = NamesInspector()
    if local_file(spec.kind):
        check()
        return [("main", name, view) for _, name, view in _sqlite_relations(inspector)]
    kd = kinds.get(spec.kind)
    rules = parse_rules("\n".join(spec.allowlist), kd.allowlist, kd.caps.pseudo_schema)
    if kd.allowlist and kd.allowlist.levels == 0:
        # Flat names have one pseudo schema. Discover visible names for the
        # outside-scope check, retaining quoted patterns as virtual relations.
        wide = replace(spec, allowlist=("*", *(rule.text for rule in rules if rule.literal)))
        check()
        relations = _remote_relations(inspector, handle.engine.dialect, wide, allow_missing_tables=True)
        check()
        return list(dict.fromkeys(relations))
    check()
    schemas = list(inspector.get_schema_names())
    schemas = [_physical_name(handle.engine.dialect, schema) for schema in schemas
               if str(schema).casefold() not in _SYSTEM_SCHEMAS]
    schemas += [rule.schema for rule in rules]
    relations = []
    for schema in dict.fromkeys(schemas):
        check()
        wide = replace(spec, allowlist=(f"{schema}.*",))
        relations.extend(_remote_relations(inspector, handle.engine.dialect, wide, allow_missing_tables=True))
        check()
    return list(dict.fromkeys(relations))


def inspect_text(spec: SourceSpec, relations, files: list[tuple[str, Path]], check, *, case_sensitive_names=None) -> dict:
    kd = kinds.get(spec.kind)
    style = kd.allowlist
    exact = case_sensitive(spec.kind) if case_sensitive_names is None else case_sensitive_names
    key = (lambda value: value) if exact else str.casefold
    by_name = {}
    for schema, name, view in relations:
        for identifier in (name, f"{schema}.{name}"):
            by_name.setdefault(key(identifier), []).append((schema, name, view))
    selected = set(expand_rules(parse_rules("\n".join(spec.allowlist), style, kd.caps.pseudo_schema),
                                [(s, n) for s, n, _ in relations], case_sensitive=exact, allow_empty=True))
    if local_file(spec.kind) and not spec.allowlist:
        selected = {(s, n) for s, n, _ in relations}
    outside: dict[tuple[str, str, bool], set[str]] = {}
    absent: set[str] = set()
    for filename, path in files:
        check()
        text = decode_text(path.read_bytes())
        references = set(_IDENTIFIER.findall(text))
        explicit = set()
        if path.suffix.casefold() == ".csv":
            try:
                parsed = parse_description_file(path, filename)
            except Unprocessable:
                pass  # Nonstandard text cannot establish that a table is absent.
            else:
                explicit.update(note.table for note in parsed.columns)
                explicit.update(parsed.tables)
                if parsed.formats[filename] == CSV_TABLE:
                    explicit.add(path.stem)
                    if key(path.stem) not in by_name:
                        absent.add(path.stem)
                references.update(explicit)
        for reference in references:
            for relation in by_name.get(key(reference), ()):
                if relation[:2] not in selected:
                    outside.setdefault(relation, set()).add(filename)
    return {"status": "ok", "outside_scope": [
        {"name": f"{schema}.{name}", "is_view": view, "files": sorted(names)}
        for (schema, name, view), names in sorted(outside.items())
    ], "not_in_database": sorted(absent)}


def check_scope(spec: SourceSpec, files: list[tuple[str, Path]], *, stop: Event, timeout_s: float, table_enumeration=None) -> dict:
    deadline = None if spec.kind == "elasticsearch" else time.monotonic() + timeout_s

    def check():
        if stop.is_set() or (deadline is not None and time.monotonic() >= deadline):
            raise TimeoutError("scope check deadline")

    handle = None
    try:
        check()
        handle = open_database(spec.kind, spec.connection, sqlite_path=spec.connection.get("path"), timeout_s=timeout_s,
                               source_allowlist=spec.allowlist)
        relations = discover_relations(handle, spec, check, **({"table_enumeration": table_enumeration} if table_enumeration is not None else {}))
        check()
        return inspect_text(spec, relations, files, check, case_sensitive_names=handle_case_sensitive(handle, spec.kind))
    finally:
        if handle is not None:
            handle.dispose()
