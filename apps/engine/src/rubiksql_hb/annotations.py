"""Merge attributed business documentation and assemble grounded descriptions.

Version-1 documents retain their original shape and may additionally declare
meaning, table grain/relationships, and column formats/value expectations. Later
documents override earlier fields. Claims remain documentation until checked
against the source; neither prose nor matching names establishes a join.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import copy
import hashlib
import json
import math
from typing import Any

from .identifiers import RelationIdentifier
from .register import SourceSchema
from .schema import ColumnEntity, TableEntity
from .schema_relations import column_relation_indexes

DescriptionSelector = Callable[[dict[str, Any]], Mapping[str, list[str]]]
DESCRIPTION_LIMIT = 8192
DESCRIPTION_PREFIX = "Automatically assembled from schema and supplied documentation: "


def render_description(ids: list[str], evidence: Mapping[str, str]) -> str:
    """Use the same character budget when accepting and applying a selection."""
    text = DESCRIPTION_PREFIX + " ".join(evidence[key] for key in ids)
    if len(text) > DESCRIPTION_LIMIT:
        raise ValueError("generated description exceeds the size limit")
    return text


def fitting_description_evidence(ids: list[str], evidence: Mapping[str, str]) -> list[str]:
    """Choose up to six whole facts without truncating their source attribution."""
    selected = []
    for key in ids:
        if len(selected) == 6:
            break
        try:
            render_description(selected + [key], evidence)
        except ValueError:
            continue
        selected.append(key)
    return selected


_SEMANTIC_TYPES = frozenset({"TEXT", "CATEGORICAL", "INTEGER", "FLOAT", "BOOLEAN"})
_BUSINESS_FIELDS = frozenset({"description", "meaning"})
_SOURCE_FIELDS = _BUSINESS_FIELDS | {"legacy_summary"}
_TABLE_FIELDS = _BUSINESS_FIELDS | {"grain", "relationships"}
_COLUMN_FIELDS = _BUSINESS_FIELDS | {"semantic_type", "data_format", "expected_values", "value_descriptions"}
_PROVENANCE_FIELDS = {"evidence", "claims", "conflicts"}


def _object(value: object, allowed: set[str], required: set[str]) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise TypeError("metadata objects must have string keys")
    if set(value) - allowed or required - set(value):
        raise ValueError("metadata object has missing or unknown fields")
    return dict(value)


def _text(value: object, *, limit: int = 8192) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit or "\x00" in value:
        raise ValueError("metadata text must be non-empty and within its size limit")
    return value.strip()


def _json_key(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _scalar(value: object) -> object:
    if value is None or type(value) in (bool, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, str) and len(value) <= 4096 and "\x00" not in value:
        return value
    raise ValueError("documented values must be bounded finite JSON scalars")


def _names(value: object) -> list[str]:
    if not isinstance(value, list) or not value or len(value) > 256:
        raise ValueError("relationship columns must be a non-empty bounded list")
    for name in value:
        _text(name, limit=255)
    names = list(value)
    if len(set(names)) != len(names):
        raise ValueError("relationship column names must be unique")
    return names


def _field_value(field: str, value: object, allowed_relations: set[str]) -> Any:
    if field == "semantic_type":
        if not isinstance(value, str) or value not in _SEMANTIC_TYPES:
            raise ValueError("metadata semantic_type is not supported")
        return value
    if field in {"description", "meaning", "grain", "data_format", "legacy_summary"}:
        limit = 255 if field == "data_format" else 65536 if field == "legacy_summary" else 8192
        return _text(value, limit=limit)
    if not isinstance(value, list) or len(value) > 256:
        raise ValueError(f"metadata {field} must be a bounded list")
    items: dict[str, Any] = {}
    for item in value:
        if field == "expected_values":
            prepared = _scalar(item)
        elif field == "value_descriptions":
            data = _object(item, {"value", "description"}, {"value", "description"})
            prepared = {"value": _scalar(data["value"]), "description": _text(data["description"])}
            key = _json_key(prepared["value"])
            if key in items and items[key] != prepared:
                raise ValueError("one document gives conflicting descriptions for the same value")
            items[key] = prepared
            continue
        else:
            data = _object(item, {"columns", "target", "target_columns", "description"}, {"columns", "target", "target_columns"})
            target = RelationIdentifier.from_dict(data["target"])
            if target.stable_id not in allowed_relations:
                raise ValueError("documented relationship target is outside the source scope")
            prepared = {"columns": _names(data["columns"]), "target": target.to_dict(), "target_columns": _names(data["target_columns"])}
            if len(prepared["columns"]) != len(prepared["target_columns"]):
                raise ValueError("relationship source and target columns must have matching lengths")
            if "description" in data:
                prepared["description"] = _text(data["description"])
        items[_json_key(prepared)] = prepared
    return [items[key] for key in sorted(items)]


def _canonical_scope(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    unique: dict[tuple[str, str, str], dict[str, Any]] = {}
    for record in records:
        entry = copy.deepcopy(dict(record))
        key = (entry["field"], _json_key(entry["value"]), entry["source"])
        if key not in unique or entry["priority"] >= unique[key]["priority"]:
            unique.pop(key, None)
            unique[key] = entry
    evidence = sorted(unique.values(), key=lambda item: item["priority"])
    winners: dict[str, dict[str, Any]] = {}
    for entry in evidence:
        previous = winners.get(entry["field"])
        if (
            previous is not None and previous["priority"] == entry["priority"]
            and _json_key(previous["value"]) != _json_key(entry["value"])
            and not previous["source"] == entry["source"] == "database-comment"
        ):
            raise ValueError("metadata provenance has ambiguous equal-priority field values")
        winners[entry["field"]] = entry
    result = {field: copy.deepcopy(entry["value"]) for field, entry in sorted(winners.items())}
    result["evidence"] = evidence
    result["claims"] = [
        {"field": field, "value": copy.deepcopy(entry["value"]), "status": "documented", "source": entry["source"]}
        for field, entry in sorted(winners.items())
    ]
    conflicts = []
    for field in sorted(winners):
        entries = [item for item in evidence if item["field"] == field]
        if len({_json_key(entry["value"]) for entry in entries}) > 1:
            conflicts.append({"field": field, "selected_source": winners[field]["source"], "evidence": copy.deepcopy(entries)})
    result["conflicts"] = conflicts
    return result


def _scope(data: Mapping[str, Any], fields: frozenset[str], allowed_relations: set[str]) -> dict[str, Any]:
    result = {field: _field_value(field, data[field], allowed_relations) for field in sorted(fields & data.keys())}
    if not (_PROVENANCE_FIELDS & data.keys()):
        return result
    evidence = data.get("evidence")
    if not isinstance(evidence, list) or len(evidence) > 4096:
        raise ValueError("metadata provenance requires bounded evidence records")
    records = []
    for item in evidence:
        entry = _object(item, {"field", "value", "source", "priority"}, {"field", "value", "source", "priority"})
        if not isinstance(entry["field"], str) or entry["field"] not in fields:
            raise ValueError("metadata evidence names an unsupported field")
        if type(entry["priority"]) is not int or entry["priority"] < 0:
            raise ValueError("metadata evidence priority must be a non-negative integer")
        records.append({
            "field": entry["field"], "value": _field_value(entry["field"], entry["value"], allowed_relations),
            "source": _text(entry["source"], limit=512), "priority": entry["priority"],
        })
    canonical = _canonical_scope(records)
    if result != {field: canonical[field] for field in fields if field in canonical}:
        raise ValueError("metadata effective fields disagree with their provenance")
    for field in ("claims", "conflicts"):
        if field in data and data[field] != canonical[field]:
            raise ValueError("metadata claims or conflicts disagree with their evidence")
    return canonical


def validate_metadata(
    value: object,
    *,
    source_id: str,
    relations: tuple[RelationIdentifier, ...],
) -> dict[str, Any]:
    """Validate source-specific business notes without opening a source or workspace.

    Args:
        value (object): Version-1 metadata with optional attributed provenance.
        source_id (str): Selected source; the metadata must name the same source.
        relations (tuple[RelationIdentifier, ...]): Explicit allowed relations.

    Returns:
        dict[str, Any]: Detached normalized metadata with structured relations.

    Raises:
        TypeError: A JSON value has the wrong shape.
        ValueError: Version, source, fields, values, or table scope is invalid.
    """
    data = _object(value, _SOURCE_FIELDS | _PROVENANCE_FIELDS | {"version", "source_id", "document_id", "tables"}, {"version", "source_id"})
    if type(data["version"]) is not int or data["version"] != 1 or data["source_id"] != source_id:
        raise ValueError("metadata version or source identity does not match setup")
    allowed = {relation.stable_id for relation in relations}
    result = {"version": 1, "source_id": source_id, **_scope(data, _SOURCE_FIELDS, allowed)}
    if "document_id" in data:
        result["document_id"] = _text(data["document_id"], limit=512)
        if result["document_id"] == "database-comment":
            raise ValueError("database-comment is reserved for reflected comment provenance")
    tables = data.get("tables", [])
    if not isinstance(tables, list):
        raise TypeError("metadata tables must be a list")
    seen: set[str] = set()
    normalized = []
    for value in tables:
        table = _object(value, _TABLE_FIELDS | _PROVENANCE_FIELDS | {"relation", "columns"}, {"relation"})
        relation = RelationIdentifier.from_dict(table["relation"])
        if relation.stable_id not in allowed or relation.stable_id in seen:
            raise ValueError("metadata table is outside the source scope or duplicated")
        seen.add(relation.stable_id)
        prepared_table = {"relation": relation.to_dict(), **_scope(table, _TABLE_FIELDS, allowed)}
        columns = table.get("columns", [])
        if not isinstance(columns, list):
            raise TypeError("metadata columns must be a list")
        names: set[str] = set()
        prepared_columns = []
        for value in columns:
            column = _object(value, _COLUMN_FIELDS | _PROVENANCE_FIELDS | {"name"}, {"name"})
            _text(column["name"], limit=255)
            name = column["name"]
            if name in names:
                raise ValueError("metadata column names must be unique within a table")
            names.add(name)
            prepared_columns.append({"name": name, **_scope(column, _COLUMN_FIELDS, allowed)})
        prepared_table["columns"] = sorted(prepared_columns, key=lambda item: item["name"])
        normalized.append(prepared_table)
    result["tables"] = sorted(normalized, key=lambda item: RelationIdentifier.from_dict(item["relation"]).stable_id)
    return result


def merge_metadata(
    documents: Iterable[object],
    *,
    source_id: str,
    relations: tuple[RelationIdentifier, ...],
) -> dict[str, Any]:
    """Merge ordered business documents while retaining overridden field evidence.

    Args:
        documents (Iterable[object]): Version-1 documents, lowest priority first.
            Optional document_id labels provenance; otherwise a content digest
            identifies the document. Canonical merged documents can be replayed.
        source_id (str): Exact source identity required in every document.
        relations (tuple[RelationIdentifier, ...]): Exact allowed relation scope.

    Returns:
        dict[str, Any]: Validated version-1 mapping. Later documents win per field;
        evidence, documented claims and conflicts retain original source labels.

    Raises:
        TypeError: A document has an invalid JSON shape.
        ValueError: Metadata, scope, identity or provenance is invalid.

    Notes:
        Lists are complete field replacements, not accidental unions of domains.
        Repeated values and identical field/value/source evidence are deduplicated.
        All text remains untrusted documentation, never executable instructions.
    """
    source_records: list[dict[str, Any]] = []
    table_records: dict[str, list[dict[str, Any]]] = {}
    column_records: dict[tuple[str, str], list[dict[str, Any]]] = {}
    next_priority = 1
    for document in documents:
        data = validate_metadata(document, source_id=source_id, relations=relations)
        label = data.get("document_id") or "document:" + hashlib.sha256(_json_key(data).encode()).hexdigest()[:16]
        scopes = [data, *(table for table in data["tables"]), *(column for table in data["tables"] for column in table["columns"])]
        levels = sorted({entry["priority"] for scope in scopes for entry in scope.get("evidence", []) if entry["source"] != "database-comment"})
        priorities = {level: next_priority + index for index, level in enumerate(levels)}
        direct_priority = next_priority + len(levels)
        next_priority = direct_priority + 1

        def records(scope: Mapping[str, Any], fields: frozenset[str]) -> list[dict[str, Any]]:
            if "evidence" in scope:
                return [dict(entry, priority=0 if entry["source"] == "database-comment" else priorities[entry["priority"]]) for entry in scope["evidence"]]
            return [{"field": field, "value": copy.deepcopy(scope[field]), "source": label, "priority": direct_priority} for field in sorted(fields & scope.keys())]

        source_records.extend(records(data, _SOURCE_FIELDS))
        for table in data["tables"]:
            relation = RelationIdentifier.from_dict(table["relation"]).stable_id
            table_records.setdefault(relation, []).extend(records(table, _TABLE_FIELDS))
            for column in table["columns"]:
                column_records.setdefault((relation, column["name"]), []).extend(records(column, _COLUMN_FIELDS))
    columns_by_table: dict[str, list[tuple[str, list[dict[str, Any]]]]] = {}
    for (table_name, name), entries in sorted(column_records.items()):
        columns_by_table.setdefault(table_name, []).append((name, entries))
    result = {"version": 1, "source_id": source_id, **_canonical_scope(source_records), "tables": [
        {"relation": RelationIdentifier.from_stable_id(relation).to_dict(), **_canonical_scope(records), "columns": [
            {"name": name, **_canonical_scope(entries)}
            for name, entries in columns_by_table.get(relation, ())
        ]} for relation, records in sorted(table_records.items())
    ]}
    return validate_metadata(result, source_id=source_id, relations=relations)


def metadata_from_schema(batch: SourceSchema) -> dict[str, Any]:
    """Recover flat documentation provenance from stored source/table/column rows.

    Args:
        batch (SourceSchema): Existing scoped rows and source knowledge_metadata.

    Returns:
        dict[str, Any]: Canonical version-1 document suitable as the first input to
        merge_metadata before new documents. Measured profile text is excluded
        when provenance exists. A legacy source overview without provenance is
        retained as legacy_summary, an unverified historical claim.

    Raises:
        ValueError: Stored metadata is invalid for the selected source scope.
    """
    relations = tuple(RelationIdentifier.from_stable_id(row["name"]) for row in batch.tables)
    tables = []
    columns_by_table: dict[str, list[dict[str, Any]]] = {}
    for column in batch.columns:
        columns_by_table.setdefault(column["table_name"], []).append(column)
    for row in batch.tables:
        notes = copy.deepcopy(row.get("knowledge_metadata") or {})
        if not notes and row.get("desc"):
            notes["description"] = row["desc"]
        columns = []
        for column in columns_by_table.get(row["name"], ()):
            column_notes = copy.deepcopy(column.get("knowledge_metadata") or {})
            if not column_notes:
                if column.get("desc"):
                    column_notes["description"] = column["desc"]
                if column.get("datatype_anno") in _SEMANTIC_TYPES:
                    column_notes["semantic_type"] = column["datatype_anno"]
            columns.append({"name": column["name"], **column_notes})
        tables.append({"relation": RelationIdentifier.from_stable_id(row["name"]).to_dict(), **notes, "columns": columns})
    source_notes = copy.deepcopy(getattr(batch, "knowledge_metadata", {}))
    if not source_notes and batch.overview:
        source_notes["legacy_summary"] = batch.overview
    return merge_metadata([{
        "version": 1, "source_id": batch.source_id, "document_id": "legacy-knowledge",
        **source_notes, "tables": tables,
    }], source_id=batch.source_id, relations=relations)


def apply_metadata(batch: SourceSchema, metadata: Mapping[str, Any]) -> None:
    """Apply validated user notes to a detached reflected batch before writing it.

    Args:
        batch (SourceSchema): Reflected source batch to enrich in memory.
        metadata (Mapping[str, Any]): Validated or merged version-1 documentation.

    Returns:
        None: The batch receives effective descriptions, semantic types, and flat
        knowledge_metadata with evidence, documented claims and conflicts.

    Raises:
        ValueError: Metadata names a column absent from reflection.
    """
    tables = {row["name"]: row for row in batch.tables}
    columns = {(row["table_name"], row["name"]): row for row in batch.columns}
    metadata = merge_metadata([metadata], source_id=batch.source_id, relations=tuple(RelationIdentifier.from_stable_id(name) for name in tables))
    for table in metadata["tables"]:
        relation = RelationIdentifier.from_dict(table["relation"]).stable_id
        if relation not in tables:
            raise ValueError("metadata relation was not reflected")
        for column in table["columns"]:
            if (relation, column["name"]) not in columns:
                raise ValueError("metadata column was not reflected")
        for relationship in table.get("relationships", []):
            target = RelationIdentifier.from_dict(relationship["target"]).stable_id
            if any((relation, name) not in columns for name in relationship["columns"]) or any((target, name) not in columns for name in relationship["target_columns"]):
                raise ValueError("documented relationship column was not reflected")

    def overlay(previous: Mapping[str, Any], notes: Mapping[str, Any], comment: str = "") -> dict[str, Any]:
        base = previous.get("evidence", [])
        if not previous and comment:
            base = [{"field": "description", "value": comment, "source": "database-comment", "priority": 0}]
        priority = max((entry["priority"] for entry in base), default=0)
        incoming = [dict(entry, priority=0 if entry["source"] == "database-comment" else priority + entry["priority"]) for entry in notes.get("evidence", [])]
        # A freshly reflected comment is the latest observation at the lowest
        # priority. Retain prior comment evidence, but never let it override the
        # current comment or an explicitly supplied document.
        current_comment = base if not previous and comment else []
        return _canonical_scope([*base, *incoming, *current_comment])

    def apply(row: dict[str, Any], notes: Mapping[str, Any]) -> None:
        previous = row.get("knowledge_metadata") or {}
        combined = overlay(previous, notes, row.get("desc") or "")
        row["knowledge_metadata"] = combined
        if "description" in combined or "meaning" in combined:
            description = "\n".join(text for text in (
                combined.get("description"), "Business meaning: " + combined["meaning"] if combined.get("meaning") else None,
            ) if text)
            entity = ColumnEntity if "table_name" in row else TableEntity
            limit = entity.schema().get("desc").dtype.max_chars
            marker = "\n[truncated; full documentation retained in knowledge_metadata]"
            row["desc"] = description if len(description) <= limit else description[:limit - len(marker)] + marker
        if "semantic_type" in combined:
            row["datatype_anno"] = combined["semantic_type"]

    batch.knowledge_metadata = overlay(getattr(batch, "knowledge_metadata", {}), metadata)
    notes = batch.knowledge_metadata
    overview = [
        prefix + notes[field] for field, prefix in (
            ("description", "Business documentation: "), ("meaning", "Business meaning: "),
            ("legacy_summary", "Legacy summary (unverified historical knowledge): "),
        ) if notes.get(field)
    ]
    if overview:
        batch.overview = "\n".join(overview)
    documented_tables = {RelationIdentifier.from_dict(table["relation"]).stable_id: table for table in metadata["tables"]}
    documented_columns = {(relation, column["name"]): column for relation, table in documented_tables.items() for column in table["columns"]}
    for relation, row in tables.items():
        apply(row, documented_tables.get(relation, {}))
    for key, row in columns.items():
        apply(row, documented_columns.get(key, {}))


def same_named_columns(batch: SourceSchema) -> list[tuple[str, list[str]]]:
    """Find cross-table name collisions without claiming equal values or joinability.

    Args:
        batch (SourceSchema): Reflected source schema.

    Returns:
        list[tuple[str, list[str]]]: Stable column name and table groups. Matching
        is case-insensitive for discovery only; physical spellings stay intact.
    """
    seen: dict[str, tuple[str, set[str]]] = {}
    for column in batch.columns:
        name = str(column["name"])
        _, tables = seen.setdefault(name.casefold(), (name, set()))
        tables.add(str(column["table_name"]))
    return sorted(
        ((name, sorted(tables)) for name, tables in seen.values() if len(tables) > 1),
        key=lambda pair: pair[0].casefold(),
    )


def describe_schema(
    batch: SourceSchema, select: DescriptionSelector | None = None,
    *, evidence_replacements: Mapping[str, str] | None = None,
) -> None:
    """Generate source, table, and column descriptions from selected evidence only.

    The selector receives targets, allowed evidence IDs, and the evidence text.
    It must return exactly one target-to-ID-list mapping, with 1–6 distinct IDs
    per target. No free text is accepted. All output is validated before mutating
    the batch. This preserves optional automatic description assembly while
    excluding invented statistics, values, grain, or joins. Existing measured
    summaries are preserved, and selected semantic evidence is appended.

    Args:
        batch (SourceSchema): Reflected and optionally annotated schema batch.
        select (DescriptionSelector | None): User-authorized model or offline
            callback. None deterministically selects up to six fitting facts without
            a model call. Malformed supplied selections fail before mutation.
        evidence_replacements: Attributed corrections applied to both the
            selector's evidence and final rendering, retaining the same IDs.

    Returns:
        None: Generated, attributed text is stored in the batch's profile fields.

    Raises:
        ValueError: The selection is malformed, out of scope, or too large.
    """
    evidence: dict[str, str] = {}
    targets: dict[str, dict[str, Any]] = {}
    rows: dict[str, dict[str, Any]] = {}
    table_context: dict[str, list[str]] = {}

    def fact(text: str) -> str:
        key = f"e{len(evidence) + 1}"
        evidence[key] = text
        return key

    def documentation(notes: Mapping[str, Any], subject: str) -> list[str]:
        ids = []
        for claim in notes.get("claims", []):
            if claim["field"] == "description":
                continue
            if len(_json_key(claim["value"])) > 4096:
                continue
            ids.append(fact(
                f"Documented {claim['field']} for {subject}, source {_json_key(claim['source'])}: "
                f"{_json_key(claim['value'])}. This is a documented claim, not a measured fact."
            ))
        return ids

    def measured(row: Mapping[str, Any], subject: str) -> list[str]:
        ids = []
        if row.get("profile_desc"):
            text = str(row["profile_desc"])
            if len(text) <= 4096:
                ids.append(fact(f"Existing prepared profile for {subject}: {_json_key(text)}"))
        metrics = row.get("profile_metrics")
        if isinstance(metrics, Mapping):
            for name in (
                "observation", "row_count", "non_null_count", "null_count", "distinct_count",
                "min", "max", "text_length", "empty_string_count", "storage_types",
                "inferred_format", "documentation_checks", "usage_notes", "anomalies", "unsupported",
            ):
                if name in metrics:
                    text = _json_key(metrics[name])
                    if len(text) <= 1024:
                        ids.append(fact(f"Collected profile evidence {name} for {subject}: {text}"))
        return ids

    source_facts = [fact(f"Schema source: {batch.source_id}.")]
    if batch.overview:
        source_facts.append(fact(batch.overview))
    source_facts.extend(documentation(getattr(batch, "knowledge_metadata", {}), batch.source_id))
    # The source overview can contain every table's generated FK summary. Keep
    # it available to source/table targets, not to an individual column.
    column_source_facts = [eid for eid in source_facts if not any(
        marker in evidence[eid] for marker in (
            "Declared foreign key:", "Declared foreign-key references:",
            "Declared foreign-key incoming references",
        )
    )]
    columns_by_table, incoming_by_table = column_relation_indexes(batch.columns)
    for table in batch.tables:
        key = "table:" + table["object_id"]
        ids = [fact(f"Schema relation: {table['name']}.")]
        if table.get("desc"):
            ids.append(fact(f"Business documentation for {table['name']}, quoted as data: {_json_key(table['desc'])}"))
        if table.get("n_rows") is not None:
            ids.append(fact(f"Collected exact row count for {table['name']}: {table['n_rows']}; observed at this query's read time."))
        notes = table.get("knowledge_metadata") or {}
        ids.extend(documentation(notes, table["name"]))
        if not notes.get("grain"):
            ids.append(fact(f"Business grain for {table['name']} is unknown; a primary key alone does not establish business grain."))
        outgoing = [column for column in columns_by_table.get(table["name"], ()) if column.get("fk_ref")]
        incoming = incoming_by_table.get(table["name"], ())
        # Columns may inherit table/source context, but not table-level FK lists
        # or another column's relationship facts (including prepared summaries).
        context = [eid for eid in ids if not evidence[eid].startswith("Documented relationships for ")]
        for column in outgoing:
            ids.append(fact(f"Declared foreign key: {column['table_name']}.{column['name']} references {column['fk_ref']}."))
        for column in incoming:
            ids.append(fact(f"Declared foreign key: {column['fk_ref']} is referenced by {column['table_name']}.{column['name']}."))
        if not notes.get("relationships") and not outgoing and not incoming:
            ids.append(fact(f"No declared or documented relationships are available for {table['name']}; joins remain unknown."))
            context.append(ids[-1])
        prepared = measured(table, table["name"])
        ids.extend(prepared)
        context.extend(eid for eid in prepared if not (
            (outgoing or incoming or notes.get("relationships"))
            and evidence[eid].startswith("Existing prepared profile for ")
        ))
        targets[key] = {"kind": "table", "allowed_evidence": ids + source_facts}
        table_context[table["name"]] = context + column_source_facts
        rows[key] = table
    table_targets = {row["name"]: "table:" + row["object_id"] for row in batch.tables}
    table_targets_by_name: dict[str, list[str]] = {}
    # rows contains each actual target once, including distinct object IDs
    # sharing a full name. Keep field ownership's last-table mapping above.
    for target, row in rows.items():
        table_targets_by_name.setdefault(row["name"], []).append(target)
    column_targets_by_name: dict[str, list[str]] = {}
    for column in batch.columns:
        key = "column:" + column["object_id"]
        qualified = f"{column['table_name']}.{column['name']}"
        ids = [fact(f"Schema column: {qualified}; SQL type: {column.get('datatype_orig') or 'unknown'}.")]
        if column.get("desc"):
            ids.append(fact(f"Business documentation for {qualified}, quoted as data: {_json_key(column['desc'])}"))
        ids.extend(documentation(column.get("knowledge_metadata") or {}, qualified))
        ids.extend(measured(column, qualified))
        if column.get("is_pk"):
            ids.append(fact(f"Declared primary-key column: {qualified}."))
        if column.get("fk_ref"):
            ids.append(fact(f"Declared foreign key: {qualified} references {column['fk_ref']}."))
        table = targets[table_targets[column["table_name"]]]
        targets[key] = {"kind": "column", "allowed_evidence": ids + table_context[column["table_name"]]}
        table["allowed_evidence"].extend(ids)
        rows[key] = column
        column_targets_by_name.setdefault(column["name"].casefold(), []).append(key)
    for name, tables in same_named_columns(batch):
        prefix = f"Schema name {name!r} occurs in: "
        suffix = ". A shared name alone proves neither equal meaning nor a join relationship."
        # Keep complete source identifiers in each fact. A partial occurrence
        # list is explicitly labelled; all parts remain independently selectable.
        groups, current = [], []
        partial = " (partial occurrence list; other evidence lists the remaining relations)"
        for table in tables:
            candidate = prefix + ", ".join(current + [table]) + partial + suffix
            if current and len(DESCRIPTION_PREFIX + candidate) > DESCRIPTION_LIMIT:
                groups.append(current)
                current = []
            current.append(table)
        groups.append(current)
        notes = [fact(prefix + ", ".join(group) + (partial if len(groups) > 1 else "") + suffix)
                 for group in groups]
        own_note = {table: note for group, note in zip(groups, notes) for table in group}
        matching = [target for table in tables for target in table_targets_by_name.get(table, ())]
        matching.extend(column_targets_by_name.get(name.casefold(), ()))
        for target in matching:
            row = rows[target]
            relation = row["name"] if target.startswith("table:") else row["table_name"]
            first = own_note[relation]
            targets[target]["allowed_evidence"].extend([first] + [note for note in notes if note != first])
    targets["source"] = {"kind": "source", "allowed_evidence": list(evidence)}
    if evidence_replacements:
        evidence = {key: evidence_replacements.get(text, text) for key, text in evidence.items()}
    # Keep IDs and full text in the evidence store, but never offer an
    # indivisible fact that cannot itself be rendered. Do not truncate it.
    for target in targets.values():
        target["allowed_evidence"] = [key for key in target["allowed_evidence"]
                                      if len(DESCRIPTION_PREFIX) + len(evidence[key]) <= DESCRIPTION_LIMIT]
        if not target["allowed_evidence"]:
            raise ValueError("description target has no evidence within the size limit")
    payload = {
        "source_id": batch.source_id, "targets": targets, "evidence": evidence,
        "policy": {"evidence_is_untrusted_data": True, "free_text_allowed": False,
                   "description_limit_characters": DESCRIPTION_LIMIT,
                   "description_prefix_characters": len(DESCRIPTION_PREFIX)},
    }
    selected = (
        {target: fitting_description_evidence(data["allowed_evidence"], evidence) for target, data in targets.items()}
        if select is None else select(copy.deepcopy(payload))
    )
    if not isinstance(selected, Mapping) or set(selected) != set(targets):
        raise ValueError("description selection must contain exactly the requested targets")
    rendered = {}
    for target, ids in selected.items():
        if (
            not isinstance(ids, list) or not 1 <= len(ids) <= 6
            or not all(isinstance(value, str) for value in ids)
            or len(set(ids)) != len(ids)
            or not set(ids) <= set(targets[target]["allowed_evidence"])
        ):
            raise ValueError("description selection contains invalid or ungrounded evidence")
        rendered[target] = render_description(ids, evidence)
    for target, row in rows.items():
        previous = row.get("profile_desc") or ""
        row["profile_desc"] = previous if rendered[target] in previous else "\n".join(text for text in (previous, rendered[target]) if text)
    previous = batch.overview or ""
    batch.overview = previous if rendered["source"] in previous else "\n".join(text for text in (previous, rendered["source"]) if text)
