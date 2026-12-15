"""Compile public descriptions into an isolated product workspace, without source SQL or chat.

The core's paged stored-vector copy/readback algorithm is adapted to the product's
seven entities. Original mixed narratives remain in the admin history artifact;
current narratives are deterministic projections of effective notes and stored metrics.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from rubiksql_hb.publication_storage import _batches, _rows, _routes, _verify_rows
from rubiksql_hb.knowledge_profile import _render_column
from rubiksql_hb.schema import ColumnEntity

from ..hb.chroma_persist import prepare_collection_for_write
from ..hb.entities import column_text
from .checkpoint import fingerprint
from .profile import drop_quoted_documentation
from types import SimpleNamespace

MANIFEST = "public-knowledge.json"
COMPILER = 1


def target_key(kind, table, column=None):
    return json.dumps({"kind": kind, "table": table, "column": column if kind == "column" else None},
                      ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def paged_rows(ws, entity):
    if entity is not ws.entities.Rule:
        yield from _rows(ws._ws, entity, 256, None)
        return
    # Rule's complete row, including both vectors, is authoritative in main.
    # The caller holds the personal-rule writer lock throughout this export.
    # Do not re-read recently upserted IDs through Chroma's independent index.
    schema = entity.schema()
    main = ws._ws.backends.get("main")
    for fragments in _batches(iter(main.iter_scan(schema.entity_id, batch_size=256)), 256):
        batch = []
        for fragment in fragments:
            row = {}
            for name, spec in schema.fields.items():
                value = fragment.get(name)
                if value is None and spec.required:
                    raise RuntimeError("publication row lacks a required field")
                if name in fragment:
                    row[name] = spec.dtype.decode(value) if value is not None else None
                    if value is not None:
                        spec.dtype.validate(row[name])
            batch.append(row)
        yield batch


def clone_product(source, target, user_lock, check=lambda: None, *, transform=None, resuming=False):
    if source.directory.resolve() == target.directory.resolve() or source.id == target.id:
        raise ValueError("候选知识库必须使用独立目录与工作区身份")
    counts = {}
    for entity in source.entities.all:
        destination = target.entities.resolve(entity) if transform is not None else entity

        def copy_entity():
            total = 0
            stale_rules = set()
            if resuming and entity is source.entities.Rule:
                # Personal rules may have been deleted since an earlier attempt copied them.
                stale_rules = {row["object_id"] for batch in paged_rows(target, destination) for row in batch}
            # Set the official minimum before the first write, including one-row rules.
            vector = any(b.strategy == "vector" for b in source._ws.storage_plans[entity.schema().entity_id].bindings)
            initialized = False
            for batch in paged_rows(source, entity):
                check()
                if entity is not source.entities.Rule:
                    _verify_rows(source._ws, entity, batch)
                if transform is not None:
                    transform(entity, batch)
                if vector and not initialized:
                    prepare_collection_for_write(target, destination, 2)
                    initialized = True
                target.upsert_many(destination, batch)
                if vector and len(batch) == 1 and total == 0:
                    target.upsert_many(destination, batch)
                _verify_rows(target._ws, destination, batch)
                if stale_rules:
                    stale_rules.difference_update(row["object_id"] for row in batch)
                total += len(batch)
            if stale_rules:
                target.delete_many(destination, sorted(stale_rules))
            for route in _routes(target._ws, destination):
                actual = sum(1 for _ in target._ws.backends.get(route).iter_scan(destination.schema().entity_id, batch_size=256))
                if actual != total:
                    raise RuntimeError("候选知识复制条目数不一致")
            counts[entity.__name__] = total
        # Personal rules are mutable. Freeze their complete export, not every entity.
        if entity is source.entities.Rule:
            with user_lock:
                copy_entity()
        else:
            copy_entity()
    return counts


def read_manifest(directory: Path):
    path = directory / MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def vector_input(row):
    if (row.get("knowledge_metadata") or {}).get("description_source") == "profile_fallback":
        return row.get("desc") or ""
    return column_text(row["table_name"], row["name"], row.get("desc", ""), row.get("profile_desc", ""), row.get("datatype_orig", ""))


def _effective(notes, value, source="admin_manual"):
    result = copy.deepcopy(notes or {})
    if value is None:
        return result
    result["description"] = value
    result.pop("meaning", None)
    result["description_source"] = source
    for key in ("claims", "evidence", "conflicts"):
        if isinstance(result.get(key), list):
            result[key] = [item for item in result[key]
                           if isinstance(item, dict) and item.get("field") not in {"description", "meaning"}]
    priority = 1 + max((item.get("priority", 0) for item in result.get("evidence", []) if isinstance(item, dict)), default=0)
    result.setdefault("evidence", []).append({"field": "description", "source": source, "value": value, "priority": priority})
    return result


def schema_signatures(tables, columns):
    columns_by_table = {}
    for column in columns:
        columns_by_table.setdefault(column["table_name"], []).append(column)
    result = {target_key("column", row["table_name"], row["name"]): fingerprint([row["table_name"], row["name"], row.get("datatype_orig"), row.get("is_pk"), row.get("fk_ref")]) for row in columns}
    result.update({target_key("table", row["name"]): fingerprint([row["name"], row.get("pks"), sorted((c["name"], c.get("datatype_orig") or "") for c in columns_by_table.get(row["name"], ()))]) for row in tables})
    return result


def compile_rows(tables, columns, databases, entries, *, baseline=None, embed=None, dimension=0, dialect="sqlite", check=lambda: None, signatures=None):
    """Return baseline, archived legacy prose and input digests; mutate detached rows only."""
    all_rows = [(target_key("table", row["name"]), row) for row in tables]
    all_rows += [(target_key("column", row["table_name"], row["name"]), row) for row in columns]
    all_rows += [("source", row) for row in databases]
    old_vectors = {row["object_id"]: (vector_input(row), row.get("desc_vec")) for row in columns}
    original = {key: {name: copy.deepcopy(row.get(name)) for name in ("desc", "knowledge_metadata", "profile_desc", "profile_metrics") if name in row}
                for key, row in all_rows}
    base = copy.deepcopy(baseline or original)
    archived = {key: row for key, row in original.items() if row.get("profile_desc")} if baseline is None else {}
    current_signatures = schema_signatures(tables, columns)
    unapplied = {key: "target_changed_or_missing" for key, value in entries.items() if value is not None and
                 (key not in current_signatures or signatures is not None and signatures.get(key) != current_signatures[key])}
    for key, row in all_rows:
        for field, value in base.get(key, original[key]).items():
            row[field] = copy.deepcopy(value)
        override = entries.get(key) if key not in unapplied else None
        notes = row["knowledge_metadata"] = _effective(row.get("knowledge_metadata"), override)
        if override is not None:
            row["desc"] = override
        if key == "source":
            notes.pop("legacy_summary", None)  # The opaque historical narrative is retained in the baseline/archive.
            for field in ("claims", "evidence", "conflicts"):
                if isinstance(notes.get(field), list):
                    notes[field] = [item for item in notes[field] if not isinstance(item, dict) or item.get("field") != "legacy_summary"]
            row["profile_desc"] = "\n".join(str(notes[field]) for field in ("description", "meaning") if notes.get(field))
        elif "table_name" in row:
            metrics = row.get("profile_metrics") or {}
            if all(name in metrics for name in ("row_count", "non_null_count", "null_count", "observed_at")):
                # Phase one does not edit formats, expected values or semantic types.
                # Their measured checks remain valid; do not call a source-reading derivation.
                rendered_metrics = copy.deepcopy(metrics)
                rendered_metrics.setdefault("usage_notes", [])
                rendered_metrics.setdefault("unsupported", [])
                row["profile_desc"] = _render_column(row, rendered_metrics)
            else:
                row["profile_desc"] = ""
            if override is None and notes.get("description_source") == "profile_fallback":
                limit = ColumnEntity.schema().get("desc").dtype.max_chars
                row["desc"] = row["profile_desc"][:limit]
        else:
            row["profile_desc"] = "\n".join(
                f"Documented {field}: {json.dumps(notes[field], ensure_ascii=False)}"
                for field in ("grain", "relationships") if notes.get(field))
            if row.get("n_rows") is not None:
                row["profile_desc"] += f"\nLast stored row count: {row['n_rows']}; this edit did not read the database."
            if override is None and notes.get("description_source") == "profile_fallback":
                row["desc"] = "\n".join(str(notes[field]) for field in ("description", "meaning") if notes.get(field))
    drop_quoted_documentation(SimpleNamespace(tables=tables, columns=columns))
    generated, reused = 0, 0
    vectors = {}
    for row in columns:
        check()
        text = vector_input(row)
        old_text, old_vector = old_vectors[row["object_id"]]
        if text == old_text and old_vector is not None:
            row["desc_vec"] = old_vector
            reused += 1
            continue
        if embed is None:
            row.pop("desc_vec", None)
            continue
        if text not in vectors:
            vector = embed(text)
            if getattr(vector, "text", text.strip()) != text.strip():
                raise ValueError("列说明向量输入被截短，本次修改未应用")
            if len(vector) != dimension or not all(math.isfinite(float(v)) for v in vector) or not any(vector):
                raise ValueError("列说明检索向量无效，本次修改未应用")
            vectors[text] = list(vector)
            generated += 1
        row["desc_vec"] = vectors[text]
    return {"compiler": COMPILER, "base": base, "schema_signatures": current_signatures, "unapplied": unapplied,
            "components": {key: {"inputs": [key], "digest": fingerprint([row.get("desc"), row.get("knowledge_metadata"), row.get("profile_metrics")])}
                           for key, row in all_rows}}, archived, {"generated_vectors": generated, "reused_vectors": reused}
