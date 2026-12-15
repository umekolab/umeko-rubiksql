"""Copy and verify isolated HB generations without provider-wide deletion.

The publication controller owns writer exclusion and reader drain. These functions
must only receive its inactive slot; no function drops a database or collection.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from itertools import islice
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import heavenbase as hb
from heavenbase.workspace.catalog import Catalog
from sqlalchemy import Engine, inspect

from .profile_runtime import profile_repository, verify_active_profile_artifact
from .schema import ColumnProfileVectorEntity
from .workspace import PROFILE_ENTITIES

__all__ = ["assert_workspace_isolation", "clear_workspace", "clone_workspace", "verify_workspace", "verify_workspace_copy"]


def _page_size(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("batch_size must be a positive integer")
    return value


def _file_identity(value: str) -> tuple[str, Any]:
    if value.startswith("file:"):
        value = unquote(urlsplit(value).path)
    path = Path(value).resolve(strict=True)
    stat = path.stat()
    return ("inode", (stat.st_dev, stat.st_ino))


def _storage_identity(backend: Any) -> tuple[Any, ...]:
    """Resolve live physical scope, rejecting adapters without a proven seam."""
    database = getattr(backend, "db", None)
    engine = getattr(database, "engine", None)
    if isinstance(engine, Engine):
        if engine.dialect.name == "sqlite":
            with engine.connect() as connection:
                files = connection.exec_driver_sql("PRAGMA database_list").all()
            if any(row[1] not in {"main", "temp"} for row in files):
                raise RuntimeError("cannot prove publication isolation for attached SQL databases")
            main = next((row[2] for row in files if row[1] == "main"), "")
            if not main:
                raise RuntimeError("publication requires durable isolated SQL storage")
            return ("sql-file", *_file_identity(main))
        schema = inspect(engine).default_schema_name
        name = engine.url.database
        if engine.dialect.name == "postgresql":
            with engine.connect() as connection:
                name, schema = connection.exec_driver_sql("SELECT current_database(), current_schema()").one()
        if not name or not schema:
            raise RuntimeError("cannot prove SQL publication namespace isolation")
        tables = getattr(backend, "tables", None)
        if not isinstance(tables, Mapping) or not tables:
            raise RuntimeError("SQL backend does not expose provisioned publication tables")
        inspector = inspect(engine)
        for table in tables.values():
            if table.schema not in {None, schema} or not inspector.has_table(table.name, schema=schema):
                raise RuntimeError("SQL publication tables are not isolated in the live schema")
        # Conservatively ignore host/user differences: aliases and differently
        # privileged accounts can address the same live database and schema.
        return ("sql-remote", engine.dialect.name, name, schema)
    path = getattr(backend, "path", None)
    client = getattr(backend, "client", None)
    namespace = getattr(backend, "database", None)
    if path is not None and client is not None and namespace:
        live_namespace = getattr(client, "database", None)
        if live_namespace != namespace:
            raise RuntimeError("configured and live vector namespace differ")
        return ("vector-file", *_file_identity(str(path)), str(namespace))
    uri = getattr(backend, "uri", None)
    if uri and client is not None and namespace:
        parsed = urlsplit(str(uri))
        if parsed.scheme in {"http", "https", "tcp", "grpc"} and callable(getattr(client, "list_collections", None)):
            # Remote aliases can point to one cluster. A different namespace is
            # required even when endpoints or credentials differ.
            client.list_collections()
            return ("vector-remote", str(namespace))
    raise RuntimeError("backend does not expose a verifiable publication storage identity")


def _routes(workspace: hb.HeavenBase, entity: type[hb.Entity]) -> list[str]:
    return sorted({binding.backend for binding in workspace.storage_plans[entity.schema().entity_id].bindings})


def assert_workspace_isolation(source: hb.HeavenBase, target: hb.HeavenBase) -> None:
    """Reject overlapping or unverifiable live storage before any target mutation.

    Args:
        source: Protected active workspace.
        target: Pre-provisioned inactive workspace.

    Raises:
        RuntimeError: Storage aliases, a schema is absent, or physical independence
            cannot be proven. Different credentials/endpoints alone are not proof.
    """
    if source is target:
        raise RuntimeError("publication slots must be physically isolated")
    inventories = []
    for workspace in (source, target):
        names = set()
        for entity in (*PROFILE_ENTITIES, Catalog):
            if entity.schema().entity_id not in workspace.entities:
                raise RuntimeError("publication slot lacks the complete application schema")
            names.update(_routes(workspace, entity))
        inventories.append({_storage_identity(workspace.backends.get(name)) for name in names})
    if inventories[0] & inventories[1]:
        raise RuntimeError("publication slots share physical storage")


def _batches(rows: Iterator[dict[str, Any]], size: int) -> Iterator[list[dict[str, Any]]]:
    try:
        while batch := list(islice(rows, size)):
            yield batch
    finally:
        close = getattr(rows, "close", None)
        if callable(close):
            close()


def _selected(row: Mapping[str, Any], entity: type[hb.Entity], versions: Mapping[str, str] | None) -> bool:
    return versions is None or entity is not ColumnProfileVectorEntity or versions.get(str(row.get("source_id"))) == row.get("version_id")


def _rows(workspace: hb.HeavenBase, entity: type[hb.Entity], size: int, versions: Mapping[str, str] | None) -> Iterator[list[dict[str, Any]]]:
    entity_id = entity.schema().entity_id
    routes = _routes(workspace, entity)
    for index, name in enumerate(routes):
        iterator = iter(workspace.backends.get(name).iter_scan(entity_id, batch_size=size))
        for fragments in _batches(iterator, size):
            fragments = [row for row in fragments if _selected(row, entity, versions)]
            ids = [row["object_id"] for row in fragments]
            previous = set()
            for prior in routes[:index]:
                found = workspace.backends.get(prior).exists_many(entity_id, ids)
                if len(found) != len(ids):
                    raise RuntimeError("publication scan received incomplete existence results")
                previous.update(object_id for object_id, present in zip(ids, found) if present)
            ids = [object_id for object_id in ids if object_id not in previous]
            if ids:
                rows = workspace.get_many(ids, entity=entity)
                if len(rows) != len(ids) or any(row is None for row in rows):
                    raise RuntimeError("publication scan lost a stored row")
                yield rows


def _same(left: Any, right: Any, *, vector: bool = False) -> bool:
    if vector:
        if left is None or right is None or isinstance(left, (str, bytes, Mapping)) or isinstance(right, (str, bytes, Mapping)):
            return False
        try:
            return (len(left) == len(right)
                    and all(math.isfinite(float(a)) and math.isfinite(float(b))
                            and math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-7)
                            for a, b in zip(left, right)))
        except (TypeError, ValueError, OverflowError):
            return False
    return left == right


def _verify_rows(workspace: hb.HeavenBase, entity: type[hb.Entity], expected: list[dict[str, Any]]) -> None:
    schema = entity.schema()
    ids = [row["object_id"] for row in expected]
    actual = workspace.get_many(ids, entity=entity)
    if len(actual) != len(ids):
        raise RuntimeError("publication readback returned incomplete rows")
    vector_fields = {binding.field_name for binding in workspace.storage_plans[schema.entity_id].bindings
                     if binding.strategy == "vector"}
    for left, right in zip(expected, actual):
        for field, spec in schema.fields.items():
            value = left.get(field)
            if value is None:
                if spec.required:
                    raise RuntimeError("publication row lacks a required field")
            else:
                spec.dtype.validate(value)
        if right is None or any(not _same(value, right.get(field), vector=field in vector_fields)
                                for field, value in left.items() if field in schema.fields):
            raise RuntimeError(f"publication row readback failed for {schema.entity_id}")
    for name in _routes(workspace, entity):
        bindings = workspace.storage_plans[schema.entity_id].bindings
        fields = {item.field_name for item in bindings if item.backend == name and item.field_name in vector_fields}
        authoritative = {item.field_name for item in bindings if item.strategy != "vector"}
        if not fields:
            continue
        fragments = workspace.backends.get(name).get_many(schema.entity_id, ids)
        if len(fragments) != len(ids):
            raise RuntimeError("publication vector route returned incomplete rows")
        for left, fragment in zip(expected, fragments):
            if fragment is None:
                raise RuntimeError("publication vector route is missing a row")
            present_vectors = fields.intersection(fragment)
            if not present_vectors:
                raise RuntimeError("publication vector route contains no stored vector")
            for field in fields:
                stored = fragment.get(field)
                # HB can back several logical vectors with one physical index
                # (for example Chroma RuleEntity); authoritative inline copies
                # own the remaining fields used by exact retrieval. A vector-only
                # field can never take this path, nor can an empty vector row.
                if stored is None and field not in present_vectors and field in authoritative:
                    continue
                decoded = None if stored is None else schema.get(field).dtype.decode(stored)
                if not _same(left[field], decoded, vector=True):
                    raise RuntimeError(f"publication physical vector readback failed for {schema.entity_id}.{field} on {name}")


def clear_workspace(target: hb.HeavenBase, *, protected_workspace: hb.HeavenBase, batch_size: int = 256) -> None:
    """Clear only application rows in a proven-isolated, drained inactive slot.

    Args:
        target: Inactive, exclusively owned generation.
        protected_workspace: Active generation that must remain untouched.
        batch_size: Maximum reset page size.

    Raises:
        RuntimeError: Isolation, deletion progress or final empty checks fail.
        ValueError: The page size is invalid.

    Notes:
        The controller must hold its writer lock and prove all old readers have
        drained. Derived catalog rows for the same application entities are also
        removed, including catalog-only leftovers; unrelated catalog rows remain.
        This function never removes backend namespaces or schema tables.
    """
    size = _page_size(batch_size)
    assert_workspace_isolation(protected_workspace, target)
    repository = profile_repository(target)
    repository.has_schema()  # Reject partial control schema before first delete.
    for entity in reversed(PROFILE_ENTITIES):
        entity_id = entity.schema().entity_id
        for name in _routes(target, entity):
            backend = target.backends.get(name)
            previous = None
            while True:
                iterator = iter(backend.iter_scan(entity_id, batch_size=size))
                batches = _batches(iterator, size)
                batch = next(batches, [])
                batches.close()
                if not batch:
                    break
                ids = [row["object_id"] for row in batch]
                if ids == previous:
                    raise RuntimeError("publication slot reset made no progress")
                target.delete_many([(entity, object_id) for object_id in ids], edges="detach")
                previous = ids
    _clear_application_catalog(target, size)
    repository.clear()
    target.refresh()


def _clear_application_catalog(workspace: hb.HeavenBase, size: int) -> None:
    """Remove bounded pages of owned index rows left after interrupted deletes."""
    owned = {entity.schema().entity_id for entity in PROFILE_ENTITIES}
    catalog_id = Catalog.schema().entity_id
    for name in _routes(workspace, Catalog):
        backend = workspace.backends.get(name)
        previous = None
        while True:
            ids = []
            batches = _batches(iter(backend.iter_scan(catalog_id, batch_size=size)), size)
            try:
                for batch in batches:
                    ids = [row["object_id"] for row in batch if row.get("target_entity") in owned]
                    if ids:
                        break
            finally:
                batches.close()
            if not ids:
                break
            if set(ids) == previous:
                raise RuntimeError("publication catalog reset made no progress")
            workspace.delete_many([(Catalog, object_id) for object_id in ids], edges="detach")
            previous = set(ids)


def verify_workspace(workspace: hb.HeavenBase, *, batch_size: int = 256) -> dict[str, int]:
    """Verify a generation's complete logical/physical data without model calls.

    Args:
        workspace: Immutable existing or candidate generation.
        batch_size: Maximum scan/readback page size.

    Returns:
        Counts for every application entity, including historical exact vectors,
        plus ``profile_records`` for all five owned raw control tables.

    Raises:
        RuntimeError: Required schema, row/vector parity or active-profile evidence
            is inconsistent. Unknown/missing required vectors never recompute.
        ValueError: A persisted dtype or page size is invalid.

    Notes:
        This is read-only and never provisions profile tables. An entirely absent
        profile-control schema is valid for metadata-only stores; partial schemas
        fail. External writers must be excluded throughout verification.
    """
    size = _page_size(batch_size)
    versions = profile_repository(workspace).active_versions()
    active_vector_counts = dict.fromkeys(versions, 0)
    counts = {}
    for entity in PROFILE_ENTITIES:
        if entity.schema().entity_id not in workspace.entities:
            raise RuntimeError("publication slot lacks the complete application schema")
        count = 0
        for batch in _rows(workspace, entity, size, None):
            _verify_rows(workspace, entity, batch)
            if entity is ColumnProfileVectorEntity:
                for row in batch:
                    source_id = row["source_id"]
                    if versions.get(source_id) == row["version_id"]:
                        active_vector_counts[source_id] += 1
            count += len(batch)
        entity_id = entity.schema().entity_id
        for name in _routes(workspace, entity):
            actual = 0
            iterator = iter(workspace.backends.get(name).iter_scan(entity_id, batch_size=size))
            for batch in _batches(iterator, size):
                actual += len(batch)
            if actual != count:
                raise RuntimeError("publication physical route identity count differs")
        counts[entity_id] = count
    for source_id in versions:
        if verify_active_profile_artifact(workspace, source_id, batch_size=size) != active_vector_counts[source_id]:
            raise RuntimeError("active exact-profile vector domain differs from main")
    counts["profile_records"] = profile_repository(workspace).count_records()
    return counts


def verify_workspace_copy(source: hb.HeavenBase, target: hb.HeavenBase, *, batch_size: int = 256) -> dict[str, int]:
    """Verify complete copied application rows and physical vector identity domains.

    The protected source must remain immutable. Historic exact-profile artifacts
    are excluded; target must contain only each source's active exact version.
    No embedding/model calls are performed.
    """
    size = _page_size(batch_size)
    versions = profile_repository(source).active_versions()
    counts = {}
    for entity in PROFILE_ENTITIES:
        count = 0
        for batch in _rows(source, entity, size, versions):
            _verify_rows(source, entity, batch)
            _verify_rows(target, entity, batch)
            count += len(batch)
        entity_id = entity.schema().entity_id
        # Every route must contain exactly the copied domain: a hydrated main
        # query alone cannot detect vector-only leftovers after interrupted writes.
        for name in _routes(target, entity):
            actual_count = 0
            iterator = iter(target.backends.get(name).iter_scan(entity_id, batch_size=size))
            for fragments in _batches(iterator, size):
                ids = [row["object_id"] for row in fragments]
                rows = source.get_many(ids, entity=entity)
                if len(rows) != len(ids) or any(row is None or not _selected(row, entity, versions) for row in rows):
                    raise RuntimeError("publication target contains unexpected physical rows")
                actual_count += len(fragments)
            if actual_count != count:
                raise RuntimeError("publication physical route identity count differs")
        counts[entity_id] = count
    if profile_repository(target).active_versions() != versions:
        raise RuntimeError("publication exact-profile pointers differ")
    for source_id in versions:
        verify_active_profile_artifact(target, source_id, batch_size=size)
    counts["profile_records"] = profile_repository(target).count_records()
    return counts


def clone_workspace(source: hb.HeavenBase, target: hb.HeavenBase, *, batch_size: int = 256) -> dict[str, int]:
    """Reset, copy and verify one isolated inactive generation in bounded batches.

    Args:
        source: Immutable active workspace; ordinary query readers may continue.
        target: Pre-provisioned inactive workspace with no remaining readers.
        batch_size: Maximum rows held per backend scan and write.

    Returns:
        Copied row counts keyed by application entity identifier.

    Raises:
        RuntimeError: Physical isolation or copy/readback verification fails.
        ValueError: Stored rows are invalid or the page size is invalid.

    Notes:
        Failure leaves the active source untouched and the target unpublished.
        The publication controller, not this storage function, owns reader drain,
        writer exclusion and the atomic serving pointer. Models are never called.
    """
    size = _page_size(batch_size)
    assert_workspace_isolation(source, target)
    versions = profile_repository(source).active_versions()
    if versions and not profile_repository(target).has_schema():
        raise RuntimeError("target profile-control schema must be provisioned")
    # Check every required physical vector before discarding the old inactive
    # copy. Missing derives must fail, never silently call an embedding provider.
    verify_workspace(source, batch_size=size)
    clear_workspace(target, protected_workspace=source, batch_size=size)
    for entity in PROFILE_ENTITIES:
        for batch in _rows(source, entity, size, versions):
            target.upsert_many(entity, batch)
    profile_repository(source).copy_active_to(profile_repository(target), batch_size=size)
    target.refresh()
    return verify_workspace_copy(source, target, batch_size=size)
