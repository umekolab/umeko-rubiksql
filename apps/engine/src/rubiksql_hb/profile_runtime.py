"""Runtime bridge between the logical main store and versioned vector index."""

from __future__ import annotations

__all__ = [
    "ActiveProfileView",
    "HeavenBaseProfileVectorSink",
    "assert_profile_control_capabilities",
    "active_profile_pointer",
    "active_profile_version",
    "close_profile_repository",
    "profile_repository",
    "read_active_profile",
    "require_active_profile",
    "require_queryable_active_profile",
    "search_active_profile_vectors",
    "verify_active_profile_artifact",
]

import atexit
import hashlib
import json
import struct
import threading
from dataclasses import dataclass
from itertools import islice
from typing import Any

import heavenbase as hb
from sqlalchemy.engine import Engine

from .embedding import EMBEDDING_MODEL, embed
from .identifiers import RelationIdentifier
from .profile_job import (
    ActiveProfilePointer,
    ArtifactManifest,
    ColumnProfileRecord,
    ProfileConflictError,
    ProfilePublicationError,
    ProfileRepository,
    ProfileState,
    ProfileStore,
    column_records_digest,
)
from .schema import ColumnProfileVectorEntity
from .workspace import assert_profile_capabilities


@dataclass(frozen=True, slots=True)
class ActiveProfileView:
    """Represent one main-store-pointer-pinned set of exact column profiles.

    Args:
        source_id (str): Logical source that owns the profile.
        version_id (str): Immutable published profile version.
        snapshot_id (str): Source snapshot bound to every record.
        records (tuple[ColumnProfileRecord, ...]): Complete active profile rows.
        publication_epoch (int): Monotonic generation of the active pointer.
    """

    source_id: str
    version_id: str
    snapshot_id: str
    records: tuple[ColumnProfileRecord, ...]
    publication_epoch: int = 0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.publication_epoch, int)
            or isinstance(self.publication_epoch, bool)
            or self.publication_epoch < 0
        ):
            raise ValueError("publication_epoch must be a non-negative integer")

    def profile_for(self, table_name: str, column_name: str) -> ColumnProfileRecord | None:
        """Return a record by schema-qualified table and exact column name."""
        canonical_table = _canonical_relation_id(table_name)
        if canonical_table is None:
            return None
        for record in self.records:
            if (
                record.relation_id == canonical_table
                and record.column_name == column_name
            ):
                return record
        return None


_REPOSITORY_LOCK = threading.Lock()
_REPOSITORIES: dict[int, tuple[Engine, ProfileRepository]] = {}


def _resolved_tag(backend: Any, identifier: str) -> Any | None:
    """Read one valid adapter capability claim."""
    result = backend.tag(identifier)
    if result is None or getattr(result, "status", None) != "resolved":
        return None
    return result.value


def assert_profile_control_capabilities(workspace: hb.HeavenBase) -> Engine:
    """Return the logical main engine after its control-store adapter self-checks.

    The version pointer requires real SQL transactions and compare-and-set updates.
    HeavenBase does not currently expose a generic transaction capability, so this
    RubikSQL adapter deliberately consumes the SQL backend's owned ``Database.engine``
    seam. Providers without that seam are rejected only when profiling is enabled.
    """
    try:
        backend = workspace.backends.get("main")
    except (KeyError, TypeError) as exc:
        raise RuntimeError("profile control requires logical 'main'") from exc
    roles = _resolved_tag(backend, "storage-roles")
    if (
        not isinstance(roles, (list, tuple, set, frozenset))
        or "row" not in roles
        or _resolved_tag(backend, "sql") is not True
    ):
        raise RuntimeError(
            "profile control requires a transactional SQL adapter on logical 'main'"
        )
    database = getattr(backend, "db", None)
    engine = getattr(database, "engine", None)
    if not isinstance(engine, Engine):
        raise RuntimeError(
            "logical 'main' SQL adapter does not expose its transaction engine"
        )
    try:
        available = database.available(check=True)
    except Exception:
        available = False
    if available is not True:
        raise RuntimeError("logical 'main' profile-control store is unavailable")
    return engine


def profile_repository(workspace: hb.HeavenBase) -> ProfileRepository:
    """Return a repository bound to the workspace's logical main transaction engine."""
    engine = assert_profile_control_capabilities(workspace)
    key = id(engine)
    hit = _REPOSITORIES.get(key)
    if hit is not None and hit[0] is engine:
        return hit[1]
    with _REPOSITORY_LOCK:
        hit = _REPOSITORIES.get(key)
        if hit is not None and hit[0] is engine:
            return hit[1]
        repository = ProfileRepository(engine)
        _REPOSITORIES[key] = (engine, repository)
        return repository


def close_profile_repository(workspace: hb.HeavenBase | None = None) -> None:
    """Forget cached repositories without disposing workspace-owned engines."""
    with _REPOSITORY_LOCK:
        if workspace is None:
            _REPOSITORIES.clear()
            return
        engine = assert_profile_control_capabilities(workspace)
        _REPOSITORIES.pop(id(engine), None)


atexit.register(close_profile_repository)


def active_profile_pointer(
    source_id: str,
    *,
    workspace: hb.HeavenBase | None = None,
    repository: ProfileStore | None = None,
) -> ActiveProfilePointer:
    """Read the main-store-authoritative version and publication epoch.

    Args:
        source_id (str): Logical source identifier.
        workspace (hb.HeavenBase | None): Workspace whose logical `main` supplies
            the repository when `repository` is omitted.
        repository (ProfileStore | None): Explicit authoritative profile store.

    Returns:
        ActiveProfilePointer: Current version and monotonic publication epoch.

    Raises:
        ValueError: If neither an explicit repository nor a workspace is supplied.
    """

    repo = (
        repository
        if repository is not None
        else _require_workspace_repository(workspace)
    )
    return repo.active_pointer(source_id)


def active_profile_version(
    source_id: str,
    *,
    workspace: hb.HeavenBase | None = None,
    repository: ProfileStore | None = None,
) -> str | None:
    """Read only the main-store-authoritative active version.

    Args:
        source_id (str): Logical source identifier.
        workspace (hb.HeavenBase | None): Workspace whose logical `main` supplies
            the repository when `repository` is omitted.
        repository (ProfileStore | None): Explicit authoritative profile store.

    Returns:
        str | None: Active version, or `None` before first publication.

    Raises:
        ValueError: If neither an explicit repository nor a workspace is supplied.
    """

    return active_profile_pointer(
        source_id,
        workspace=workspace,
        repository=repository,
    ).version_id


def read_active_profile(
    source_id: str,
    *,
    workspace: hb.HeavenBase | None = None,
    repository: ProfileStore | None = None,
) -> ActiveProfileView | None:
    """Read rows pinned to one complete active pointer or fail closed.

    Args:
        source_id (str): Logical source identifier.
        workspace (hb.HeavenBase | None): Workspace whose logical `main` supplies
            the repository when `repository` is omitted.
        repository (ProfileStore | None): Explicit authoritative profile store.

    Returns:
        ActiveProfileView | None: Coherent active profile, or `None` before first
        publication.

    Raises:
        RuntimeError: If the pointer changes during the read or its rows are not
            one coherent version.
        ValueError: If neither an explicit repository nor a workspace is supplied.
    """

    repo = (
        repository
        if repository is not None
        else _require_workspace_repository(workspace)
    )
    before = repo.active_pointer(source_id)
    records = repo.read_active_columns(source_id)
    after = repo.active_pointer(source_id)
    if after != before:
        raise RuntimeError(
            f"active profile pointer for source {source_id!r} changed while reading"
        )
    if not records:
        if before.version_id is not None:
            raise RuntimeError(
                f"active profile for source {source_id!r} contains no column rows"
            )
        return None
    versions = {record.version_id for record in records}
    snapshots = {record.snapshot_id for record in records}
    sources = {record.source_id for record in records}
    if (
        versions != {before.version_id}
        or len(snapshots) != 1
        or sources != {source_id}
        or before.source_id != source_id
    ):
        raise RuntimeError(
            f"active profile for source {source_id!r} is not one coherent version"
        )
    return ActiveProfileView(
        source_id=source_id,
        version_id=next(iter(versions)),
        snapshot_id=next(iter(snapshots)),
        records=records,
        publication_epoch=before.publication_epoch,
    )


def require_active_profile(
    source_id: str,
    *,
    workspace: hb.HeavenBase | None = None,
    repository: ProfileStore | None = None,
) -> ActiveProfileView:
    """Return an active view or fail closed for an exact-daily source.

    Args:
        source_id (str): Logical source identifier.
        workspace (hb.HeavenBase | None): Workspace whose logical `main` supplies
            the repository when `repository` is omitted.
        repository (ProfileStore | None): Explicit authoritative profile store.

    Returns:
        ActiveProfileView: Coherent active profile pinned to its complete pointer.

    Raises:
        RuntimeError: If no active version exists or its read is incoherent.
        ValueError: If neither an explicit repository nor a workspace is supplied.
    """
    view = read_active_profile(
        source_id,
        workspace=workspace,
        repository=repository,
    )
    if view is None:
        raise RuntimeError(f"source {source_id!r} has no ACTIVE profile version")
    return view


def _require_workspace_repository(
    workspace: hb.HeavenBase | None,
) -> ProfileRepository:
    """Resolve the default repository without importing the serving layer."""
    if workspace is None:
        raise ValueError("workspace is required when repository is not supplied")
    return profile_repository(workspace)


def _vector_object_id(record: ColumnProfileRecord) -> str:
    """Build a version-owning vector primary key so rollback data can coexist."""
    payload = "\x1f".join(
        (
            record.source_id,
            record.version_id,
            record.schema_name,
            record.table_name,
            record.column_name,
        )
    )
    # HB Identifier is capped at 63 characters; 60 hex chars retain 240 bits while
    # leaving the version-owning primary key provider-portable.
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:60]


def _vector_digest(vector: list[float]) -> str:
    """Hash the provider-portable float32 representation of one vector."""
    packed = struct.pack(f"<{len(vector)}f", *(float(value) for value in vector))
    return "sha256:" + hashlib.sha256(packed).hexdigest()


def _record_digest(row: dict[str, Any]) -> str:
    """Hash every persisted non-vector field except this digest itself."""
    payload = {
        key: value
        for key, value in row.items()
        if key not in {"profile_vec", "record_digest", "score"}
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _stored_vector_digest(row: dict[str, Any]) -> str | None:
    """Return a digest for a provider row, or ``None`` for malformed vectors."""
    value = row.get("profile_vec")
    if value is None or isinstance(value, (str, bytes, bytearray, dict)):
        return None
    try:
        vector = [float(item) for item in value]
        return _vector_digest(vector)
    except (OverflowError, TypeError, ValueError, struct.error):
        return None


def _stored_row_is_intact(row: dict[str, Any]) -> bool:
    """Verify both the vector bytes and all persisted non-vector metadata."""
    return (
        row.get("vector_digest") == _stored_vector_digest(row)
        and row.get("record_digest") == _record_digest(row)
    )


def _canonical_relation_id(value: object) -> str | None:
    """Return one canonical source-scoped relation ID, failing closed."""
    try:
        return RelationIdentifier.from_stable_id(value).stable_id
    except (TypeError, ValueError):
        return None


def _stored_column_id(row: dict[str, Any]) -> str | None:
    """Recover one canonical column identity from structured vector metadata."""
    schema = row.get("schema_name")
    table = row.get("table_name")
    column = row.get("column_name")
    if not all(isinstance(value, str) and value for value in (schema, table, column)):
        return None
    try:
        relation = RelationIdentifier.from_stable_id(table)
        column_id = relation.column(column).stable_id
    except (TypeError, ValueError):
        return None
    if relation.schema != schema:
        return None
    return column_id


def _vector_row(
    record: ColumnProfileRecord,
    *,
    expected: ArtifactManifest,
    vector: list[float] | None = None,
) -> dict[str, Any]:
    """Build one integrity-bound row for the vec backend."""
    if vector is None:
        vector = embed(record.profile_text)
    row: dict[str, Any] = {
        "object_id": _vector_object_id(record),
        "source_id": record.source_id,
        "version_id": record.version_id,
        "snapshot_id": record.snapshot_id,
        "schema_name": record.schema_name,
        "table_name": record.relation_id,
        "column_name": record.column_name,
        "data_type": record.data_type,
        "profile_text": record.profile_text,
        "fact_digest": record.fact_digest,
        "artifact_digest": expected.digest,
        "artifact_item_count": expected.item_count,
        "embedding_model": EMBEDDING_MODEL,
        "vector_digest": _vector_digest(vector),
        "profile_vec": vector,
    }
    row["record_digest"] = _record_digest(row)
    return row


def verify_active_profile_artifact(workspace: hb.HeavenBase, source_id: str, *, batch_size: int = 256) -> int:
    """Verify an active main/vector artifact without any embedding/model calls.

    Args:
        workspace: Immutable generation to verify.
        source_id: Published exact-profile source.
        batch_size: Maximum column payloads fetched together from main.

    Returns:
        Number of complete, integrity-checked profile vectors.

    Raises:
        RuntimeError: A pointer, main stage, vector or metadata digest is invalid.

    Notes:
        Verifies stored vectors rather than recomputing embeddings. The generation
        storage owner separately checks exhaustive physical-route identity parity.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    repository = profile_repository(workspace)
    pointer = repository.active_pointer(source_id)
    if pointer.version_id is None:
        raise RuntimeError("source has no active profile artifact")
    stage = repository.column_stage(pointer.version_id)
    if stage is None:
        raise RuntimeError("active profile stage is missing")
    count = 0
    records = repository.iter_active_columns(source_id, batch_size=batch_size)
    try:
        while batch := list(islice(records, batch_size)):
            rows = workspace.get_many([_vector_object_id(record) for record in batch], entity=ColumnProfileVectorEntity)
            if len(rows) != len(batch):
                raise RuntimeError("active exact-profile vector readback is incomplete")
            for record, row in zip(batch, rows):
                if row is None or not _stored_row_is_intact(row):
                    raise RuntimeError("active exact-profile vector integrity failed")
                expected = _vector_row(record, expected=stage.artifact(), vector=row["profile_vec"])
                if any(row.get(key) != value for key, value in expected.items() if key != "profile_vec"):
                    raise RuntimeError("active exact-profile vector metadata differs from main")
                count += 1
    finally:
        records.close()
    if repository.active_pointer(source_id) != pointer:
        raise RuntimeError("active exact-profile pointer changed during verification")
    return count


class HeavenBaseProfileVectorSink:
    """Immutable profile adapter over the workspace's logical vector route."""

    def __init__(self, workspace: hb.HeavenBase) -> None:
        self._workspace = workspace

    def _metadata_rows(self, version_id: str) -> list[dict[str, Any]]:
        return (
            self._workspace.query(ColumnProfileVectorEntity)
            .where({"version_id": {"$eq": version_id}})
            .select(
                "object_id",
                "source_id",
                "version_id",
                "snapshot_id",
                "schema_name",
                "table_name",
                "column_name",
                "data_type",
                "profile_text",
                "fact_digest",
                "artifact_digest",
                "artifact_item_count",
                "embedding_model",
                "vector_digest",
                "record_digest",
                "profile_vec",
            )
            .execute()
            .rows()
        )

    def seal(
        self,
        records: tuple[ColumnProfileRecord, ...],
        *,
        expected: ArtifactManifest,
        expected_source_id: str,
        expected_column_ids: tuple[str, ...],
    ) -> None:
        """Write or idempotently complete one immutable vector version."""
        if expected.item_count != len(records):
            raise ValueError("vector record count must match the expected artifact")
        source_ids = {record.source_id for record in records}
        if len(source_ids) != 1:
            raise ValueError("every vector record must belong to one source_id")
        source_id = next(iter(source_ids))
        if source_id != expected_source_id:
            raise ValueError("every vector record must match expected_source_id")
        expected_columns = tuple(expected_column_ids)
        if (
            len(expected_columns) != expected.item_count
            or len(expected_columns) != len(set(expected_columns))
        ):
            raise ValueError("expected_column_ids must exactly match the artifact item count")
        record_columns = tuple(record.column_id for record in records)
        if (
            len(record_columns) != len(set(record_columns))
            or set(record_columns) != set(expected_columns)
        ):
            raise ValueError("vector records must exactly match expected_column_ids")
        if column_records_digest(records) != expected.digest:
            raise ValueError("vector records do not match the main artifact digest")
        rows: list[dict[str, Any]] = []
        for record in records:
            if (
                record.version_id != expected.version_id
                or record.snapshot_id != expected.snapshot_id
            ):
                raise ValueError(
                    "every vector record must match the expected version and snapshot"
                )
            rows.append(_vector_row(record, expected=expected))

        existing_rows = self._metadata_rows(expected.version_id)
        if any(not _stored_row_is_intact(row) for row in existing_rows):
            raise ProfileConflictError(
                f"vector profile version {expected.version_id!r} contains a "
                "corrupted immutable row"
            )
        existing = {
            row["object_id"]: {
                key: value for key, value in row.items() if key != "profile_vec"
            }
            for row in existing_rows
        }
        if len(existing) != len(existing_rows):
            raise ProfileConflictError(
                f"vector profile version {expected.version_id!r} contains "
                "duplicate immutable rows"
            )
        candidate = {
            row["object_id"]: {
                key: value for key, value in row.items() if key != "profile_vec"
            }
            for row in rows
        }
        if set(existing) - set(candidate) or any(
            existing[object_id] != candidate[object_id]
            for object_id in set(existing) & set(candidate)
        ):
            raise ProfileConflictError(
                f"vector profile version {expected.version_id!r} is immutable once written"
            )
        missing_rows = [row for row in rows if row["object_id"] not in existing]
        if missing_rows:
            self._workspace.upsert_many(ColumnProfileVectorEntity, missing_rows)
        if not self.is_queryable(
            expected.version_id,
            expected=expected,
            expected_source_id=source_id,
            expected_column_ids=expected_columns,
        ):
            raise ProfilePublicationError(
                f"vector profile version {expected.version_id!r} failed its filtered probe"
            )

    def is_queryable(
        self,
        version_id: str,
        *,
        expected: ArtifactManifest,
        expected_source_id: str,
        expected_column_ids: tuple[str, ...],
    ) -> bool:
        """Reconcile metadata and execute one version-filtered vector query."""
        rows = self._metadata_rows(version_id)
        if len(rows) != expected.item_count or not rows:
            return False
        expected_columns = tuple(expected_column_ids)
        if (
            len(expected_columns) != expected.item_count
            or len(expected_columns) != len(set(expected_columns))
        ):
            return False
        stored_columns = [_stored_column_id(row) for row in rows]
        if (
            any(column_id is None for column_id in stored_columns)
            or len(set(stored_columns)) != len(stored_columns)
            or set(stored_columns) != set(expected_columns)
        ):
            return False
        source_ids = {str(row.get("source_id") or "") for row in rows}
        if len(source_ids) != 1 or "" in source_ids:
            return False
        source_id = next(iter(source_ids))
        if source_id != expected_source_id:
            return False
        if any(
            row.get("version_id") != expected.version_id
            or row.get("snapshot_id") != expected.snapshot_id
            or row.get("artifact_digest") != expected.digest
            or row.get("artifact_item_count") != expected.item_count
            or row.get("embedding_model") != EMBEDDING_MODEL
            or not _stored_row_is_intact(row)
            for row in rows
        ):
            return False
        hits = (
            self._workspace.query(ColumnProfileVectorEntity)
            .where({"source_id": {"$eq": source_id}})
            .where({"version_id": {"$eq": version_id}})
            .near(
                "profile_vec",
                embed(str(rows[0]["profile_text"])),
                top_k=1,
                metric="cosine",
            )
            .execute()
            .rows()
        )
        return bool(hits) and all(
            row.get("source_id") == source_id
            and row.get("version_id") == version_id
            and _stored_column_id(row) in set(expected_columns)
            for row in hits
        )


def require_queryable_active_profile(
    workspace: hb.HeavenBase,
    source_id: str,
    *,
    repository: ProfileStore | None = None,
    expected_relations: tuple[str, ...] | None = None,
) -> ActiveProfileView:
    """Verify the main-store-active version and its exact vector artifact.

    This is the Phase-1 serving readiness gate. Logical ``main`` supplies the active
    pointer, rows, and immutable artifact manifest; logical ``vec``
    must contain the same version and pass a filtered nearest-neighbour probe.

    Args:
        workspace (hb.HeavenBase): Workspace that owns the logical vector backend
            and, when `repository` is omitted, the logical main backend.
        source_id (str): Logical source identifier.
        repository (ProfileStore | None): Explicit authoritative store. It must be
            the same logical main store used for the returned view.
        expected_relations (tuple[str, ...] | None): Exact relation scope required
            by the configured source.

    Returns:
        ActiveProfileView: Main-store view whose vector artifact is queryable and
        whose complete pointer remained current through the readiness probe.

    Raises:
        RuntimeError: If main/vector state is unavailable, incoherent, or changes
            during the probe.
    """
    if repository is None:
        assert_profile_capabilities(workspace)
    repo = repository if repository is not None else profile_repository(workspace)
    view = require_active_profile(source_id, workspace=workspace, repository=repo)
    run = repo.load_run(view.version_id)
    stage = repo.column_stage(view.version_id)
    main_artifact = stage.artifact() if stage is not None else None
    manifest_relations = tuple(run.manifest.relations) if run is not None else ()
    manifest_columns = set(run.manifest.columns) if run is not None else set()
    record_relations = {record.relation_id for record in view.records}
    record_columns = {record.column_id for record in view.records}
    if (
        run is None
        or stage is None
        or run.state is not ProfileState.ACTIVE
        or run.manifest.source_id != source_id
        or not manifest_relations
        or record_relations != set(manifest_relations)
        or record_columns != manifest_columns
        or (
            expected_relations is not None
            and manifest_relations != tuple(expected_relations)
        )
        or run.main_artifact is None
        or run.vector_artifact is None
        or stage.version_id != view.version_id
        or stage.snapshot_id != view.snapshot_id
        or stage.item_count != len(view.records)
        or main_artifact != run.main_artifact
        or run.main_artifact != run.vector_artifact
        or run.vector_artifact.version_id != view.version_id
        or run.vector_artifact.snapshot_id != view.snapshot_id
        or run.vector_artifact.item_count != len(view.records)
    ):
        raise RuntimeError(
            f"active profile for source {source_id!r} lacks a coherent published manifest"
        )
    queryable = HeavenBaseProfileVectorSink(workspace).is_queryable(
        view.version_id,
        expected=run.vector_artifact,
        expected_source_id=source_id,
        expected_column_ids=tuple(run.manifest.columns),
    )
    _assert_view_is_current(repo, view)
    if not queryable:
        raise RuntimeError(
            f"active profile for source {source_id!r} is not queryable in logical 'vec'"
        )
    return view


def search_active_profile_vectors(
    workspace: hb.HeavenBase,
    view: ActiveProfileView,
    keyword: str,
    *,
    repository: ProfileStore | None = None,
    table_names: list[str] | None = None,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Search logical `vec` with the exact pointer pinned by logical `main`.

    Args:
        workspace (hb.HeavenBase): Workspace that owns the vector backend and,
            when `repository` is omitted, the logical main backend.
        view (ActiveProfileView): Active profile view to pin before and after the
            vector query.
        keyword (str): Natural-language vector search text.
        repository (ProfileStore | None): Authoritative store that produced
            `view`. Passing a view from a custom store requires passing that same
            logical store here.
        table_names (list[str] | None): Optional relation IDs to intersect with the
            active profile scope.
        top_k (int): Maximum number of hits, clamped to the inclusive range 0-100.

    Returns:
        list[dict[str, Any]]: Version-, source-, relation-, and column-filtered hits.

    Raises:
        RuntimeError: If the active pointer changes or the view is outside the
            supported single-relation Phase-1 shape.
    """
    repo = repository if repository is not None else profile_repository(workspace)
    _assert_view_is_current(repo, view)
    limit = max(0, min(int(top_k), 100))
    if limit == 0:
        _assert_view_is_current(repo, view)
        return []
    allowed_column_ids = {record.column_id for record in view.records}
    allowed_tables = {record.relation_id for record in view.records}
    if len(allowed_tables) != 1 or not allowed_column_ids:
        raise RuntimeError("active Phase-1 profile must contain exactly one relation")
    requested_tables = (
        allowed_tables
        if table_names is None
        else {
            canonical
            for table_name in table_names
            if (canonical := _canonical_relation_id(table_name)) is not None
        }
    )
    selected_tables = sorted(requested_tables & allowed_tables)
    if not selected_tables:
        _assert_view_is_current(repo, view)
        return []
    allowed_column_names = sorted(record.column_name for record in view.records)
    query = (
        workspace.query(ColumnProfileVectorEntity)
        .where({"source_id": {"$eq": view.source_id}})
        .where({"version_id": {"$eq": view.version_id}})
        .where({"table_name": {"$in": selected_tables}})
        .where({"column_name": {"$in": allowed_column_names}})
    )
    rows = (
        query.near("profile_vec", embed(keyword), top_k=limit, metric="cosine")
        .execute()
        .rows()
    )
    _assert_view_is_current(repo, view)
    return [
        {
            "object_id": row.get("object_id"),
            "table_name": row.get("table_name"),
            "name": row.get("column_name"),
            "datatype_orig": row.get("data_type"),
            "datatype_anno": None,
            "desc": "",
            "profile_desc": row.get("profile_text"),
            "profile_version": row.get("version_id"),
            "snapshot_id": row.get("snapshot_id"),
            "score": row.get("score"),
        }
        for row in rows
        if row.get("source_id") == view.source_id
        and row.get("version_id") == view.version_id
        and _stored_column_id(row) in allowed_column_ids
    ]


def _assert_view_is_current(repo: ProfileStore, view: ActiveProfileView) -> None:
    """Reject serving work when either version or publication epoch moved."""

    expected = ActiveProfilePointer(
        view.source_id,
        view.version_id,
        view.publication_epoch,
    )
    if repo.active_pointer(view.source_id) != expected:
        raise RuntimeError(
            f"active profile pointer for source {view.source_id!r} changed while serving"
        )
