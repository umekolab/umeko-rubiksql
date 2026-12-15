"""Construct RubikSQL workspaces over HeavenBase's open backend registry.

Every per-database knowledge store carries its database identity end to end. With no
explicit backend configuration, ``financial`` means a directory named ``financial/``,
scalar storage in ``financial.db``, a HeavenBase workspace id of ``financial``, and the
Chroma database namespace ``financial``. Deployments may instead supply any registered,
capability-compatible providers under the logical aliases ``main`` and ``vec``. Call
sites go through this module so identity and deployment policy cannot drift:

* **Locators.** HeavenBase 0.1.2.x accepts only ``file://`` URIs for local backends — a
  native path raises ``ValueError``, and a Windows path raises again on the backslashes.
  :func:`location` does the conversion once, correctly, for both platforms.
* **Workspace lifecycle.** Normal readers use detached facades. Checkpoint ③ setup may
  create a durable registration, including a schema manifest, so HeavenBase's native
  ``hb dashboard`` command can reopen the workspace without RubikSQL-specific dashboard
  code. Checkpoint ② keeps using detached facades and therefore cannot replace checkpoint
  ③'s registry entry.
"""
from __future__ import annotations

import copy
import json
import os
import re
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, Literal

import heavenbase as hb
from heavenbase.utils import check_workspace_id
from heavenbase.utils.config import resolve_interpolations
from heavenbase.utils.files import path_to_file_uri

if TYPE_CHECKING:
    from heavenbase.workspace import WorkspaceSpec

from .chroma_batch import BoundedCollection, batch_chroma_backend
from .sql_batch import batch_sql_backend
from .embedding import EMBEDDING_DIM, assert_workspace_dim
from .schema import (
    ColumnEntity,
    ColumnProfileVectorEntity,
    DatabaseEntity,
    EnumValueEntity,
    ExampleEntity,
    RuleEntity,
    SynonymEntity,
    TableEntity,
)

#: The seven entity types a complete workspace carries, in registration order.
ALL_ENTITIES: tuple[type, ...] = (
    TableEntity,
    ColumnEntity,
    EnumValueEntity,
    ExampleEntity,
    SynonymEntity,
    RuleEntity,
    # Appended last so the first six keep their registration order (and the manifests of
    # workspaces registered before 08-05 differ only by this one addition). ws.register()
    # is additive-idempotent: opening an older workspace creates the new table on demand
    # without touching existing rows.
    DatabaseEntity,
)

# External-source profiling adds one versioned vector entity. The entity still targets
# the logical ``vec`` alias; no provider name appears in the schema contract.
PROFILE_ENTITIES: tuple[type, ...] = (*ALL_ENTITIES, ColumnProfileVectorEntity)

_VECTOR_READINESS_FIELDS: dict[type, tuple[str, ...]] = {
    ColumnEntity: ("desc_vec",),
    ColumnProfileVectorEntity: ("profile_vec",),
    ExampleEntity: ("question_vec",),
    SynonymEntity: ("synonym_vec",),
    EnumValueEntity: ("value_vec",),
    RuleEntity: ("title_vec", "desc_vec"),
}

CHROMA_DIR = "chroma_db"
BACKENDS_FILE_ENV = "RUBIKSQL_BACKENDS_FILE"
_ENV_INTERPOLATION = re.compile(
    r"\$\{env:([A-Za-z_][A-Za-z0-9_]*)(?:,([^,${}\s'\"]+))?\}"
)
_ENV_INTERPOLATION_HINT = re.compile(r"\$\{\s*env(?=$|[^A-Za-z0-9_])")


#: HNSW knobs :func:`sync_vector_index` writes into every collection it builds. Chroma's
#: defaults (``sync_threshold`` 1000, ``batch_size`` 100) exceeded the historical test
#: workspaces' collections (largest: 728 rows), so the graph was never written to disk and
#: every process rebuilt one from the write-ahead log instead. That rebuild is not
#: reproducible (20 rebuilds of one byte-identical workspace gave 9 distinct graphs), and it
#: cost 219 ms per collection on first access; flushing every 8 records makes the graph a
#: build-time artifact, read back in 11 ms. Sized to flush, not tuned: any value below the
#: smallest collection works, and 8 leaves at most 7 records replayed from the log.
SYNC_HNSW: dict[str, int] = {"sync_threshold": 8, "batch_size": 8}


def location(path: str | os.PathLike[str]) -> str:
    """Return ``path`` as the ``file://`` URI HeavenBase requires for a local backend.

    Delegates the encoding to ``heavenbase.utils.files.path_to_file_uri``, the exact inverse
    of the ``file_uri_to_path`` that HeavenBase's sqlite and chroma backends parse with — so
    the producing and consuming sides cannot drift. That helper demands an absolute path,
    while callers here pass repo-relative directories, so the path is absolutised first.

    Args:
        path (str | os.PathLike[str]): Native filesystem path, absolute or relative. It does
            not have to exist.

    Returns:
        str: Canonical ``file:///...`` URI. Windows drive letters and separators are
        normalised (``C:\\x\\y`` becomes ``file:///C:/x/y``) because HeavenBase rejects
        backslashes outright, and spaces are percent-encoded.

    Raises:
        ValueError: ``path`` resolves to a UNC or network location.
    """
    return path_to_file_uri(os.path.abspath(path))


def workspace_id(data_dir: str | os.PathLike[str], value: str | None = None) -> str:
    """Return the validated identity for a workspace directory.

    Args:
        data_dir: Workspace directory. Its final path component is the default id.
        value: Explicit id when the directory name is not the intended identity.

    Returns:
        A valid HeavenBase workspace id.

    Raises:
        ValueError: The explicit value or directory basename is not a valid id.
    """
    candidate = value or os.path.basename(os.path.normpath(os.fspath(data_dir)))
    return check_workspace_id(candidate)


def workspace_db_path(
    data_dir: str | os.PathLike[str],
    *,
    workspace_id_value: str | None = None,
) -> str:
    """Return the scalar SQLite path for one workspace.

    Args:
        data_dir: Workspace directory.
        workspace_id_value: Explicit workspace id. Defaults to the directory basename.

    Returns:
        Native path ``<data_dir>/<workspace_id>.db``.
    """
    ws_id = workspace_id(data_dir, workspace_id_value)
    return os.path.join(os.fspath(data_dir), f"{ws_id}.db")


def _validate_backend_mapping(backends: Mapping[str, Any]) -> dict[str, Any]:
    """Copy one complete HeavenBase backend map without interpreting providers."""
    if not isinstance(backends, Mapping):
        raise TypeError("backends must be a HeavenBase backend mapping")
    missing = [name for name in ("main", "vec") if not backends.get(name)]
    if missing:
        raise ValueError(
            "explicit backend configuration requires non-empty logical backend(s): "
            + ", ".join(missing)
            + "; explicit configuration never falls back to SQLite or Chroma"
        )
    for name in ("main", "vec"):
        leaf = backends[name]
        if not isinstance(leaf, Mapping):
            raise TypeError(f"backend {name!r} must be a mapping")
        backend_type = leaf.get("type")
        if not isinstance(backend_type, str) or not backend_type.strip():
            raise ValueError(f"backend {name!r} requires a registered HeavenBase 'type'")
        instance_name = leaf.get("name", name)
        if instance_name != name:
            raise ValueError(
                f"backend {name!r} cannot rename its logical instance to "
                f"{instance_name!r}"
            )
    effective_names: dict[str, str] = {}
    for alias, leaf in _backend_leaves(backends):
        if not isinstance(leaf, Mapping):
            raise TypeError(f"backend {alias!r} must be a mapping")
        effective = leaf.get("name", alias)
        if not isinstance(effective, str) or not effective.strip():
            raise ValueError(f"backend {alias!r} has an invalid instance name")
        if effective in {"main", "vec"} and effective != alias:
            raise ValueError(
                f"backend {alias!r} cannot shadow logical backend {effective!r}"
            )
        previous = effective_names.setdefault(effective, alias)
        if previous != alias:
            raise ValueError(
                f"backends {previous!r} and {alias!r} resolve to duplicate instance "
                f"name {effective!r}"
            )
    return copy.deepcopy(dict(backends))


def _backend_leaves(backends: Mapping[str, Any]) -> Iterable[tuple[str, Any]]:
    """Yield native backend leaves, flattening HeavenBase's optional ``aux`` group."""
    for alias, leaf in backends.items():
        if alias != "aux":
            yield str(alias), leaf
            continue
        if not isinstance(leaf, Mapping):
            raise TypeError("backend 'aux' must be a mapping of named backend leaves")
        for aux_alias, aux_leaf in leaf.items():
            yield str(aux_alias), aux_leaf


def load_backend_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a complete native HeavenBase backend map from JSON.

    The JSON root is passed directly to HeavenBase after its standard ``${env:NAME}``
    interpolation. Provider-specific validation and construction stay with the provider.
    A configured file is authoritative: malformed or partial input raises and is never
    completed with RubikSQL defaults.
    """
    config_path = os.fspath(path)
    if not config_path.strip():
        raise ValueError(f"{BACKENDS_FILE_ENV} must name a backend JSON file")
    try:
        with open(config_path, encoding="utf-8") as stream:
            raw = json.load(stream, object_pairs_hook=_unique_json_object)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"backend configuration {config_path!r} is not valid JSON"
        ) from exc
    if not isinstance(raw, Mapping):
        raise TypeError("backend configuration root must be a mapping")
    interpolations = _backend_environment_interpolations(raw)
    missing_environment = sorted(
        {
            name
            for name, has_default in interpolations
            if not has_default and name not in os.environ
        }
    )
    if missing_environment:
        raise KeyError(
            "backend configuration references unset environment variable(s): "
            + ", ".join(missing_environment)
        )
    blank_environment = sorted(
        {
            name
            for name, has_default in interpolations
            if not has_default and not os.environ[name].strip()
        }
    )
    if blank_environment:
        raise ValueError(
            "backend configuration references blank environment variable(s): "
            + ", ".join(blank_environment)
        )
    return _validate_backend_mapping(resolve_interpolations(dict(raw)))


def backend_environment_references(value: Any) -> set[str]:
    """Validate and collect canonical environment references in backend data.

    Only HeavenBase's unquoted ``${env:NAME}`` and
    ``${env:NAME,default}`` forms are accepted. Defaults must be non-empty,
    single-token values: whitespace, quotes, commas, braces, and nested
    interpolation are rejected before the native resolver sees the config.

    Args:
        value: JSON-like backend configuration data.

    Returns:
        Every referenced environment-variable name, including references with
        defaults.

    Raises:
        ValueError: An environment interpolation is malformed or appears in a
            mapping key, which HeavenBase does not interpolate.
    """
    return {name for name, _has_default in _backend_environment_interpolations(value)}


def _backend_environment_interpolations(value: Any) -> list[tuple[str, bool]]:
    """Return ``(name, has_default)`` for validated backend interpolations."""
    if isinstance(value, str):
        references: list[tuple[str, bool]] = []
        offset = 0
        while hint := _ENV_INTERPOLATION_HINT.search(value, offset):
            closing = value.find("}", hint.start() + 2)
            if closing < 0:
                raise ValueError(
                    "backend configuration contains an incomplete environment "
                    "interpolation; expected ${env:NAME} or ${env:NAME,default}"
                )
            token = value[hint.start() : closing + 1]
            match = _ENV_INTERPOLATION.fullmatch(token)
            if match is None:
                raise ValueError(
                    "backend configuration contains a non-canonical environment "
                    "interpolation; expected ${env:NAME} or ${env:NAME,default}"
                )
            references.append((match.group(1), match.group(2) is not None))
            offset = closing + 1
        return references
    if isinstance(value, Mapping):
        references = []
        for key, item in value.items():
            if isinstance(key, str) and _ENV_INTERPOLATION_HINT.search(key):
                raise ValueError(
                    "backend environment interpolation is not allowed in mapping keys"
                )
            references.extend(_backend_environment_interpolations(item))
        return references
    if isinstance(value, (list, tuple)):
        references = []
        for item in value:
            references.extend(_backend_environment_interpolations(item))
        return references
    return []


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build one JSON object while rejecting ambiguous duplicate keys."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"backend configuration repeats JSON key {key!r}")
        result[key] = value
    return result


def _resolved_backend_tag(backend: Any, identifier: str) -> Any | None:
    """Return one valid live backend tag, ignoring absent or invalid claims."""
    value = backend.tag(identifier)
    if value is None or getattr(value, "status", None) != "resolved":
        return None
    return value.value


def _assert_workspace_capabilities(ws: hb.HeavenBase) -> None:
    """Fail closed unless logical ``main`` and ``vec`` meet RubikSQL contracts."""
    try:
        main = ws.backends.get("main")
        vector = ws.backends.get("vec")
    except (KeyError, TypeError) as exc:
        raise RuntimeError(
            "workspace must expose logical 'main' and 'vec' backends"
        ) from exc

    main_roles = _resolved_backend_tag(main, "storage-roles")
    vector_roles = _resolved_backend_tag(vector, "storage-roles")
    if not isinstance(main_roles, (list, tuple, set, frozenset)) or "row" not in main_roles:
        raise RuntimeError("logical 'main' backend must support row storage")
    if not isinstance(vector_roles, (list, tuple, set, frozenset)) or "vector" not in vector_roles:
        raise RuntimeError("logical 'vec' backend must support vector storage")


def assert_profile_capabilities(ws: hb.HeavenBase) -> None:
    """Verify native version filtering and filtered ANN for profile publication.

    Capability tables alone may advertise a portable Python fallback. Profile serving
    cannot accept that fallback because it would scan a large vector set or
    apply ``version_id`` after nearest-neighbour ranking. Inspecting HeavenBase's query
    plan keeps the check provider-neutral while proving the concrete route.
    """
    _assert_workspace_capabilities(ws)
    metadata_plan = (
        ws.query(ColumnProfileVectorEntity)
        .where({"version_id": {"$eq": "__rubiksql_capability_probe__"}})
        .explain()
    )
    metadata_steps = [
        step
        for step in metadata_plan.get("steps", ())
        if step.get("node") == "filter" and step.get("field") == "version_id"
    ]
    if len(metadata_steps) != 1 or any(
        step.get("backend") != "vec"
        or step.get("handler_mode") != "native"
        or step.get("uses_scan") is True
        for step in metadata_steps
    ):
        raise RuntimeError(
            "logical 'vec' backend must execute version_id filtering natively"
        )

    near_plan = (
        ws.query(ColumnProfileVectorEntity)
        .where({"source_id": {"$eq": "__rubiksql_capability_probe__"}})
        .where({"version_id": {"$eq": "__rubiksql_capability_probe__"}})
        .where({"table_name": {"$in": ["PROBE.RELATION"]}})
        .where({"column_name": {"$in": ["probe_column"]}})
        .near(
            "profile_vec",
            [0.0] * EMBEDDING_DIM,
            top_k=1,
            metric="cosine",
        )
        .explain()
    )
    near_steps = [
        step for step in near_plan.get("steps", ()) if step.get("node") == "near"
    ]
    filter_steps = [
        step
        for step in near_plan.get("steps", ())
        if step.get("node") == "filter"
        and step.get("field")
        in {"source_id", "version_id", "table_name", "column_name"}
    ]
    if (
        len(near_steps) != 1
        or near_steps[0].get("backend") != "vec"
        or near_steps[0].get("handler_mode") != "native"
        or near_steps[0].get("near_filter_mode") != "combined_native"
        or near_steps[0].get("uses_scan") is True
        or len(filter_steps) != 4
        or any(
            step.get("backend") != "vec"
            or step.get("handler_mode") != "native"
            or step.get("uses_scan") is True
            for step in filter_steps
        )
    ):
        raise RuntimeError(
            "logical 'vec' backend must combine profile metadata filters with native "
            "nearest-neighbour search"
        )


def _assert_knowledge_retrieval_capabilities(ws: hb.HeavenBase) -> None:
    """Validate the actual HB query requirement without imposing a native route."""
    exact = getattr(ws, "_rubiksql_retrieval_exact", True)
    plan = (
        ws.query(ExampleEntity)
        .where({"db_id": {"$eq": "__rubiksql_capability_probe__"}})
        .near(
            "question_vec",
            [0.0] * EMBEDDING_DIM,
            top_k=1,
            metric="cosine",
            exact=exact,
        )
        .explain()
    )
    near_steps = [step for step in plan.get("steps", ()) if step.get("node") == "near"]
    if len(near_steps) != 1 or (exact and near_steps[0].get("exact_guaranteed") is not True):
        raise RuntimeError("HB cannot satisfy the requested knowledge retrieval exactness")


def _probe_explicit_backend_reads(
    ws: hb.HeavenBase,
    entities: tuple[type, ...],
) -> None:
    """Read every registered row and vector artifact before serving."""
    try:
        for entity in entities:
            (
                ws.query(entity)
                .where({"object_id": {"$eq": "__rubiksql_readiness_probe__"}})
                .select("object_id")
                .execute()
                .rows()
            )
        for entity, fields in _VECTOR_READINESS_FIELDS.items():
            if entity not in entities:
                continue
            for field in fields:
                query = ws.query(entity)
                if entity is ColumnProfileVectorEntity:
                    query = (
                        query.where(
                            {"source_id": {"$eq": "__rubiksql_readiness_probe__"}}
                        )
                        .where(
                            {"version_id": {"$eq": "__rubiksql_readiness_probe__"}}
                        )
                        .where({"table_name": {"$in": ["PROBE.RELATION"]}})
                        .where({"column_name": {"$in": ["probe_column"]}})
                    )
                else:
                    query = query.where(
                        {"db_id": {"$eq": "__rubiksql_readiness_probe__"}}
                    )
                (
                    query.near(
                        field,
                        [0.0] * EMBEDDING_DIM,
                        top_k=1,
                        metric="cosine",
                        exact=False if entity is ColumnProfileVectorEntity else getattr(ws, "_rubiksql_retrieval_exact", True),
                    )
                    .execute()
                    .rows()
                )
    except Exception:
        raise RuntimeError(
            "explicit logical main/vec backend read probe failed"
        ) from None
    for name in ("main", "vec"):
        availability = _resolved_backend_tag(ws.backends.get(name), "backend-availability")
        if availability == "unavailable":
            raise RuntimeError(f"explicit logical {name!r} backend is unavailable")


def backend_config(
    data_dir: str | os.PathLike[str],
    *,
    workspace_id_value: str | None = None,
    backends: Mapping[str, Any] | None = None,
    pragmas: list[str] | None = None,
    pool: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the ``backends`` mapping for the workspace rooted at ``data_dir``.

    Args:
        data_dir: Local workspace directory used by the zero-configuration defaults.
        workspace_id_value: Explicit workspace id. Defaults to the directory basename.
        backends: Complete native HeavenBase backend mapping. It must explicitly
            declare ``main`` and ``vec``; provider leaf fields are not interpreted here.
            ``None`` selects the persistent SQLite + Chroma local defaults.
        pragmas: sqlite pragmas to apply per engine. HeavenBase REPLACES its provider
            defaults with this list. Valid only for the implicit default mapping.
        pool: SQLAlchemy pool options, e.g. ``{"connect_args": {"timeout": 60}}``.
            Valid only for the implicit default mapping.

    Returns:
        A mapping with the provider-neutral ``main`` and ``vec`` backend aliases.

    Raises:
        ValueError: Explicit configuration is incomplete or local-only options are
            mixed into it.
    """
    if backends is not None:
        if pragmas is not None or pool is not None:
            raise ValueError(
                "pragmas and pool are zero-configuration SQLite options; put all "
                "provider settings inside the explicit backend mapping"
            )
        return _validate_backend_mapping(backends)

    main_backend: dict[str, Any] = {
        "type": "sqlite",
        "database": location(
            workspace_db_path(data_dir, workspace_id_value=workspace_id_value)
        ),
    }
    if pool:
        main_backend["pool"] = dict(pool)
    if pragmas:
        main_backend["pragmas"] = list(pragmas)
    vec_backend = {
        "type": "chroma",
        "path": location(os.path.join(data_dir, CHROMA_DIR)),
    }
    return {
        "main": main_backend,
        "vec": vec_backend,
    }


def _registry_manifest(
    ws: hb.HeavenBase,
    *,
    persist_backend_config: bool = True,
) -> dict[str, Any]:
    """Return a manifest that native HeavenBase processes can replay.

    RubikSQL opens operational workspaces from the Python Entity classes, which retain
    their computes. A plain ``hb dashboard`` process has not registered application
    callables (and does not register optional HeavenBase utility computes either), so
    replaying their qualified references would fail before the workspace could be browsed.
    The dashboard only needs the field and storage contracts; remove compute hooks from the
    durable manifest. This does not alter the operational Entity classes or stored rows.

    Args:
        ws: Fully registered RubikSQL workspace.
        persist_backend_config: Preserve replayable backend construction. ``False``
            records only provider identifiers, so credentials cannot enter the
            durable registry; a reopening process must supply live/replacement
            backends from deployment configuration.

    Returns:
        Replayable workspace manifest for HeavenBase's native registry.
    """
    manifest = ws.to_manifest()
    for entity in manifest.get("entities", []):
        for field in entity.get("fields", {}).values():
            for key in ("computes", "query_computes"):
                field.pop(key, None)
    if not persist_backend_config:
        config = manifest.get("construction", {}).get("config", {})
        identifiers = {
            str(name): str(backend.get("type"))
            for name, backend in config.items()
            if isinstance(backend, Mapping) and backend.get("type")
        }
        manifest["construction"] = {
            "kind": "runtime",
            "identifiers": identifiers,
        }
    return manifest


def open_workspace(
    data_dir: str | os.PathLike[str],
    *,
    entities: Iterable[type] = ALL_ENTITIES,
    workspace_id_value: str | None = None,
    context: hb.Context | None = None,
    backends: Mapping[str, Any] | None = None,
    retrieval_exact: bool = True,
    retrieval_version: str | None = None,
    retrieval_version_file: str | os.PathLike[str] | None = None,
    pragmas: list[str] | None = None,
    pool: Mapping[str, Any] | None = None,
    toolkit: bool = False,
) -> hb.HeavenBase:
    """Open (or create) the workspace rooted at ``data_dir`` with ``entities`` registered.

    Args:
        data_dir: Workspace identity directory. It is not created.
        entities: Entity classes to register. Defaults to :data:`ALL_ENTITIES`; pass a
            narrower tuple when only one table is touched.
        workspace_id_value: Explicit HeavenBase workspace id. Defaults to the directory
            basename. Local storage uses the same id for its SQLite filename and Chroma
            database namespace.
        context: HeavenBase machine context. Defaults to the process context.
        backends: Complete native backend mapping. ``None`` is the only path that
            selects persistent SQLite + Chroma defaults.
        retrieval_exact: Require exhaustive HB retrieval. Defaults to True regardless
            of backend selection; False permits the provider's approximate route.
        retrieval_version: Explicit immutable knowledge-generation token for HB
            candidate reuse. None keeps live reads. External knowledge writes
            require a new token or ws.refresh(); this is not a historical read.
        retrieval_version_file: Managed publication marker checked before/after
            guarded reads. Mutually exclusive with retrieval_version. Requires a
            fresh worker launched by rubiksql-hb-watch for each ready generation;
            an old process cannot adopt a new token by refreshing its workspace.
        pragmas: See :func:`backend_config`.
        pool: See :func:`backend_config`.
        toolkit: Enable the ``toolkit`` extension. Required by, and only by, the workspace
            that calls ``to_mcp()`` — a detached workspace comes up with ``capsule`` and
            ``prompt`` enabled but not ``toolkit``, and ``to_mcp()`` then fails with
            ``Registry contribution toolkit_function:workspace_toolkit is unavailable``.
    Returns:
        A detached :class:`heavenbase.HeavenBase` with ``entities`` registered.

    Raises:
        ValueError: Backend configuration or the exact requirement is invalid.
        RuntimeError: A backend lacks a required capability, or stored default
            vectors disagree with ``EMBEDDING_DIM``.
    """
    explicit_backends = backends is not None
    if not explicit_backends:
        # Width mismatch = confident nonsense; see assert_workspace_dim's docstring.
        assert_workspace_dim(data_dir)
    if not isinstance(retrieval_exact, bool):
        raise ValueError("retrieval_exact must be a boolean")
    if retrieval_version is not None and (not isinstance(retrieval_version, str) or not retrieval_version.strip()):
        raise ValueError("retrieval_version must be a non-empty string or None")
    if retrieval_version is not None and retrieval_version_file is not None:
        raise ValueError("retrieval_version and retrieval_version_file are mutually exclusive")
    from .knowledge_generation import KnowledgeGeneration

    generation = None if retrieval_version_file is None else KnowledgeGeneration(retrieval_version_file)
    if generation is not None:
        generation.bind_reader()  # Pin before constructing any provider clients.
    ws_id = workspace_id(data_dir, workspace_id_value)
    ws = hb.HeavenBase(
        ws_id,
        context=context,
        backends=backend_config(
            data_dir,
            workspace_id_value=ws_id,
            backends=backends,
            pragmas=pragmas,
            pool=pool,
        ),
        detached=True,
    )
    try:
        batch_sql_backend(ws.backends.get("main"))
        batch_chroma_backend(ws.backends.get("vec"))
        ws._rubiksql_retrieval_exact = retrieval_exact
        ws._rubiksql_retrieval_version = retrieval_version
        ws._rubiksql_knowledge_generation = generation
        if toolkit:
            ws.enable_extension("toolkit")
        selected_entities = tuple(entities)
        for ent in selected_entities:
            ws.register(ent)
        _assert_workspace_capabilities(ws)
        if ExampleEntity in selected_entities:
            _assert_knowledge_retrieval_capabilities(ws)
        if ColumnProfileVectorEntity in selected_entities:
            assert_profile_capabilities(ws)
        if explicit_backends:
            _probe_explicit_backend_reads(ws, selected_entities)
        return ws
    except Exception:
        try:
            ws.release()
        except Exception:
            pass
        raise


def register_workspace(
    data_dir: str | os.PathLike[str],
    *,
    workspace_id_value: str | None = None,
    entities: Iterable[type] = ALL_ENTITIES,
    context: hb.Context | None = None,
    backends: Mapping[str, Any] | None = None,
    retrieval_exact: bool = True,
    pragmas: list[str] | None = None,
    pool: Mapping[str, Any] | None = None,
) -> WorkspaceSpec:
    """Persist one workspace for discovery by HeavenBase's native dashboard.

    Operational RubikSQL readers stay detached. This function snapshots their schema and
    backend construction into ``WorkspaceSpec`` without leaving a live workspace in the
    process registry, which is important on Windows where 11 retained Chroma clients keep
    HNSW files locked.

    Args:
        data_dir: Per-database workspace identity directory. It must already exist when
            local storage is selected.
        workspace_id_value: Explicit id. Defaults to the directory basename.
        entities: Entity classes to expose in the dashboard.
        context: HeavenBase machine context. Defaults to the process context.
        backends: Complete native backend mapping, or ``None`` for persistent
            SQLite + Chroma defaults.
        retrieval_exact: Exhaustive requirement; see :func:`open_workspace`.
        pragmas: See :func:`backend_config`.
        pool: See :func:`backend_config`.

    Returns:
        The durable :class:`heavenbase.workspace.WorkspaceSpec`.

    Raises:
        ValueError: Backend configuration or the exact requirement is invalid.
    """
    from heavenbase.workspace import WorkspaceSpec

    ws = open_workspace(
        data_dir,
        entities=entities,
        workspace_id_value=workspace_id_value,
        context=context,
        backends=backends,
        retrieval_exact=retrieval_exact,
        pragmas=pragmas,
        pool=pool,
        toolkit=True,
    )
    return WorkspaceSpec.register(
        ws.id,
        manifest=_registry_manifest(
            ws,
            persist_backend_config=backends is None,
        ),
        context=ws.context,
    )


def sync_vector_index(
    data_dir: str | os.PathLike[str],
    *,
    workspace_id_value: str | None = None,
    force: bool = False,
) -> list[tuple[str, int]]:
    """Rewrite ``data_dir``'s Chroma collections so their HNSW graph is stored on disk.

    Reads each collection's vectors back out and re-adds them under :data:`SYNC_HNSW`, which
    is small enough that Chroma's writer flushes. Purely local: no embedding is recomputed
    and no API is called, so this is safe to run on a workspace built hours ago. Chroma keeps
    a collection's stored configuration across ``get_or_create_collection``, so later writes
    through HeavenBase — which only ever passes ``metadata={"hnsw:space": ...}`` — keep
    flushing too.

    Idempotent: a collection already at or below :data:`SYNC_HNSW`'s ``sync_threshold`` is
    left untouched unless ``force`` is set. Chroma drops a deleted collection's row from its
    ``segments`` table but leaves the segment's directory of ``.bin`` files behind, so the
    replaced (all-zero) index directories are swept afterwards — otherwise every rewrite adds
    another 424 KB of dead weight per collection to a workspace that gets packaged and shipped.
    Windows may keep an obsolete HNSW file memory-mapped until the Chroma client exits; that
    specific sharing violation defers only the space-saving sweep and is retried on the next
    sync. The replacement collection is already committed and remains authoritative.

    Args:
        data_dir: Workspace directory, i.e. the parent of ``chroma_db/``.
        workspace_id_value: Explicit Chroma database namespace. Defaults to the workspace
            directory basename.
        force: Rebuild every collection even when its configuration already flushes. Use it
            to repair a workspace whose stored graph is suspect.

    Returns:
        list[tuple[str, int]]: ``(collection_name, rows_rewritten)`` for each collection this
        call rebuilt, in name order. Empty when everything was already synced.

    Raises:
        FileNotFoundError: ``data_dir`` holds no Chroma store to sync.
        RuntimeError: A rebuilt collection came back with a different row count than it went
            in with, i.e. vectors were lost in the rewrite.
    """
    import chromadb

    path = os.path.join(data_dir, CHROMA_DIR)
    if not os.path.exists(os.path.join(path, "chroma.sqlite3")):
        raise FileNotFoundError(
            f"no Chroma store at {path} — initialize the configured workspace with rubiksql-hb-setup first")
    client = chromadb.PersistentClient(
        path=path,
        database=workspace_id(data_dir, workspace_id_value),
    )
    rebuilt: list[tuple[str, int]] = []
    for name in sorted(c.name for c in client.list_collections()):
        old = BoundedCollection(client.get_collection(name), lambda: client)
        hnsw = (old.configuration_json or {}).get("hnsw") or {}
        if not force and hnsw.get("sync_threshold", 1 << 30) <= SYNC_HNSW["sync_threshold"]:
            continue
        data = old.get(include=["embeddings", "metadatas", "documents"])
        ids = list(data["ids"])
        client.delete_collection(name)
        fresh = BoundedCollection(
            client.create_collection(
                name=name,
                configuration={"hnsw": {"space": hnsw.get("space", "cosine"), **SYNC_HNSW}},
            ),
            lambda: client,
        )
        if ids:
            fresh.add(
                ids=ids,
                embeddings=[[float(x) for x in vec] for vec in data["embeddings"]],
                metadatas=[meta or {"_hb": True} for meta in data["metadatas"]],
                documents=[doc if doc is not None else "" for doc in data["documents"]],
            )
        rewritten_count = fresh.count()
        if rewritten_count != len(ids):
            raise RuntimeError(
                f"{name} in {path} came back with {rewritten_count} of {len(ids)} vectors after "
                f"the rewrite — the collection is now incomplete and every lookup against it "
                f"would silently return the wrong neighbours. Rebuild this workspace.")
        rebuilt.append((name, len(ids)))
    # Sweep on no-op calls too: a Windows process may have deferred an obsolete
    # segment while its predecessor still held data_level0.bin open.
    _sweep_orphan_segments(path)
    return rebuilt


def _sweep_orphan_segments(chroma_path: str) -> list[str]:
    """Delete index directories Chroma no longer lists as segments.

    Chroma can keep a deleted collection's HNSW files memory-mapped on Windows.
    ``WinError 32`` and ``33`` therefore mean only that an already-orphaned
    directory cannot be reclaimed until the client process exits. Those two
    sharing violations are reported and deferred; every other filesystem error
    remains fatal.

    Args:
        chroma_path: The ``chroma_db/`` directory to sweep.

    Returns:
        Paths whose deletion was deferred because Windows still held an HNSW
        file open. Empty when every orphan was removed.
    """
    import sqlite3

    from heavenbase.utils import delete_path

    conn = sqlite3.connect(os.path.join(chroma_path, "chroma.sqlite3"))
    try:
        live = {row[0] for row in conn.execute("SELECT id FROM segments")}
    finally:
        conn.close()
    deferred = []
    for name in os.listdir(chroma_path):
        entry = os.path.join(chroma_path, name)
        if os.path.isdir(entry) and name not in live:
            try:
                delete_path(entry)
            except OSError as exc:
                if getattr(exc, "winerror", None) not in {32, 33}:
                    raise
                deferred.append(entry)
    if deferred:
        print(
            f"    HNSW cleanup deferred for {len(deferred)} obsolete segment(s): "
            "Windows still has data_level0.bin open; retrieval uses the replacement "
            "segments and the next process will retry cleanup.",
            flush=True,
        )
    return deferred
