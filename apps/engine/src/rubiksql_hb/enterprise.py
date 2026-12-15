"""Fail-closed enterprise bootstrap and serving-readiness commands."""

from __future__ import annotations

__all__ = [
    "assert_resolved_runtime_identity_readiness",
    "assert_runtime_identity_readiness",
    "bootstrap",
    "main",
    "preflight",
]

import argparse
import json
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import heavenbase as hb
import sqlalchemy as sa
from sqlalchemy import event
from sqlalchemy.engine import Engine

from .profile_job import ProfileRepository
from .profile_runtime import (
    assert_profile_control_capabilities,
    close_profile_repository,
    profile_repository,
)
from .redaction import (
    contains_secret_assignment,
    isolated_process_output as _isolated_process_output,
    public_error_envelope,
)
from .source import SourceRegistry, SourceSpec
from .workspace import (
    PROFILE_ENTITIES,
    assert_profile_capabilities,
    load_backend_config,
    open_workspace,
    workspace_id,
)


_REQUIRED_PATHS = (
    "RUBIKSQL_BACKENDS_FILE",
    "RUBIKSQL_SOURCE_REGISTRY",
    "RUBIKSQL_DATA_DIR",
)
_REQUIRED_VALUES = (
    "RUBIKSQL_WORKSPACE_ID",
    "RUBIKSQL_KB_REVISION",
)
_PROVIDER_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,127}$")
_POSTGRES_IDENTIFIER_MAX_BYTES = 63


@dataclass(frozen=True, slots=True)
class _EnterpriseConfig:
    data_dir: Path
    workspace_id: str
    knowledge_revision: str
    postgres_schema: str | None
    backend_path: Path
    source_registry_path: Path
    backends: Mapping[str, Any] = field(repr=False)
    sources: SourceRegistry = field(repr=False)


class _JsonArgumentParser(argparse.ArgumentParser):
    """Convert command-line usage errors into the common JSON error boundary."""

    def error(self, _message: str) -> None:
        raise ValueError("invalid enterprise command arguments") from None


def _required_text(environ: Mapping[str, str], name: str) -> str:
    value = environ.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be explicitly configured and non-empty")
    return value.strip()


def _absolute_path(environ: Mapping[str, str], name: str) -> Path:
    value = _required_text(environ, name)
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"{name} must be an absolute path")
    return path


def _load_config(environ: Mapping[str, str]) -> _EnterpriseConfig:
    paths = {name: _absolute_path(environ, name) for name in _REQUIRED_PATHS}
    values = {name: _required_text(environ, name) for name in _REQUIRED_VALUES}
    revision = values["RUBIKSQL_KB_REVISION"]
    if len(revision) > 128 or any(char in revision for char in ("\x00", "\r", "\n")):
        raise ValueError(
            "RUBIKSQL_KB_REVISION must be a single-line identifier of at most "
            "128 characters"
        )
    data_dir = paths["RUBIKSQL_DATA_DIR"]
    validated_workspace_id = workspace_id(
        data_dir,
        values["RUBIKSQL_WORKSPACE_ID"],
    )
    backend_path = paths["RUBIKSQL_BACKENDS_FILE"]
    source_registry_path = paths["RUBIKSQL_SOURCE_REGISTRY"]
    backends = load_backend_config(backend_path)
    postgres_schema = (
        _postgres_schema_name(_required_text(environ, "RUBIKSQL_PG_SCHEMA"))
        if backends["main"]["type"] == "postgres"
        else None
    )
    _assert_postgres_workspace_database(backends, validated_workspace_id)
    return _EnterpriseConfig(
        data_dir=data_dir,
        workspace_id=validated_workspace_id,
        knowledge_revision=revision,
        postgres_schema=postgres_schema,
        backend_path=backend_path,
        source_registry_path=source_registry_path,
        backends=backends,
        sources=SourceRegistry.load(source_registry_path),
    )


def _normalized_path(value: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(value)))


def _source_registry_snapshot(
    registry: SourceRegistry,
) -> tuple[tuple[str, SourceSpec], ...]:
    """Return one deterministic registry value snapshot for strict comparison."""
    return tuple(
        (source_id, registry[source_id])
        for source_id in sorted(registry)
    )


def _postgres_workspace_database(workspace_id_value: str) -> str:
    """Return HeavenBase's physical PostgreSQL database for one workspace."""
    database_name = workspace_id_value.replace("-", "_")
    if len(database_name.encode("utf-8")) > _POSTGRES_IDENTIFIER_MAX_BYTES:
        raise ValueError(
            "RUBIKSQL_WORKSPACE_ID exceeds PostgreSQL's database identifier limit"
        )
    return database_name


def _assert_postgres_workspace_database(
    backends: Mapping[str, Any],
    workspace_id_value: str,
) -> None:
    """Reject a PostgreSQL route that disagrees with HeavenBase workspace scoping.

    HeavenBase's PostgreSQL adapter owns a database namespace per workspace and
    therefore selects the normalized workspace id even when a different database
    is present in provider configuration. Requiring both values to agree makes the
    physical route explicit and prevents a delayed connection to a nonexistent or
    unintended database.
    """
    main = backends.get("main")
    if not isinstance(main, Mapping) or main.get("type") != "postgres":
        return
    configured_database = main.get("database")
    if not isinstance(configured_database, str) or not configured_database.strip():
        raise ValueError(
            "logical main PostgreSQL database must be explicitly configured"
        )
    if configured_database != configured_database.strip():
        raise ValueError(
            "logical main PostgreSQL database cannot contain outer whitespace"
        )
    expected_database = _postgres_workspace_database(workspace_id_value)
    if configured_database != expected_database:
        raise ValueError(
            "logical main PostgreSQL database must equal the normalized "
            "RUBIKSQL_WORKSPACE_ID"
        )


def _assert_enterprise_workspace_backends(
    workspace: Any,
    backends: Mapping[str, Any],
) -> None:
    """Verify live providers match the caller's resolved configuration."""
    live_backends = getattr(workspace, "backends", None)
    get_backend = getattr(live_backends, "get", None)
    if not callable(get_backend):
        raise RuntimeError("enterprise workspace omitted live backend metadata")
    for alias in ("main", "vec"):
        expected_type = backends[alias]["type"]
        try:
            backend = get_backend(alias)
        except KeyError:
            backend = None
        provider = str(getattr(backend, "type", ""))
        if backend is None or provider != expected_type:
            raise RuntimeError(
                "enterprise production workspace requires logical "
                f"{alias!r} to resolve to {expected_type!r}"
            )


def _run_server_readiness(config: _EnterpriseConfig) -> Any:
    from . import server

    if (
        _normalized_path(server._DATA_DIR) != _normalized_path(config.data_dir)
        or server._WORKSPACE_ID != config.workspace_id
        or _normalized_path(server._SOURCE_REGISTRY_FILE)
        != _normalized_path(config.source_registry_path)
    ):
        raise RuntimeError(
            "RubikSQL server runtime was initialized with a different enterprise config"
        )
    if _source_registry_snapshot(server._SOURCE_REGISTRY) != _source_registry_snapshot(
        config.sources
    ):
        raise RuntimeError(
            "RubikSQL server runtime was initialized with a different source registry"
        )
    server._mcp_toolkit(backends=config.backends)
    workspace = server._workspace()
    _assert_enterprise_workspace_backends(workspace, config.backends)
    return workspace


def _backend_summaries(workspace: Any) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for alias in ("main", "vec"):
        backend = workspace.backends.get(alias)
        provider = str(getattr(backend, "type", ""))
        if backend is None or _PROVIDER_ID.fullmatch(provider) is None:
            raise RuntimeError(f"enterprise workspace has invalid logical {alias!r}")
        result[alias] = {"provider": provider, "status": "ready"}
    return result


def _assert_health_roles(workspace: Any) -> None:
    health = workspace.health()
    if not isinstance(health, Mapping):
        raise RuntimeError("enterprise workspace returned invalid health metadata")
    entries = health.get("backends")
    if not isinstance(entries, list):
        raise RuntimeError("enterprise workspace health omitted backend metadata")
    names = {
        str(entry.get("name"))
        for entry in entries
        if isinstance(entry, Mapping) and entry.get("name")
    }
    if not {"main", "vec"}.issubset(names):
        raise RuntimeError("enterprise workspace health omitted logical main/vec")


def _source_summaries(
    config: _EnterpriseConfig,
    repository: ProfileRepository | None,
    *,
    require_active: bool,
) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    for source_id in sorted(config.sources):
        spec = config.sources[source_id]
        active_version: str | None = None
        publication_epoch: int | None = None
        if spec.profile:
            if repository is None:
                raise RuntimeError("exact-profile source lacks a profile repository")
            pointer = repository.active_pointer(source_id)
            active_version = pointer.version_id
            publication_epoch = pointer.publication_epoch
            if require_active and active_version is None:
                raise RuntimeError("required exact-profile publication is not active")
        summaries.append(
            {
                "active_version": active_version,
                "profile_policy": spec.profile_policy,
                "provider": spec.provider,
                "publication_epoch": publication_epoch,
                "source_id": source_id,
            }
        )
    return summaries


def _safe_summary(
    config: _EnterpriseConfig,
    workspace: Any,
    *,
    status: str,
    repository: ProfileRepository | None,
    require_active: bool,
) -> dict[str, object]:
    _assert_enterprise_workspace_backends(workspace, config.backends)
    _assert_health_roles(workspace)
    return {
        "backends": _backend_summaries(workspace),
        "sources": _source_summaries(
            config,
            repository,
            require_active=require_active,
        ),
        "status": status,
        "workspace": {
            "id": config.workspace_id,
            "knowledge_revision": "configured",
        },
    }


def _resolved_runtime_username(backends: Mapping[str, Any]) -> str:
    main_config = backends.get("main")
    if not isinstance(main_config, Mapping):
        raise RuntimeError("logical main has no resolved backend configuration")
    username = main_config.get("username")
    if not isinstance(username, str):
        raise RuntimeError("PostgreSQL runtime username is not explicitly configured")
    role_name = _runtime_role_name(username)
    if role_name != username:
        raise ValueError("PostgreSQL runtime username cannot contain outer whitespace")
    return role_name


def _runtime_identity_value(
    engine: Engine,
    row: Mapping[str, object],
    key: str,
    *,
    field_name: str,
    validator: Callable[[str], str],
) -> str:
    value = row.get(key)
    if not isinstance(value, str):
        raise RuntimeError(f"PostgreSQL runtime omitted {field_name}")
    normalized = validator(value)
    if normalized != value:
        raise RuntimeError(f"PostgreSQL runtime returned invalid {field_name}")
    _validate_identifier_length(engine, normalized)
    return normalized


def _verify_postgres_runtime_identity(
    workspace: Any,
    *,
    backends: Mapping[str, Any],
    postgres_schema: str,
) -> None:
    _assert_enterprise_workspace_backends(workspace, backends)
    expected_role = _resolved_runtime_username(backends)
    engine = assert_profile_control_capabilities(workspace)
    if engine.dialect.name != "postgresql":
        raise RuntimeError(
            "PostgreSQL runtime verification requires a PostgreSQL transaction engine"
        )
    _validate_identifier_length(engine, expected_role)
    with engine.connect() as connection:
        row = connection.execute(
            sa.text(
                "SELECT session_user::text AS session_role, "
                "current_user::text AS current_role, "
                "current_schema()::text AS schema_name, "
                "roles.rolcanlogin AS can_login, "
                "roles.rolinherit AS can_inherit, "
                "roles.rolsuper AS is_superuser, "
                "roles.rolcreatedb AS can_create_database, "
                "roles.rolcreaterole AS can_create_role, "
                "roles.rolreplication AS can_replicate, "
                "roles.rolbypassrls AS can_bypass_rls, "
                "NOT EXISTS ("
                "SELECT 1 FROM pg_catalog.pg_auth_members AS memberships "
                "WHERE (memberships.member = roles.oid "
                "OR memberships.roleid = roles.oid)"
                ") AS has_no_memberships, "
                "EXISTS ("
                "SELECT 1 FROM pg_catalog.pg_database AS db "
                "WHERE db.datname = current_database() "
                "AND db.datdba <> roles.oid"
                ") AS is_not_database_owner, "
                "has_schema_privilege(current_user::text, "
                "current_schema()::text, 'USAGE') AS can_use, "
                "has_schema_privilege(current_user::text, "
                "current_schema()::text, 'CREATE') AS can_create, "
                "has_schema_privilege(current_user::text, 'public', 'CREATE') "
                "AS can_create_public, "
                "has_database_privilege(current_user::text, "
                "current_database()::text, 'CONNECT') AS can_connect, "
                "has_database_privilege(current_user::text, "
                "current_database()::text, 'CREATE') AS can_create_in_database, "
                "has_database_privilege(current_user::text, "
                "current_database()::text, 'TEMPORARY') AS can_create_temporary "
                "FROM pg_catalog.pg_roles AS roles "
                "WHERE roles.rolname = current_user"
            )
        ).mappings().one_or_none()
    if row is None:
        raise RuntimeError("PostgreSQL runtime identity is not an existing role")
    session_role = _runtime_identity_value(
        engine,
        row,
        "session_role",
        field_name="session role",
        validator=_runtime_role_name,
    )
    current_role = _runtime_identity_value(
        engine,
        row,
        "current_role",
        field_name="current role",
        validator=_runtime_role_name,
    )
    current_schema = _runtime_identity_value(
        engine,
        row,
        "schema_name",
        field_name="current schema",
        validator=_postgres_schema_name,
    )
    if session_role != current_role or current_role != expected_role:
        raise RuntimeError(
            "PostgreSQL runtime identity does not match the configured login role"
        )
    if current_schema != postgres_schema:
        raise RuntimeError(
            "PostgreSQL runtime schema does not match the configured enterprise schema"
        )
    _assert_runtime_role_row(row)
    if (
        row["can_use"] is not True
        or row["can_create"] is not False
        or row["can_create_public"] is not False
        or row["can_connect"] is not True
        or row["can_create_in_database"] is not False
        or row["can_create_temporary"] is not False
    ):
        raise RuntimeError("PostgreSQL runtime schema ACL is not least privilege")


def assert_resolved_runtime_identity_readiness(
    *,
    backends: Mapping[str, Any],
    data_dir: str | os.PathLike[str],
    workspace_id_value: str,
    postgres_schema: str | None = None,
    context: hb.Context | None = None,
) -> None:
    """Verify one already-resolved backend map without reloading configuration.

    This is the race-free gate for callers that will reuse `backends` to open the
    application workspace. It opens a zero-entity workspace, verifies the live
    providers against that configuration, and always releases it. When logical
    `main` is PostgreSQL, it also verifies the runtime identity and privileges.

    Args:
        backends (Mapping[str, Any]): Resolved native HeavenBase backend mapping
            that the caller will reuse for subsequent application access.
        data_dir (str | os.PathLike[str]): Explicit absolute workspace identity
            directory.
        workspace_id_value (str): Explicit validated workspace identifier.
        postgres_schema (str | None): Expected dedicated application schema,
            required only when logical `main` is PostgreSQL.
        context (hb.Context | None): Caller-owned provider context. Omission keeps
            the ordinary process context; this check releases only its facade.

    Returns:
        None.

    Raises:
        TypeError: An input has the wrong type.
        ValueError: A path, workspace identifier, or schema is invalid.
        RuntimeError: Backend resolution, identity, or
            privilege verification fails.
    """

    if not isinstance(backends, Mapping):
        raise TypeError("backends must be a resolved mapping")
    try:
        selected_data_dir = Path(os.fspath(data_dir))
    except TypeError:
        raise TypeError("data_dir must be a filesystem path") from None
    if not selected_data_dir.is_absolute():
        raise ValueError("data_dir must be an absolute path")
    if not isinstance(workspace_id_value, str) or not workspace_id_value.strip():
        raise ValueError("workspace_id_value must be an explicit non-empty string")
    if workspace_id_value != workspace_id_value.strip():
        raise ValueError("workspace_id_value cannot contain outer whitespace")
    selected_workspace_id = workspace_id(selected_data_dir, workspace_id_value)
    _assert_postgres_workspace_database(backends, selected_workspace_id)
    selected_schema = None
    if backends["main"]["type"] == "postgres":
        if postgres_schema is None:
            raise ValueError("RUBIKSQL_PG_SCHEMA must be explicitly configured")
        selected_schema = _postgres_schema_name(postgres_schema)
    workspace = open_workspace(
        selected_data_dir,
        entities=(),
        workspace_id_value=selected_workspace_id,
        backends=backends,
        retrieval_exact=True,
        context=context,
    )
    try:
        _assert_enterprise_workspace_backends(workspace, backends)
        if selected_schema is not None:
            _verify_postgres_runtime_identity(
                workspace,
                backends=backends,
                postgres_schema=selected_schema,
            )
    finally:
        workspace.release()


def assert_runtime_identity_readiness() -> None:
    """Verify the configured serving identity before any application data access.

    A minimal zero-entity workspace resolves the configured provider adapters but
    cannot register application tables or vector collections. Live providers must
    match the resolved configuration. For PostgreSQL `main`, a read-only identity
    probe requires the authenticated session and current roles to equal the
    resolved backend username, rejects elevated role attributes, requires the
    current schema to equal `RUBIKSQL_PG_SCHEMA`, rejects both incoming and
    outgoing role memberships, and proves `USAGE` without `CREATE` on that
    schema.

    Args:
        None.

    Returns:
        None.

    Raises:
        ValueError: Required enterprise configuration or an identity is invalid.
        RuntimeError: Backend resolution, identity, or schema ACL verification fails.
    """

    config = _load_config(os.environ)
    assert_resolved_runtime_identity_readiness(
        backends=config.backends,
        data_dir=config.data_dir,
        workspace_id_value=config.workspace_id,
        postgres_schema=config.postgres_schema,
    )


def preflight() -> dict[str, object]:
    """Run the same backend, source, and profile readiness gates as the server.

    Logical `main` and `vec` select providers independently. Live providers must
    match the resolved configuration and satisfy the requested capabilities.
    The result contains only fixed status fields and credential-safe identifiers.
    Connection strings, configuration paths, secrets, health payloads, and provider
    exception messages are never returned.

    Args:
        None.

    Returns:
        dict[str, object]: Redacted readiness result for the workspace, logical
            backends, and configured source-profile publications.

    Raises:
        ValueError: Required enterprise configuration is missing or invalid.
        RuntimeError: A backend, source, profile, or server readiness contract fails.
    """

    config = _load_config(os.environ)
    assert_resolved_runtime_identity_readiness(
        backends=config.backends,
        data_dir=config.data_dir,
        workspace_id_value=config.workspace_id,
        postgres_schema=config.postgres_schema,
    )
    workspace = _run_server_readiness(config)
    repository = (
        profile_repository(workspace)
        if any(config.sources[source_id].profile for source_id in config.sources)
        else None
    )
    return _safe_summary(
        config,
        workspace,
        status="ready",
        repository=repository,
        require_active=True,
    )


def _safe_identifier(value: str, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} cannot be empty")
    if any(char in normalized for char in ("\x00", "\r", "\n")):
        raise ValueError(f"{field_name} cannot contain control characters")
    if "://" in normalized or contains_secret_assignment(normalized):
        raise ValueError(f"{field_name} must be a credential-free SQL identifier")
    return normalized


def _postgres_schema_name(value: str) -> str:
    schema_name = _safe_identifier(value, field_name="postgres_schema")
    folded = schema_name.casefold()
    if folded in {"public", "pg_catalog", "information_schema"} or folded.startswith(
        "pg_"
    ):
        raise ValueError("postgres_schema cannot target a shared or system schema")
    return schema_name


def _runtime_role_name(value: str) -> str:
    role_name = _safe_identifier(value, field_name="runtime_role")
    folded = role_name.casefold()
    if folded == "public" or folded.startswith("pg_"):
        raise ValueError("runtime_role cannot target PUBLIC or a PostgreSQL system role")
    return role_name


def _quote(engine: Engine, identifier: str) -> str:
    _validate_identifier_length(engine, identifier)
    return engine.dialect.identifier_preparer.quote_identifier(identifier)


def _validate_identifier_length(engine: Engine, identifier: str) -> None:
    limit = getattr(engine.dialect, "max_identifier_length", None)
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise RuntimeError("database dialect has no valid identifier length limit")
    if len(identifier.encode("utf-8")) > limit:
        raise ValueError("SQL identifier exceeds the database byte-length limit")


def _postgres_identity(engine: Engine) -> tuple[str, str]:
    with engine.connect() as connection:
        row = connection.execute(
            sa.text(
                "SELECT current_user AS role_name, "
                "current_database() AS database_name, "
                "pg_catalog.pg_get_userbyid(workspace_database.datdba) "
                "AS database_owner "
                "FROM pg_catalog.pg_database AS workspace_database "
                "WHERE workspace_database.datname = current_database()"
            )
        ).mappings().one()
    role_name = _safe_identifier(str(row["role_name"]), field_name="migration role")
    database_name = _safe_identifier(
        str(row["database_name"]),
        field_name="PostgreSQL database",
    )
    _validate_identifier_length(engine, role_name)
    _validate_identifier_length(engine, database_name)
    database_owner = _safe_identifier(
        str(row["database_owner"]),
        field_name="PostgreSQL database owner",
    )
    _validate_identifier_length(engine, database_owner)
    if database_owner != role_name:
        raise RuntimeError(
            "migration identity must own the PostgreSQL workspace database"
        )
    return role_name, database_name


def _prepare_postgres_schema(
    backends: Mapping[str, Any],
    workspace_id_value: str,
) -> tuple[Engine, str, str]:
    """Resolve the main engine before HeavenBase emits fixed-entity DDL.

    PostgreSQL and the migration login/database must already exist. This direct
    backend resolves the same provider leaf, workspace binding, Context, and
    shared engine registry as the subsequent workspace, without creating entity
    tables. The caller can therefore create and select the application schema
    before HeavenBase initializes its mandatory catalog tables.
    """
    main = backends.get("main")
    if not isinstance(main, Mapping) or main.get("type") != "postgres":
        raise RuntimeError("enterprise bootstrap requires logical main PostgreSQL")
    context = hb.DEFAULT_CONTEXT
    config = context.config
    with config.scoped(config.base_scope):
        modules = context.modules()
        modules.setup()
    workspace_scope = f"{config.base_scope}.{workspace_id_value}"
    with config.scoped(workspace_scope):
        backend = hb.BackendType.build(
            "main",
            main,
            ws_id=workspace_id_value,
            resolver=modules,
            config=config,
        )
        database = getattr(backend, "db", None)
        engine = getattr(database, "engine", None)
        if not isinstance(engine, Engine) or engine.dialect.name != "postgresql":
            raise RuntimeError(
                "enterprise bootstrap requires a PostgreSQL transaction engine"
            )
        migration_role, database_name = _postgres_identity(engine)
    return engine, migration_role, database_name


def _create_postgres_schema(
    engine: Engine,
    schema_name: str,
    migration_role: str,
) -> None:
    schema_name = _postgres_schema_name(schema_name)
    quoted_schema = _quote(engine, schema_name)
    quoted_owner = _quote(engine, migration_role)
    with engine.begin() as connection:
        connection.exec_driver_sql(
            f"CREATE SCHEMA IF NOT EXISTS {quoted_schema} "
            f"AUTHORIZATION {quoted_owner}"
        )
        owner = connection.execute(
            sa.text(
                "SELECT pg_catalog.pg_get_userbyid(nspowner) "
                "FROM pg_catalog.pg_namespace WHERE nspname = :schema_name"
            ),
            {"schema_name": schema_name},
        ).scalar_one_or_none()
        if owner != migration_role:
            raise RuntimeError(
                "postgres_schema must be owned by the configured migration identity"
            )


@contextmanager
def _postgres_search_path(engine: Engine, schema_name: str) -> Iterator[None]:
    schema_name = _postgres_schema_name(schema_name)
    quoted_schema = _quote(engine, schema_name)
    quoted_catalog = _quote(engine, "pg_catalog")
    statement = (
        f"SET SESSION search_path TO {quoted_schema}, {quoted_catalog}"
    )

    def configure_connection(
        dbapi_connection: Any,
        _connection_record: Any,
        _connection_proxy: Any,
    ) -> None:
        previous_autocommit = dbapi_connection.autocommit
        cursor = dbapi_connection.cursor()
        try:
            dbapi_connection.autocommit = True
            cursor.execute(statement)
        finally:
            cursor.close()
            dbapi_connection.autocommit = previous_autocommit

    event.listen(engine, "checkout", configure_connection)
    try:
        yield
    finally:
        event.remove(engine, "checkout", configure_connection)


def _grant_runtime_access(
    engine: Engine,
    *,
    schema_name: str,
    runtime_role: str,
    migration_role: str,
    database_name: str,
) -> None:
    schema_name = _postgres_schema_name(schema_name)
    runtime_role = _runtime_role_name(runtime_role)
    quoted_schema = _quote(engine, schema_name)
    quoted_runtime = _quote(engine, runtime_role)
    quoted_migration = _quote(engine, migration_role)
    quoted_database = _quote(engine, database_name)
    quoted_catalog = _quote(engine, "pg_catalog")
    quoted_public_schema = _quote(engine, "public")
    statements = (
        f"REVOKE ALL PRIVILEGES ON DATABASE {quoted_database} FROM {quoted_runtime}",
        f"REVOKE CREATE, TEMPORARY ON DATABASE {quoted_database} FROM PUBLIC",
        f"GRANT CONNECT ON DATABASE {quoted_database} TO {quoted_runtime}",
        f"REVOKE CREATE ON SCHEMA {quoted_public_schema} FROM {quoted_runtime}",
        f"REVOKE CREATE ON SCHEMA {quoted_public_schema} FROM PUBLIC",
        f"REVOKE ALL PRIVILEGES ON SCHEMA {quoted_schema} FROM PUBLIC",
        "REVOKE ALL PRIVILEGES ON ALL TABLES IN SCHEMA "
        f"{quoted_schema} FROM PUBLIC",
        "REVOKE ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA "
        f"{quoted_schema} FROM PUBLIC",
        f"ALTER DEFAULT PRIVILEGES FOR ROLE {quoted_migration} IN SCHEMA "
        f"{quoted_schema} REVOKE ALL PRIVILEGES ON TABLES FROM PUBLIC",
        f"ALTER DEFAULT PRIVILEGES FOR ROLE {quoted_migration} IN SCHEMA "
        f"{quoted_schema} REVOKE ALL PRIVILEGES ON SEQUENCES FROM PUBLIC",
        f"REVOKE ALL PRIVILEGES ON SCHEMA {quoted_schema} FROM {quoted_runtime}",
        "REVOKE ALL PRIVILEGES ON ALL TABLES IN SCHEMA "
        f"{quoted_schema} FROM {quoted_runtime}",
        "REVOKE ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA "
        f"{quoted_schema} FROM {quoted_runtime}",
        f"ALTER DEFAULT PRIVILEGES FOR ROLE {quoted_migration} IN SCHEMA "
        f"{quoted_schema} REVOKE ALL PRIVILEGES ON TABLES FROM {quoted_runtime}",
        f"ALTER DEFAULT PRIVILEGES FOR ROLE {quoted_migration} IN SCHEMA "
        f"{quoted_schema} REVOKE ALL PRIVILEGES ON SEQUENCES FROM {quoted_runtime}",
        f"GRANT USAGE ON SCHEMA {quoted_schema} TO {quoted_runtime}",
        "GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA "
        f"{quoted_schema} TO {quoted_runtime}",
        "GRANT USAGE, SELECT, UPDATE ON ALL SEQUENCES IN SCHEMA "
        f"{quoted_schema} TO {quoted_runtime}",
        f"ALTER DEFAULT PRIVILEGES FOR ROLE {quoted_migration} IN SCHEMA "
        f"{quoted_schema} GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES "
        f"TO {quoted_runtime}",
        f"ALTER DEFAULT PRIVILEGES FOR ROLE {quoted_migration} IN SCHEMA "
        f"{quoted_schema} GRANT USAGE, SELECT, UPDATE ON SEQUENCES "
        f"TO {quoted_runtime}",
        f"ALTER ROLE {quoted_runtime} IN DATABASE {quoted_database} "
        f"SET search_path TO {quoted_schema}, {quoted_catalog}",
    )
    with engine.begin() as connection:
        _assert_runtime_role_contract(
            connection,
            runtime_role=runtime_role,
            database_name=database_name,
        )
        for statement in statements:
            connection.exec_driver_sql(statement)
        _verify_runtime_acl(
            connection,
            schema_name=schema_name,
            runtime_role=runtime_role,
            database_name=database_name,
        )
        _verify_acl_isolation(
            connection,
            schema_name=schema_name,
            migration_role=migration_role,
            runtime_role=runtime_role,
            database_name=database_name,
        )


def _assert_runtime_role_contract(
    connection: sa.Connection,
    *,
    runtime_role: str,
    database_name: str,
) -> None:
    """Reject elevated attributes and memberships in either role direction."""
    row = connection.execute(
        sa.text(
            "SELECT rolcanlogin AS can_login, rolinherit AS can_inherit, "
            "rolsuper AS is_superuser, "
            "rolcreatedb AS can_create_database, "
            "rolcreaterole AS can_create_role, "
            "rolreplication AS can_replicate, "
            "rolbypassrls AS can_bypass_rls, "
            "NOT EXISTS ("
            "SELECT 1 FROM pg_catalog.pg_auth_members AS memberships "
            "WHERE (memberships.member = roles.oid "
            "OR memberships.roleid = roles.oid)"
            ") AS has_no_memberships, "
            "db.datdba <> roles.oid AS is_not_database_owner "
            "FROM pg_catalog.pg_roles AS roles "
            "JOIN pg_catalog.pg_database AS db ON db.datname = :database_name "
            "WHERE roles.rolname = :runtime_role"
        ),
        {"database_name": database_name, "runtime_role": runtime_role},
    ).mappings().one_or_none()
    if row is None:
        raise RuntimeError("runtime_role does not name an existing PostgreSQL role")
    _assert_runtime_role_row(row)


def _assert_runtime_role_row(row: Mapping[str, object]) -> None:
    if (
        row["can_login"] is not True
        or row["can_inherit"] is not False
        or row["has_no_memberships"] is not True
        or row["is_not_database_owner"] is not True
        or any(
            row[field] is not False
            for field in (
                "is_superuser",
                "can_create_database",
                "can_create_role",
                "can_replicate",
                "can_bypass_rls",
            )
        )
    ):
        raise RuntimeError("runtime_role does not satisfy the least-privilege contract")


def _verify_runtime_acl(
    connection: sa.Connection,
    *,
    schema_name: str,
    runtime_role: str,
    database_name: str,
) -> None:
    row = connection.execute(
        sa.text(
            "SELECT "
            "has_schema_privilege(:runtime_role, :schema_name, 'USAGE') "
            "AS can_use, "
            "has_schema_privilege(:runtime_role, :schema_name, 'CREATE') "
            "AS can_create, "
            "has_schema_privilege(:runtime_role, 'public', 'CREATE') "
            "AS can_create_public, "
            "has_database_privilege(:runtime_role, :database_name, 'CONNECT') "
            "AS can_connect, "
            "has_database_privilege(:runtime_role, :database_name, 'CREATE') "
            "AS can_create_in_database, "
            "has_database_privilege(:runtime_role, :database_name, 'TEMPORARY') "
            "AS can_create_temporary"
        ),
        {
            "database_name": database_name,
            "runtime_role": runtime_role,
            "schema_name": schema_name,
        },
    ).mappings().one()
    if (
        row["can_use"] is not True
        or row["can_create"] is not False
        or row["can_create_public"] is not False
        or row["can_connect"] is not True
        or row["can_create_in_database"] is not False
        or row["can_create_temporary"] is not False
    ):
        raise RuntimeError(
            "runtime role database/schema ACL does not satisfy least privilege"
        )


def _verify_acl_isolation(
    connection: sa.Connection,
    *,
    schema_name: str,
    migration_role: str,
    runtime_role: str,
    database_name: str,
) -> None:
    row = connection.execute(
        sa.text(
            "WITH principals AS ("
            "SELECT owner.oid AS owner_oid, runtime.oid AS runtime_oid "
            "FROM pg_catalog.pg_roles AS owner "
            "CROSS JOIN pg_catalog.pg_roles AS runtime "
            "WHERE owner.rolname = :migration_role "
            "AND runtime.rolname = :runtime_role"
            ") SELECT "
            "EXISTS ("
            "SELECT 1 FROM pg_catalog.pg_namespace AS namespace "
            "CROSS JOIN principals "
            "WHERE namespace.nspname = :schema_name "
            "AND namespace.nspowner = principals.owner_oid "
            "AND NOT EXISTS ("
            "SELECT 1 FROM pg_catalog.aclexplode("
            "COALESCE(namespace.nspacl, '{}'::pg_catalog.aclitem[])) AS acl "
            "WHERE acl.grantee NOT IN "
            "(principals.owner_oid, principals.runtime_oid)"
            ")"
            ") AS schema_isolated, "
            "NOT EXISTS ("
            "SELECT 1 FROM pg_catalog.pg_class AS relation "
            "JOIN pg_catalog.pg_namespace AS namespace "
            "ON namespace.oid = relation.relnamespace "
            "CROSS JOIN principals "
            "LEFT JOIN LATERAL pg_catalog.aclexplode("
            "COALESCE(relation.relacl, '{}'::pg_catalog.aclitem[])) AS acl "
            "ON TRUE "
            "WHERE namespace.nspname = :schema_name "
            "AND relation.relkind IN ('r', 'p', 'v', 'm', 'f', 'S') "
            "AND (relation.relowner <> principals.owner_oid "
            "OR (acl.grantee IS NOT NULL AND acl.grantee NOT IN "
            "(principals.owner_oid, principals.runtime_oid)))"
            ") AS relations_isolated, "
            "NOT EXISTS ("
            "SELECT 1 FROM pg_catalog.pg_default_acl AS defaults "
            "JOIN pg_catalog.pg_namespace AS namespace "
            "ON namespace.oid = defaults.defaclnamespace "
            "CROSS JOIN principals "
            "CROSS JOIN LATERAL pg_catalog.aclexplode(defaults.defaclacl) AS acl "
            "WHERE defaults.defaclrole = principals.owner_oid "
            "AND namespace.nspname = :schema_name "
            "AND defaults.defaclobjtype IN ('r', 'S') "
            "AND acl.grantee NOT IN "
            "(principals.owner_oid, principals.runtime_oid)"
            ") AS defaults_isolated, "
            "EXISTS ("
            "SELECT 1 FROM pg_catalog.pg_database AS db "
            "WHERE db.datname = :database_name "
            "AND NOT EXISTS ("
            "SELECT 1 FROM pg_catalog.aclexplode("
            "COALESCE(db.datacl, '{}'::pg_catalog.aclitem[])) AS acl "
            "WHERE acl.grantee = 0 "
            "AND acl.privilege_type IN ('CREATE', 'TEMPORARY')"
            ")"
            ") AS database_public_isolated"
        ),
        {
            "database_name": database_name,
            "migration_role": migration_role,
            "runtime_role": runtime_role,
            "schema_name": schema_name,
        },
    ).mappings().one()
    if any(
        row[field] is not True
        for field in (
            "schema_isolated",
            "relations_isolated",
            "defaults_isolated",
            "database_public_isolated",
        )
    ):
        raise RuntimeError("PostgreSQL schema ACL isolation verification failed")


def bootstrap(
    postgres_schema: str | None = None,
    runtime_role: str | None = None,
) -> dict[str, object]:
    """Create enterprise entities and profile-control tables on selected backends.

    The configured logical backends resolve independently through HeavenBase's
    provider registry. With PostgreSQL `main`, the migration identity creates
    tables in `postgres_schema` and grants a separate runtime role table/sequence
    access without schema `CREATE`. Other main providers use their native storage
    configuration. Serving still requires a separate preflight.

    Args:
        postgres_schema (str | None): Schema for RubikSQL row and profile-control
            tables. Required for PostgreSQL and must match `RUBIKSQL_PG_SCHEMA`;
            omit for other main providers.
        runtime_role (str | None): Existing least-privilege serving login role.
            Required for PostgreSQL; omit for other main providers.

    Returns:
        dict[str, object]: Redacted bootstrap result. PostgreSQL includes
            `runtime_verification="required"` until a separate runtime-identity
            preflight succeeds.

    Raises:
        TypeError: A supplied identifier is not a string.
        ValueError: Enterprise configuration or an identifier is invalid.
        RuntimeError: Backend capabilities, resolution, or schema/grant setup fails.
    """

    config = _load_config(os.environ)
    prepared_engine = None
    schema_name = None
    serving_role = None
    migration_role = None
    database_name = None
    if config.backends["main"]["type"] == "postgres":
        if postgres_schema is None or runtime_role is None:
            raise ValueError(
                "PostgreSQL bootstrap requires postgres_schema and runtime_role"
            )
        schema_name = _postgres_schema_name(postgres_schema)
        serving_role = _runtime_role_name(runtime_role)
        if schema_name != config.postgres_schema:
            raise ValueError(
                "postgres_schema must exactly match RUBIKSQL_PG_SCHEMA"
            )
        prepared_engine, migration_role, database_name = _prepare_postgres_schema(
            config.backends,
            config.workspace_id,
        )
        if serving_role == migration_role:
            raise ValueError("runtime_role must differ from the migration identity")
    elif postgres_schema is not None or runtime_role is not None:
        raise ValueError(
            "postgres_schema and runtime_role apply only to PostgreSQL main"
        )
    schema_context = (
        _postgres_search_path(prepared_engine, schema_name)
        if prepared_engine is not None
        else nullcontext()
    )
    repository: ProfileRepository | None = None
    with schema_context:
        if prepared_engine is not None:
            _create_postgres_schema(
                prepared_engine,
                schema_name,
                migration_role,
            )
        workspace = open_workspace(
            config.data_dir,
            entities=(),
            workspace_id_value=config.workspace_id,
            backends=config.backends,
            retrieval_exact=True,
        )
        try:
            _assert_enterprise_workspace_backends(workspace, config.backends)
            engine = assert_profile_control_capabilities(workspace)
            if prepared_engine is not None:
                if engine is not prepared_engine:
                    raise RuntimeError(
                        "workspace PostgreSQL engine differs from schema preparation"
                    )
                workspace_role, workspace_database = _postgres_identity(engine)
                if (
                    workspace_role != migration_role
                    or workspace_database != database_name
                ):
                    raise RuntimeError(
                        "workspace PostgreSQL identity differs from schema preparation"
                    )
            for entity_type in PROFILE_ENTITIES:
                workspace.register(entity_type)
            assert_profile_capabilities(workspace)
            repository = profile_repository(workspace)
            repository.create_schema()
            if prepared_engine is not None:
                _grant_runtime_access(
                    engine,
                    schema_name=schema_name,
                    runtime_role=serving_role,
                    migration_role=migration_role,
                    database_name=database_name,
                )
            result = _safe_summary(
                config,
                workspace,
                status="bootstrapped",
                repository=repository,
                require_active=False,
            )
            if prepared_engine is not None:
                result["postgres"] = {
                    "runtime_role": serving_role,
                    "runtime_verification": "required",
                    "schema": schema_name,
                }
            return result
        finally:
            try:
                if repository is not None:
                    close_profile_repository(workspace)
            finally:
                workspace.release()


def _parser() -> argparse.ArgumentParser:
    parser = _JsonArgumentParser(prog="rubiksql-hb-enterprise")
    commands = parser.add_subparsers(dest="command", required=True)
    preflight_parser = commands.add_parser("preflight")
    preflight_parser.add_argument("--json", action="store_true", required=True)
    bootstrap_parser = commands.add_parser("bootstrap")
    bootstrap_parser.add_argument("--postgres-schema")
    bootstrap_parser.add_argument("--runtime-role")
    bootstrap_parser.add_argument("--json", action="store_true", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch the enterprise JSON command-line interface.

    Provider output is isolated at Python stream and process file-descriptor
    boundaries. Successful commands
    write exactly one JSON object to stdout. Failures write exactly one redacted
    JSON object to stderr and return a non-zero status.

    Args:
        argv (Sequence[str] | None): Command arguments without the executable
            name. `None` reads `sys.argv[1:]`.

    Returns:
        int: `0` on success or `1` after a redacted command failure.
    """

    try:
        arguments = _parser().parse_args(argv)
        with _isolated_process_output():
            if arguments.command == "preflight":
                result = preflight()
            elif arguments.command == "bootstrap":
                result = bootstrap(
                    arguments.postgres_schema,
                    arguments.runtime_role,
                )
            else:  # pragma: no cover - argparse owns this closed command set.
                raise ValueError("unsupported enterprise command")
            rendered = json.dumps(result, sort_keys=True)
    except Exception as exc:  # noqa: BLE001 - provider-safe CLI boundary
        failure = {
            "error": public_error_envelope(
                exc,
                code="ENTERPRISE_COMMAND_FAILED",
                stage="ENTERPRISE_CLI",
            ),
            "status": "failed",
        }
        print(json.dumps(failure, sort_keys=True), file=sys.stderr, flush=True)
        return 1
    print(rendered, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
