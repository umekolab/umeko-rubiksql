"""Credential-safe business database source specifications."""

from __future__ import annotations

__all__ = [
    "ProfilePolicy",
    "SourceKind",
    "SourceProvider",
    "SourceRegistry",
    "SourceSpec",
]

import base64
import json
import math
import os
import re
import tempfile
import threading
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast
from urllib.parse import quote

import heavenbase as hb
from sqlalchemy import event
from heavenbase.utils import check_workspace_id
from heavenbase.utils.files import file_uri_to_path
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from .identifiers import RelationIdentifier
from .redaction import contains_secret_assignment


SourceProvider = Literal["sqlite", "oracle", "trino", "hive"]
SourceKind = Literal["sqlite", "oracle", "trino-hive", "hive"]
ProfilePolicy = Literal["metadata-only", "exact-daily"]

_PROVIDERS = frozenset({"sqlite", "oracle", "trino", "hive"})
_PROFILE_POLICIES = frozenset({"metadata-only", "exact-daily"})
_SECRET_QUERY_NAMES = frozenset({"access_token", "api_key", "auth", "key", "password", "token"})
_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,127}$")
_ENV_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ORACLE_SERVICE_RE = re.compile(r"^[A-Za-z0-9_.$#-]+$")
_LEGACY_ORACLE_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$#]*$")
_EXTERNAL_QUERY_TIMEOUT_ENV = "RUBIKSQL_EXTERNAL_QUERY_TIMEOUT_SEC"
_DEFAULT_EXTERNAL_QUERY_TIMEOUT_SEC = 30.0
_SQLITE_READONLY_LOCK = threading.Lock()
_SPEC_FIELDS = frozenset(
    {
        "source_id",
        "provider",
        "backend_ref",
        "credential_env",
        "url",
        "database",
        "catalog",
        "schema",
        "schemas",
        "relations",
        "profile_policy",
    }
)


def _connect_sqlite_readonly(_dialect, _record, args, kwargs) -> None:
    """Supply the physical read-only URI at SQLAlchemy's DBAPI boundary."""
    filename = str(args[0])
    path = Path(
        file_uri_to_path(filename.partition("?")[0])
        if filename.startswith("file:") else filename
    )
    args[0] = path.resolve(strict=True).as_uri() + "?mode=ro"
    kwargs["uri"] = True


def _install_sqlite_readonly(database: hb.Database) -> None:
    """Bind an existing SQLite source through a physical read-only connection.

    HB normalizes SQLite URI inputs before constructing its SQLAlchemy engine,
    so passing mode=ro in the input URL alone is insufficient. The public
    SQLAlchemy do_connect hook supplies the final SQLite URI after normalization.
    It runs before every DBAPI connection, including pool replacements. No source
    file is created, and the caller's source facade remains otherwise unchanged.

    Args:
        database (hb.Database): Unopened SQLite facade with autocreate disabled.

    Raises:
        ValueError: The source is not an existing on-disk SQLite database.
    """
    if database.spec.in_memory or not database.spec.database:
        raise ValueError("SQLite sources require an existing on-disk database")
    path = Path(file_uri_to_path(database.spec.database))
    if not path.is_file():
        raise ValueError("SQLite source database file does not exist")
    engine = database.engine
    with _SQLITE_READONLY_LOCK:
        if not event.contains(engine, "do_connect", _connect_sqlite_readonly):
            event.listen(engine, "do_connect", _connect_sqlite_readonly)
            # HB shares engines by resolved spec. Retire any pre-hook idle pool
            # connections; future checkouts now cross our physical read-only hook.
            # New autocreate=False engines have not connected, so this is empty
            # on the ordinary first construction path.
            engine.dispose()


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Decode one JSON object while rejecting first/last-wins ambiguity."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"source registry repeats JSON key {key!r}")
        result[key] = value
    return result


def _text(value: object, *, field: str, required: bool = False) -> str | None:
    if value is None:
        if required:
            raise ValueError(f"SourceSpec {field} is required")
        return None
    if not isinstance(value, str):
        raise TypeError(f"SourceSpec {field} must be a string, got {type(value).__name__}")
    normalized = value.strip()
    if not normalized:
        if required:
            raise ValueError(f"SourceSpec {field} cannot be empty")
        return None
    if any(char in normalized for char in ("\x00", "\r", "\n")):
        raise ValueError(f"SourceSpec {field} cannot contain control characters")
    return normalized


def _token(value: object, *, field: str) -> str:
    normalized = cast(str, _text(value, field=field, required=True))
    if not _TOKEN_RE.fullmatch(normalized):
        raise ValueError(
            f"SourceSpec {field} must start with a letter and contain only letters, "
            "digits, dots, underscores, or hyphens"
        )
    return normalized


def _names(value: object, *, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if (
        isinstance(value, (str, bytes, Mapping))
        or not isinstance(value, Iterable)
    ):
        raise TypeError(f"SourceSpec {field} must be a sequence of strings")
    names: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise TypeError(f"SourceSpec {field} items must be strings, got {type(item).__name__}")
        name = _text(item, field=field)
        if name is not None:
            names.append(name)
    normalized = tuple(names)
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"SourceSpec {field} cannot contain duplicates")
    return normalized


def _identifier_key(provider: str, value: str | None) -> str | None:
    """Return one provider-semantic identifier component key.

    Trino and Hive identifiers are case-insensitive even when delimited. Oracle keeps
    physical spelling here: its conventional-name versus quoted-name
    distinction is recovered later from SQLAlchemy Inspector quote metadata.
    """
    if value is None:
        return None
    return value.casefold() if provider in {"trino", "hive"} else value


def _relation_key(
    provider: str,
    relation: RelationIdentifier,
) -> tuple[str | None, str | None, str]:
    """Return one relation identity without joining structured components."""
    return (
        _identifier_key(provider, relation.catalog),
        _identifier_key(provider, relation.schema),
        cast(str, _identifier_key(provider, relation.relation)),
    )


def _legacy_oracle_identifier(value: object, *, field: str) -> str:
    """Migrate one registry-v1 Oracle identifier to conventional uppercase.

    Registry v1 supported only simple, unquoted external identifiers and matched
    them case-insensitively. Registry v2 uses physical spelling to distinguish
    conventional Oracle names from quoted exact names, so the old spelling must
    be canonicalized while its legacy meaning is still known.
    """
    identifier = cast(str, _text(value, field=field, required=True))
    if not _LEGACY_ORACLE_IDENTIFIER_RE.fullmatch(identifier):
        raise ValueError(
            f"source registry v1 Oracle {field} must be a simple unquoted identifier"
        )
    return identifier.upper()


def _migrate_v1_oracle_source(
    source: Mapping[str, object],
    *,
    source_index: int,
) -> Mapping[str, object]:
    """Preserve registry-v1 Oracle's case-insensitive unquoted-name semantics."""
    provider = source.get("provider")
    if not isinstance(provider, str) or provider.strip().casefold() != "oracle":
        return source

    migrated = dict(source)
    if source.get("schema") is not None:
        field = f"sources[{source_index}].schema"
        schema = _text(source["schema"], field=field)
        migrated["schema"] = (
            None
            if schema is None
            else _legacy_oracle_identifier(schema, field=field)
        )

    schemas = source.get("schemas")
    if isinstance(schemas, list):
        migrated_schemas: list[str] = []
        for index, value in enumerate(schemas):
            field = f"sources[{source_index}].schemas[{index}]"
            schema = _text(value, field=field)
            if schema is not None:
                migrated_schemas.append(
                    _legacy_oracle_identifier(schema, field=field)
                )
        migrated["schemas"] = migrated_schemas

    relations = source.get("relations", [])
    if not isinstance(relations, list):
        # SourceRegistry.load validates this shape before calling the migration.
        raise TypeError(
            f"source registry sources[{source_index}].relations must be a list"
        )
    migrated_relations: list[str] = []
    for relation_index, value in enumerate(relations):
        if not isinstance(value, str):
            # SourceRegistry.load validates this shape before calling the migration.
            raise TypeError("source registry v1 relations must be strings")
        parts = value.strip().split(".")
        if len(parts) != 2:
            raise ValueError(
                "source registry v1 Oracle relations must contain exactly "
                "schema.relation using simple unquoted identifiers"
            )
        schema_name = _legacy_oracle_identifier(
            parts[0],
            field=f"sources[{source_index}].relations[{relation_index}] schema",
        )
        relation_name = _legacy_oracle_identifier(
            parts[1],
            field=f"sources[{source_index}].relations[{relation_index}] relation",
        )
        migrated_relations.append(f"{schema_name}.{relation_name}")
    migrated["relations"] = migrated_relations
    return migrated


def _relations(
    value: object,
    *,
    provider: str,
    catalog: str | None,
    field: str,
) -> tuple[RelationIdentifier, ...]:
    """Normalize legacy strings and registry-v2 relation objects."""
    if value is None:
        return ()
    if (
        isinstance(value, (str, bytes, Mapping))
        or not isinstance(value, Iterable)
    ):
        raise TypeError(
            f"SourceSpec {field} must be a sequence of relation strings or objects"
        )
    relations: list[RelationIdentifier] = []
    for item in value:
        if isinstance(item, RelationIdentifier):
            relation = item
        elif isinstance(item, Mapping):
            relation = RelationIdentifier.from_dict(item)
        elif isinstance(item, str):
            relation = RelationIdentifier.from_stable_id(item, catalog=catalog)
        else:
            raise TypeError(
                f"SourceSpec {field} items must be relation strings or objects, "
                f"got {type(item).__name__}"
            )
        if relation.catalog is None and catalog is not None:
            relation = RelationIdentifier(
                relation=relation.relation,
                schema=relation.schema,
                catalog=catalog,
            )
        elif _identifier_key(provider, relation.catalog) != _identifier_key(
            provider,
            catalog,
        ):
            raise ValueError(
                f"SourceSpec relation catalog {relation.catalog!r} conflicts with "
                f"source catalog {catalog!r}"
            )
        relations.append(relation)
    semantic_keys = tuple(_relation_key(provider, relation) for relation in relations)
    if len(semantic_keys) != len(set(semantic_keys)):
        raise ValueError(f"SourceSpec {field} cannot contain duplicates")
    return tuple(relations)


def _check_url(url: str, *, provider: str, field: str) -> None:
    if url != url.strip() or any(char in url for char in ("\x00", "\r", "\n")):
        raise ValueError(f"SourceSpec {field} must be a single-line DSN without surrounding whitespace")
    scheme, separator, _ = url.partition("://")
    expected = {"sqlite": "sqlite", "oracle": "oracle", "trino": "trino", "hive": "hive"}[provider]
    if not separator or scheme.lower().split("+", 1)[0] != expected:
        raise ValueError(f"SourceSpec {field} must use the {expected!r} URL scheme for provider {provider!r}")
    try:
        parsed = make_url(url)
    except ArgumentError:
        raise ValueError(f"SourceSpec {field} is not a valid SQLAlchemy URL") from None
    if provider == "trino":
        if not parsed.host:
            raise ValueError("Trino credential environment must name an explicit host")
        scheme = _single_query_value(parsed.query, "http_scheme")
        if str(scheme or "").lower() != "https":
            raise ValueError("Trino credential environment must set http_scheme=https")
        verify = _single_query_value(parsed.query, "verify")
        if verify is not None and str(verify) != "true":
            raise ValueError(
                "Trino credential environment requires verify=true when verify is specified"
            )
    if provider == "oracle" and not parsed.host and not parsed.query.get("dsn"):
        raise ValueError(
            "Oracle credential environment must name an explicit host or dsn"
        )
    if provider == "oracle":
        protocol = str(
            _single_query_value(parsed.query, "protocol") or ""
        ).strip().lower()
        verify_dn = str(
            _single_query_value(parsed.query, "ssl_server_dn_match") or ""
        )
        if protocol != "tcps" or verify_dn != "true":
            raise ValueError(
                "Oracle credential environment requires protocol=tcps and "
                "ssl_server_dn_match=true"
            )
    if provider == "sqlite":
        if not url.lower().startswith(("sqlite:///", "sqlite+pysqlite:///")) or any(
            value is not None for value in (parsed.username, parsed.password, parsed.host)
        ):
            raise ValueError("SourceSpec SQLite url must be a local sqlite:/// URL without credentials")
        unsafe = {name.lower() for name in parsed.query} & _SECRET_QUERY_NAMES
        if unsafe:
            names = ", ".join(sorted(unsafe))
            raise ValueError(f"SourceSpec SQLite url cannot persist secret query fields: {names}")


def _single_query_value(query: Mapping[str, object], name: str) -> object | None:
    """Return one URL query value and reject ambiguous repeated security keys."""
    value = query.get(name)
    if isinstance(value, (tuple, list)):
        raise ValueError(f"credential environment cannot repeat query parameter {name!r}")
    return value


def _connection_secret_values(url: str | None) -> tuple[str, ...]:
    """Extract runtime-only values that provider errors might echo bare."""
    if not url:
        return ()
    values = {url}
    try:
        parsed = make_url(url)
    except ArgumentError:
        return tuple(values)
    if parsed.password:
        values.add(parsed.password)
        if parsed.drivername == "hive+https" and parsed.username:
            values.add(base64.b64encode(f"{parsed.username}:{parsed.password}".encode()).decode("ascii"))
    for name, value in parsed.query.items():
        if name.casefold() not in _SECRET_QUERY_NAMES:
            continue
        items = value if isinstance(value, (tuple, list)) else (value,)
        values.update(str(item) for item in items if str(item))
    return tuple(sorted(values, key=len, reverse=True))


def _external_query_timeout(environ: Mapping[str, str]) -> float:
    """Return the mandatory per-query source timeout in seconds."""
    raw = environ.get(
        _EXTERNAL_QUERY_TIMEOUT_ENV,
        str(_DEFAULT_EXTERNAL_QUERY_TIMEOUT_SEC),
    )
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        raise ValueError(
            f"{_EXTERNAL_QUERY_TIMEOUT_ENV} must be a positive finite number"
        ) from None
    if not math.isfinite(timeout) or timeout <= 0 or timeout > 86_400:
        raise ValueError(
            f"{_EXTERNAL_QUERY_TIMEOUT_ENV} must be in the range (0, 86400]"
        )
    return timeout


def _install_oracle_call_timeout(database: hb.Database, timeout: float) -> None:
    """Apply python-oracledb's round-trip timeout on every pooled checkout."""
    engine = database.engine
    timeout_ms = max(1, math.ceil(timeout * 1_000))
    existing = getattr(engine, "_rubiksql_oracle_call_timeout_ms", None)
    if existing is not None:
        if existing != timeout_ms:
            raise RuntimeError("shared Oracle engine has conflicting query timeouts")
        return

    def apply_timeout(dbapi_connection, _record, _proxy) -> None:
        try:
            dbapi_connection.call_timeout = timeout_ms
        except Exception as exc:
            raise RuntimeError(
                "Oracle driver does not expose the required call_timeout boundary"
            ) from exc

    event.listen(engine, "checkout", apply_timeout)
    setattr(engine, "_rubiksql_oracle_call_timeout_ms", timeout_ms)


def _oracle_config(
    url: str,
    database: str | None,
    *,
    timeout: float,
) -> dict[str, object]:
    """Translate a live Oracle SQLAlchemy URL into HB's canonical route fields."""
    try:
        parsed = make_url(url)
    except ArgumentError:
        raise ValueError("invalid Oracle DSN") from None

    dialect, _, driver = parsed.drivername.partition("+")
    if dialect.lower() != "oracle":
        raise ValueError("Oracle credential environment must contain an Oracle DSN")
    if driver not in {"", "oracledb"}:
        raise ValueError("Oracle Phase-1 DSNs support only the oracledb driver")
    params = dict(parsed.query)
    service = params.pop("service_name", None)
    dsn = params.pop("dsn", None)
    params.pop("protocol", None)
    # python-oracledb does not use generic truthiness here: for example the string
    # ``"1"`` becomes False.  Keep the exact driver-recognised spelling even after the
    # URL boundary has validated it, so later config transformations cannot weaken TLS.
    params["ssl_server_dn_match"] = "true"
    if service is not None and parsed.database:
        raise ValueError("Oracle DSN cannot combine a SID path with service_name")
    if dsn is not None:
        raise ValueError(
            "Oracle Phase-1 DSNs must use an explicit host plus service_name; "
            "opaque TNS aliases/descriptors are not accepted"
        )
    if parsed.database:
        raise ValueError(
            "Oracle Phase-1 DSNs require service_name instead of a SID path"
        )
    routes = [value for value in (service, parsed.database, dsn) if value]
    if database is not None and routes and str(routes[0]).casefold() != database.casefold():
        raise ValueError(f"Oracle database {database!r} conflicts with the DSN route {routes[0]!r}")
    if not routes and database is not None:
        service = database
        routes = [service]
    if len(routes) != 1:
        raise ValueError("Oracle DSN requires exactly one SID path, service_name, or dsn")

    if service is None or parsed.host is None:
        raise ValueError("Oracle Phase-1 DSNs require an explicit host and service_name")
    host = f"[{parsed.host}]" if ":" in parsed.host else parsed.host
    secure_dsn = (
        f"tcps://{host}:{parsed.port or 2484}/"
        f"{quote(str(service), safe='._-$')}"
    )
    config: dict[str, object] = {
        "provider": "oracle",
        "autocreate": False,
        "dsn": secure_dsn,
        "args": {"connect_args": {"tcp_connect_timeout": timeout}},
    }
    for field, value in {
        "driver": driver or None,
        "username": parsed.username,
        "password": parsed.password,
        "params": params or None,
    }.items():
        if value not in (None, ""):
            config[field] = value
    return config


def _trino_config(
    url: str,
    *,
    catalog: str,
    schema: str,
    timeout: float,
) -> dict[str, object]:
    """Build a canonical route whose effective DBAPI host carries HTTPS."""
    try:
        parsed = make_url(url)
    except ArgumentError:
        raise ValueError("invalid Trino DSN") from None
    dialect, _, driver = parsed.drivername.partition("+")
    if dialect.lower() != "trino" or parsed.host is None:
        raise ValueError("Trino credential environment must contain a Trino DSN")
    if driver:
        raise ValueError("Trino Phase-1 DSNs support only the default trino driver")
    route = tuple(part for part in str(parsed.database or "").split("/") if part)
    if route and tuple(part.casefold() for part in route) != (
        catalog.casefold(),
        schema.casefold(),
    ):
        raise ValueError(
            f"Trino DSN route {route!r} conflicts with catalog/schema {(catalog, schema)!r}"
        )
    host = f"[{parsed.host}]" if ":" in parsed.host else parsed.host
    secure_host = f"https://{host}:{parsed.port or 443}"
    params = dict(parsed.query)
    params.pop("http_scheme", None)
    if "verify" in params:
        params["verify"] = "true"
    raw_session_properties = params.pop("session_properties", None)
    if raw_session_properties is None:
        session_properties: dict[str, object] = {}
    else:
        try:
            decoded = json.loads(str(raw_session_properties))
        except (TypeError, ValueError):
            raise ValueError(
                "Trino session_properties must be a JSON object"
            ) from None
        if not isinstance(decoded, dict) or not all(
            isinstance(key, str) for key in decoded
        ):
            raise ValueError("Trino session_properties must be a JSON object")
        session_properties = decoded
    # Trino enforces this on the coordinator across every HTTP polling round-trip.
    # Overwrite a caller value so a DSN cannot weaken the application boundary.
    session_properties["query_max_run_time"] = f"{math.ceil(timeout)}s"
    params["session_properties"] = json.dumps(
        session_properties,
        separators=(",", ":"),
        sort_keys=True,
    )
    config: dict[str, object] = {
        "provider": "trino",
        "autocreate": False,
        "host": secure_host,
        "catalog": catalog,
        "schema": schema,
        # This bounds one stalled transport call. query_max_run_time above is the
        # authoritative whole-query budget.
        "args": {"connect_args": {"request_timeout": timeout}},
    }
    for field, value in {
        "driver": driver or None,
        "username": parsed.username,
        "password": parsed.password,
        "params": params or None,
    }.items():
        if value not in (None, ""):
            config[field] = value
    return config


@dataclass(frozen=True, slots=True, init=False)
class SourceSpec:
    """Describe one read-only business database without persisting its credentials.

    Oracle, Trino-Hive, and direct HiveServer2 sources must name an environment variable containing
    the complete DSN. SQLite remains compatible with a directly persisted local
    URL because it does not contain a remote-service credential.

    Args:
        source_id (str): Stable application identifier for the source.
        provider (SourceProvider): HB database provider. Supported values are
            `sqlite`, `oracle`, `trino`, and `hive`; `trino` represents a Hive
            catalog and `hive` connects directly to HiveServer2.
        backend_ref (str): Credential-safe logical backend name. When omitted,
            it defaults to `source_id`.
        credential_env (str | None): Environment variable holding the live DSN.
            It is required for external sources and is never dereferenced during
            serialization or registry loading.
        url (str | None): Direct SQLite URL. External sources reject this field.
        database (str | None): Optional provider database name or local SQLite
            database locator.
        catalog (str | None): Trino catalog containing the Hive connector.
        schema (str | None): Default schema used by the live connection.
        schemas (tuple[str, ...]): Schemas allowed for metadata ingestion. When
            omitted, they are derived in first-seen order from `schema` and the
            structured relation allowlist.
        relations (Iterable[str | RelationIdentifier | Mapping[str, object]]):
            Optional relation allowlist. Legacy `schema.relation` strings remain
            accepted; structured values preserve quoted dots and provider case.
            Empty means the caller has not yet narrowed the relation set.
        profile_policy (ProfilePolicy): Exact-profile readiness policy. Supported
            values are `metadata-only` and `exact-daily`; the latter delegates
            full-source exact aggregation to the versioned profile job. Neither
            option disables setup's basic row counts and bounded enum ingestion.
    """

    source_id: str
    provider: SourceProvider
    backend_ref: str
    credential_env: str | None
    url: str | None
    database_name: str | None
    catalog: str | None
    schema: str | None
    schemas: tuple[str, ...]
    relations: tuple[str, ...]
    relation_refs: tuple[RelationIdentifier, ...]
    profile_policy: ProfilePolicy

    def __init__(
        self,
        source_id: str,
        provider: SourceProvider | str,
        backend_ref: str = "",
        credential_env: str | None = None,
        url: str | None = None,
        database: str | None = None,
        catalog: str | None = None,
        schema: str | None = None,
        schemas: Iterable[str] = (),
        relations: Iterable[str | RelationIdentifier | Mapping[str, object]] = (),
        profile_policy: ProfilePolicy | str = "metadata-only",
    ) -> None:
        object.__setattr__(self, "source_id", source_id)
        object.__setattr__(self, "provider", provider)
        object.__setattr__(self, "backend_ref", backend_ref)
        object.__setattr__(self, "credential_env", credential_env)
        object.__setattr__(self, "url", url)
        object.__setattr__(self, "database_name", database)
        object.__setattr__(self, "catalog", catalog)
        object.__setattr__(self, "schema", schema)
        object.__setattr__(self, "schemas", schemas)
        object.__setattr__(self, "relations", relations)
        object.__setattr__(self, "profile_policy", profile_policy)
        self.__post_init__()

    def __post_init__(self) -> None:
        source_id = check_workspace_id(_token(self.source_id, field="source_id"))
        provider = cast(str, _text(self.provider, field="provider", required=True)).lower()
        if provider not in _PROVIDERS:
            choices = ", ".join(sorted(_PROVIDERS))
            raise ValueError(f"unknown source provider {provider!r}; expected one of: {choices}")

        backend_ref = _token(self.backend_ref or source_id, field="backend_ref")
        credential_env = _text(self.credential_env, field="credential_env")
        if credential_env is not None and not _ENV_RE.fullmatch(credential_env):
            raise ValueError("SourceSpec credential_env must be a valid environment variable name")
        url = _text(self.url, field="url")
        database = _text(self.database_name, field="database")
        catalog = _text(self.catalog, field="catalog")
        schema = _text(self.schema, field="schema")
        schemas = _names(self.schemas, field="schemas")
        if provider in {"trino", "hive"}:
            schema_keys = tuple(name.casefold() for name in schemas)
            if len(schema_keys) != len(set(schema_keys)):
                raise ValueError(
                    "SourceSpec schemas cannot contain case-insensitive duplicates"
                )
        relation_refs = _relations(
            self.relations,
            provider=provider,
            catalog=catalog,
            field="relations",
        )
        relations = tuple(relation.stable_id for relation in relation_refs)
        relation_schemas_list: list[str] = []
        relation_schema_keys: set[str | None] = set()
        for relation in relation_refs:
            if relation.schema is None:
                continue
            relation_schema_key = _identifier_key(provider, relation.schema)
            if relation_schema_key in relation_schema_keys:
                continue
            relation_schema_keys.add(relation_schema_key)
            relation_schemas_list.append(relation.schema)
        relation_schemas = tuple(relation_schemas_list)
        profile_policy = cast(str, _text(self.profile_policy, field="profile_policy", required=True))

        if profile_policy not in _PROFILE_POLICIES:
            choices = ", ".join(sorted(_PROFILE_POLICIES))
            raise ValueError(f"unknown profile_policy {profile_policy!r}; expected one of: {choices}")
        if provider == "hive" and profile_policy == "exact-daily":
            raise ValueError(
                "direct HiveServer2 does not support exact-daily sealed snapshots; "
                "use metadata-only for unsealed setup statistics"
            )
        if profile_policy == "exact-daily" and len(relations) != 1:
            raise ValueError(
                "Phase-1 exact-daily sources require exactly one relation; "
                "multi-relation sealed publication is deferred"
            )
        if schemas:
            configured_schema_keys = {
                _identifier_key(provider, value) for value in schemas
            }
            if (
                schema is not None
                and _identifier_key(provider, schema) not in configured_schema_keys
            ):
                raise ValueError(
                    "SourceSpec schema must be included in schemas when both are provided"
                )
            missing_relation_schemas = tuple(
                value
                for value in relation_schemas
                if _identifier_key(provider, value) not in configured_schema_keys
            )
            if missing_relation_schemas:
                raise ValueError(
                    "SourceSpec relation schemas must be included in schemas: "
                    + ", ".join(missing_relation_schemas)
                )
        else:
            derived_schemas: list[str] = []
            derived_schema_keys: set[str | None] = set()
            for value in (schema, *relation_schemas):
                if value is None:
                    continue
                key = _identifier_key(provider, value)
                if key in derived_schema_keys:
                    continue
                derived_schema_keys.add(key)
                derived_schemas.append(value)
            schemas = tuple(derived_schemas)
        locations = {
            "database": database,
            "catalog": catalog,
            "schema": schema,
            **{f"schemas[{index}]": value for index, value in enumerate(schemas)},
            **{
                f"relations[{index}].{field}": value
                for index, relation in enumerate(relation_refs)
                for field, value in relation.to_dict().items()
            },
        }
        for field, value in locations.items():
            if value is not None and (
                "://" in value or contains_secret_assignment(value)
            ):
                raise ValueError(
                    f"SourceSpec {field} must be a credential-free name, not a URL or DSN"
                )

        if provider == "sqlite":
            if catalog is not None:
                raise ValueError("SQLite sources do not support catalog")
            locators = sum(value is not None for value in (credential_env, url, database))
            if locators != 1:
                raise ValueError("SQLite sources require exactly one of credential_env, url, or database")
            if url is not None:
                _check_url(url, provider=provider, field="url")
        else:
            if url is not None:
                raise ValueError(f"{provider} sources cannot persist url; use credential_env")
            if credential_env is None:
                raise ValueError(f"{provider} sources require credential_env containing the live DSN")
            invalid_relations = [
                relation.stable_id
                for relation in relation_refs
                if relation.schema is None
            ]
            if invalid_relations:
                raise ValueError(
                    "external relations must contain exactly schema.table as structured "
                    "schema and relation components: "
                    + ", ".join(sorted(invalid_relations))
                )
            if provider == "oracle" and catalog is not None:
                raise ValueError("Oracle sources do not support catalog")
            if (
                provider == "oracle"
                and database is not None
                and not _ORACLE_SERVICE_RE.fullmatch(database)
            ):
                raise ValueError(
                    "Oracle database must be a credential-free simple service name"
                )
            if provider == "trino" and (catalog is None or schema is None):
                raise ValueError("Trino-Hive sources require catalog and schema")
            if provider == "trino" and database is not None:
                raise ValueError("Trino-Hive sources use catalog and schema instead of database")
            if provider == "hive" and (schema is None or catalog is not None or database is not None):
                raise ValueError("direct HiveServer2 sources require schema and do not support catalog or database")

        object.__setattr__(self, "source_id", source_id)
        object.__setattr__(self, "provider", provider)
        object.__setattr__(self, "backend_ref", backend_ref)
        object.__setattr__(self, "credential_env", credential_env)
        object.__setattr__(self, "url", url)
        object.__setattr__(self, "database_name", database)
        object.__setattr__(self, "catalog", catalog)
        object.__setattr__(self, "schema", schema)
        object.__setattr__(self, "schemas", schemas)
        object.__setattr__(self, "relations", relations)
        object.__setattr__(self, "relation_refs", relation_refs)
        object.__setattr__(self, "profile_policy", profile_policy)

    @property
    def kind(self) -> SourceKind:
        """Return the application source kind."""
        return "trino-hive" if self.provider == "trino" else self.provider

    @property
    def dialect(self) -> SourceProvider:
        """Return the SQL dialect selected for generation and validation."""
        return self.provider

    @property
    def is_external(self) -> bool:
        """Return whether this source is an external business database."""
        return self.provider != "sqlite"

    @property
    def readonly(self) -> Literal[True]:
        """Return the mandatory source access policy."""
        return True

    @property
    def profile(self) -> bool:
        """Return whether the exact daily profile job is enabled."""
        return self.profile_policy == "exact-daily"

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "SourceSpec":
        """Build and validate a source specification from persisted data.

        Args:
            data (Mapping[str, object]): Credential-safe source mapping.

        Returns:
            SourceSpec: Immutable normalized source specification.

        Raises:
            TypeError: If `data` is not a string-keyed mapping.
            ValueError: If it contains unknown fields or violates source policy.
        """
        if not isinstance(data, Mapping):
            raise TypeError(f"SourceSpec data must be a mapping, got {type(data).__name__}")
        if not all(isinstance(key, str) for key in data):
            raise TypeError("SourceSpec data keys must be strings")
        unknown = set(data) - _SPEC_FIELDS
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"SourceSpec data contains unknown fields: {names}")
        return cls(**dict(data))  # type: ignore[arg-type]

    def to_dict(self, *, structured: bool = False) -> dict[str, object]:
        """Return the credential-safe persistent representation.

        Args:
            structured (bool): Whether to encode relations as registry-v2
                component objects. The default retains the legacy public mapping.

        Returns:
            dict[str, object]: JSON-compatible source data containing only an
            environment variable reference for external-source credentials.
        """
        data: dict[str, object] = {
            "source_id": self.source_id,
            "provider": self.provider,
            "backend_ref": self.backend_ref,
            "schemas": list(self.schemas),
            "relations": (
                [relation.to_dict() for relation in self.relation_refs]
                if structured
                else list(self.relations)
            ),
            "profile_policy": self.profile_policy,
        }
        optional = {
            "credential_env": self.credential_env,
            "url": self.url,
            "database": self.database_name,
            "catalog": self.catalog,
            "schema": self.schema,
        }
        for field, value in optional.items():
            if value is not None:
                data[field] = value
        return data

    def database(self, environ: Mapping[str, str] | None = None) -> hb.Database:
        """Construct the live HB database facade for this source.

        The caller must first cross HeavenBase's explicit setup or workspace
        creation boundary so the built-in physical dialect catalog is indexed.
        Enterprise entrypoints and RubikSQL workspace startup own that boundary;
        source consumers never mutate the package module registry. Direct
        HiveServer2 resolves HB's bundled Hive dialect and registers only the
        project-owned SQLAlchemy driver without replacing another extension.

        Args:
            environ (Mapping[str, str] | None): Environment used to resolve
                `credential_env`. Defaults to the current process environment.

        Returns:
            heavenbase.Database: Unopened facade configured with
            `autocreate=False`. SQLite sources require an existing file and use
            mode=ro at the DBAPI connection boundary plus query_only; source
            connections never run the workspace provider's WAL initialization.

        Raises:
            KeyError: If the configured credential environment variable is absent.
            ValueError: If the resolved DSN is empty or does not match `provider`.
            LookupError: If HeavenBase package setup has not indexed this dialect.
        """
        values = os.environ if environ is None else environ
        query_timeout = (
            _external_query_timeout(values) if self.is_external else None
        )
        live_url = self.url
        if self.credential_env is not None:
            if self.credential_env not in values:
                raise KeyError(
                    f"environment variable {self.credential_env!r} is required for source {self.source_id!r}"
                )
            live_url = values[self.credential_env]
            if not isinstance(live_url, str) or not live_url:
                raise ValueError(
                    f"environment variable {self.credential_env!r} must contain a non-empty DSN"
                )
            _check_url(live_url, provider=self.provider, field="credential_env")

        kwargs: dict[str, object]
        if self.provider == "oracle" and live_url is not None:
            kwargs = _oracle_config(
                live_url,
                self.database_name,
                timeout=cast(float, query_timeout),
            )
        elif self.provider == "trino" and live_url is not None:
            kwargs = _trino_config(
                live_url,
                catalog=cast(str, self.catalog),
                schema=cast(str, self.schema),
                timeout=cast(float, query_timeout),
            )
        elif self.provider == "hive" and live_url is not None:
            from .hive_source import hive_database_config

            kwargs = hive_database_config(
                live_url, schema=cast(str, self.schema), timeout=cast(float, query_timeout),
            )
        else:
            kwargs = {"provider": self.provider, "autocreate": False}
        if self.provider == "sqlite":
            kwargs["pragmas"] = [
                "PRAGMA query_only = ON;",
                "PRAGMA busy_timeout = 6000;",
            ]
        if live_url is not None and self.provider == "sqlite":
            kwargs["url"] = live_url
        if self.database_name is not None and self.provider == "sqlite":
            kwargs["database"] = self.database_name
        if self.catalog is not None:
            kwargs["catalog"] = self.catalog
        if self.schema is not None:
            kwargs["schema"] = self.schema
        database = hb.Database(**kwargs)
        if self.provider == "sqlite":
            _install_sqlite_readonly(database)
        if self.is_external:
            setattr(
                database,
                "_rubiksql_redaction_values",
                _connection_secret_values(live_url),
            )
        if self.provider == "oracle":
            _install_oracle_call_timeout(database, cast(float, query_timeout))
        return database


class SourceRegistry:
    """Own an in-memory collection of validated source specifications.

    Args:
        specs (Iterable[SourceSpec]): Initial source specifications. Duplicate
            identifiers are rejected.
    """

    VERSION = 2
    READ_VERSIONS = frozenset({1, VERSION})

    def __init__(self, specs: Iterable[SourceSpec] = ()) -> None:
        self._specs: dict[str, SourceSpec] = {}
        for spec in specs:
            self.register(spec)

    def __len__(self) -> int:
        return len(self._specs)

    def __iter__(self) -> Iterator[str]:
        return iter(self._specs)

    def __getitem__(self, source_id: str) -> SourceSpec:
        return self._specs[source_id]

    def register(self, spec: SourceSpec) -> SourceSpec:
        """Register one source specification by its stable identifier.

        Args:
            spec (SourceSpec): Validated source specification to register.

        Returns:
            SourceSpec: The registered specification.

        Raises:
            TypeError: If `spec` is not a `SourceSpec`.
            ValueError: If its identifier is already registered.
        """
        if not isinstance(spec, SourceSpec):
            raise TypeError(f"SourceRegistry accepts SourceSpec, got {type(spec).__name__}")
        if spec.source_id in self._specs:
            raise ValueError(f"source {spec.source_id!r} is already registered")
        self._specs[spec.source_id] = spec
        return spec

    def get(self, source_id: str) -> SourceSpec | None:
        """Return a registered source by exact identifier.

        Args:
            source_id (str): Stable source identifier.

        Returns:
            SourceSpec | None: Registered specification, or `None` when absent.
        """
        return self._specs.get(source_id)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "SourceRegistry":
        """Load and validate a versioned JSON source registry.

        Loading never resolves credential environment variables or opens a
        database connection. Version-1 Oracle names retain their original
        unquoted, case-insensitive meaning by migrating to conventional
        uppercase; version-2 physical spelling is never rewritten.

        Args:
            path (str | os.PathLike[str]): Registry JSON path.

        Returns:
            SourceRegistry: Registry containing all decoded source specs.

        Raises:
            TypeError: If the decoded JSON has the wrong shape.
            ValueError: If the version, fields, or source specs are invalid.
        """
        data = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_unique_json_object,
        )
        if not isinstance(data, dict):
            raise TypeError(f"source registry must decode to dict, got {type(data).__name__}")
        if not all(isinstance(key, str) for key in data):
            raise TypeError("source registry keys must be strings")
        unknown = set(data) - {"version", "sources"}
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"source registry contains unknown fields: {names}")
        version = data.get("version")
        if type(version) is not int or version not in cls.READ_VERSIONS:
            supported = ", ".join(str(value) for value in sorted(cls.READ_VERSIONS))
            raise ValueError(
                f"unsupported source registry version {version!r}; expected one of: {supported}"
            )
        sources = data.get("sources")
        if not isinstance(sources, list):
            raise TypeError("source registry sources must be a list")
        decoded_sources: list[Mapping[str, object]] = []
        for source_index, source in enumerate(sources):
            if not isinstance(source, Mapping):
                raise TypeError(
                    f"source registry sources[{source_index}] must be a mapping, "
                    f"got {type(source).__name__}"
                )
            relations = source.get("relations", [])
            if not isinstance(relations, list):
                raise TypeError(
                    f"source registry sources[{source_index}].relations must be a list"
                )
            if version == 1 and any(not isinstance(value, str) for value in relations):
                raise TypeError("source registry v1 relations must be strings")
            if version == cls.VERSION and any(
                not isinstance(value, Mapping) for value in relations
            ):
                raise TypeError("source registry v2 relations must be structured objects")
            decoded_sources.append(
                _migrate_v1_oracle_source(
                    source,
                    source_index=source_index,
                )
                if version == 1
                else source
            )
        return cls(SourceSpec.from_dict(source) for source in decoded_sources)

    def dump(self, path: str | os.PathLike[str]) -> None:
        """Atomically write this registry as credential-safe JSON.

        Args:
            path (str | os.PathLike[str]): Destination registry JSON path.

        Returns:
            None: This method writes the registry file.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.VERSION,
            "sources": [
                spec.to_dict(structured=True) for spec in self._specs.values()
            ],
        }
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                json.dump(payload, stream, indent=2, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
