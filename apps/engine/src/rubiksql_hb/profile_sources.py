"""Offline exact-profile query planning for external read-only business sources.

The planners in this module never open a database connection.  They turn a
validated table description and a fixed source snapshot into source-side
aggregate SQL plus an explicit result contract.  Raw business rows therefore
remain in Oracle or Hive; only bounded aggregate results may cross the source
boundary.
"""

from __future__ import annotations

__all__ = [
    "ColumnProfileContract",
    "ExactFactsArtifact",
    "ExactProfileConfig",
    "ExactProfilePlan",
    "HiveProfiler",
    "HiveSnapshotBinding",
    "MetricContract",
    "OracleProfiler",
    "ProfileColumn",
    "ProfileJobHandoff",
    "ProfileQuery",
    "ProfileTable",
    "QueryBind",
    "QueryMetadata",
    "SnapshotObservation",
    "SnapshotRelation",
    "SourceProfiler",
    "SourceSnapshot",
    "ValidatedProfileResult",
]

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import re
from typing import Literal, TypeVar

from heavenbase.database.readonly import is_sql_readonly
from heavenbase.utils import check_workspace_id

from .identifiers import (
    ColumnIdentifier,
    RelationIdentifier,
    normalize_identifier,
    quote_identifier,
)


MetricName = Literal[
    "non_null_count",
    "null_count",
    "distinct_count",
    "min",
    "max",
    "top_k",
]
MetricStatus = Literal["exact", "unsupported"]
QueryKind = Literal["aggregate", "top-k"]
SnapshotKind = Literal["oracle-scn", "hive-snapshot", "frozen-manifest"]
SnapshotEnforcement = Literal[
    "oracle-flashback-scn",
    "hive-immutable-relation",
    "hive-time-travel",
    "hive-manifest-lease",
]
HiveBindingKind = Literal["immutable-relation", "time-travel", "manifest-lease"]
BindValue = str | int

_METRIC_NAMES: tuple[MetricName, ...] = (
    "non_null_count",
    "null_count",
    "distinct_count",
    "min",
    "max",
    "top_k",
)
_CONTROL_RE = re.compile(r"[\x00\r\n]")
_BIND_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_BIND_TOKEN_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_JOB_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,254}$")
_ORACLE_NUMBER_RE = re.compile(
    r"^(?:NUMBER|DECIMAL|DEC|NUMERIC|INTEGER|INT|SMALLINT|FLOAT|REAL|DOUBLE PRECISION|BINARY_FLOAT|BINARY_DOUBLE)(?:\s*\(|$)"
)
_ORACLE_TEXT_RE = re.compile(r"^(?:CHAR|NCHAR|VARCHAR|VARCHAR2|NVARCHAR2)(?:\s*\(|$)")
_ORACLE_RAW_RE = re.compile(r"^RAW(?:\s*\(|$)")
_ORACLE_ROWID_RE = re.compile(r"^(?:ROWID|UROWID)(?:\s*\(|$)")
_ORACLE_LOB_RE = re.compile(r"^(?:BLOB|CLOB|NCLOB|BFILE|LONG(?:\s+RAW)?|XMLTYPE|JSON)(?:\s*\(|$)")
_HIVE_NUMBER_RE = re.compile(
    r"^(?:TINYINT|SMALLINT|INTEGER|INT|BIGINT|REAL|FLOAT|DOUBLE|DECIMAL|NUMERIC)(?:\s*\(|$)"
)
_HIVE_TEXT_RE = re.compile(r"^(?:CHAR|VARCHAR|STRING)(?:\s*\(|$)")
_HIVE_BINARY_RE = re.compile(r"^(?:BINARY|VARBINARY)(?:\s*\(|$)")
_HIVE_COMPLEX_RE = re.compile(r"^(?:ARRAY|MAP|STRUCT|ROW|UNIONTYPE|JSON)(?:\s*[<(]|$)")
_T = TypeVar("_T")


def _required_text(value: object, *, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string, got {type(value).__name__}")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field} cannot be empty")
    if _CONTROL_RE.search(normalized):
        raise ValueError(f"{field} cannot contain NUL or line-break characters")
    return normalized


def _optional_identifier(value: object, *, field: str) -> str | None:
    if value is None:
        return None
    return normalize_identifier(value, field=field)


def _utc(value: datetime, *, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _job_version(value: object) -> str:
    """Return a credential-safe profile version fixed before source planning."""
    normalized = _required_text(value, field="version_id")
    if not _JOB_TOKEN_RE.fullmatch(normalized):
        raise ValueError("version_id must be a credential-safe profile-job identifier")
    return normalized


def _chunks(values: tuple[_T, ...], size: int) -> tuple[tuple[_T, ...], ...]:
    return tuple(values[index : index + size] for index in range(0, len(values), size))


def _sql_bind_names(sql: str) -> tuple[str, ...]:
    """Return named binds outside quoted SQL literals and identifiers."""
    names: list[str] = []
    quote: str | None = None
    index = 0
    while index < len(sql):
        char = sql[index]
        if quote is not None:
            if char == quote:
                if index + 1 < len(sql) and sql[index + 1] == quote:
                    index += 2
                    continue
                quote = None
            index += 1
            continue
        if char in {'"', "'"}:
            quote = char
            index += 1
            continue
        if char == ":":
            match = _BIND_TOKEN_RE.match(sql, index + 1)
            if match is not None:
                names.append(match.group(0))
                index = match.end()
                continue
        index += 1
    return tuple(dict.fromkeys(names))


def _unquoted_sql(sql: str) -> str | None:
    """Blank literals, quoted identifiers, and comments for lexical guards."""
    out: list[str] = []
    index = 0
    quote: str | None = None
    while index < len(sql):
        char = sql[index]
        next_char = sql[index + 1] if index + 1 < len(sql) else ""
        if quote is not None:
            if char == quote:
                if next_char == quote:
                    index += 2
                    continue
                quote = None
            index += 1
            continue
        if char in {'"', "'", "`"}:
            quote = char
            out.append(" ")
            index += 1
            continue
        if char == "-" and next_char == "-":
            end = sql.find("\n", index + 2)
            if end < 0:
                break
            out.append("\n")
            index = end + 1
            continue
        if char == "/" and next_char == "*":
            end = sql.find("*/", index + 2)
            if end < 0:
                return None
            out.append(" ")
            index = end + 2
            continue
        out.append(char)
        index += 1
    return None if quote is not None else "".join(out)


def _is_single_readonly_statement(sql: str, *, dialect: str) -> bool:
    """Require one conservative query even without the optional SQLGlot extra."""
    code = _unquoted_sql(sql)
    if code is None:
        return False
    code = code.strip()
    if code.endswith(";"):
        code = code[:-1].rstrip()
    if not code or ";" in code:
        return False
    first = re.match(r"[A-Za-z_]+", code)
    if first is None or first.group(0).casefold() not in {"select", "with"}:
        return False
    forbidden = {
        "alter",
        "call",
        "commit",
        "copy",
        "create",
        "delete",
        "drop",
        "execute",
        "grant",
        "insert",
        "into",
        "lock",
        "merge",
        "nextval",
        "rollback",
        "set",
        "transaction",
        "truncate",
        "update",
        "use",
    }
    tokens = {
        token.casefold()
        for token in re.findall(r"\b[A-Za-z_][A-Za-z0-9_$]*\b", code)
    }
    return not bool(tokens & forbidden) and is_sql_readonly(sql, dialect=dialect)


def _digest(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


@dataclass(frozen=True, slots=True)
class ExactProfileConfig:
    """Configure bounded SQL shape without weakening exact statistics.

    Args:
        aggregate_batch_size (int): Maximum columns in one scalar aggregate
            query. Must be greater than zero.
        top_k_batch_size (int): Maximum columns in one exact `GROUPING SETS`
            query. Must be from 1 through 63 because Trino's `GROUPING` result
            is a 64-bit bit set.
        top_k (int): Number of real high-frequency values returned per column.
            Supported values are the inclusive range 5 through 10.
        max_value_chars (int): Maximum characters returned for one top value.
            Grouping still uses the complete source value before this display
            truncation. Must be between 1 and 4,000 inclusive.
    """

    aggregate_batch_size: int = 16
    top_k_batch_size: int = 8
    top_k: int = 10
    max_value_chars: int = 256

    def __post_init__(self) -> None:
        if type(self.aggregate_batch_size) is not int or self.aggregate_batch_size <= 0:
            raise ValueError("aggregate_batch_size must be a positive integer")
        if type(self.top_k_batch_size) is not int or not 1 <= self.top_k_batch_size <= 63:
            raise ValueError("top_k_batch_size must be an integer from 1 through 63")
        if type(self.top_k) is not int or not 5 <= self.top_k <= 10:
            raise ValueError("top_k must be an integer from 5 through 10")
        if type(self.max_value_chars) is not int or not 1 <= self.max_value_chars <= 4_000:
            raise ValueError("max_value_chars must be an integer from 1 through 4000")


@dataclass(frozen=True, slots=True)
class ProfileColumn:
    """Describe one reflected source column for exact-profile planning.

    Args:
        name (str): Source column identifier.
        data_type (str): Complete reflected source type, including precision or
            temporal qualifiers when present.
        is_partition (bool): Whether Hive exposes this as a partition column.
            Oracle callers leave this false.
    """

    name: str
    data_type: str
    is_partition: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "name",
            normalize_identifier(self.name, field="column name"),
        )
        object.__setattr__(self, "data_type", _required_text(self.data_type, field="column data_type"))
        if type(self.is_partition) is not bool:
            raise TypeError("is_partition must be a bool")


@dataclass(frozen=True, slots=True)
class ProfileTable:
    """Describe one source table without carrying credentials or row data.

    Args:
        source_id (str): Credential-safe logical source identifier.
        name (str): Source table identifier.
        columns (tuple[ProfileColumn, ...]): Reflected columns in stable order.
        schema (str | None): Oracle/Trino schema identifier.
        catalog (str | None): Trino catalog identifier. Oracle rejects it.
    """

    source_id: str
    name: str
    columns: tuple[ProfileColumn, ...]
    schema: str | None = None
    catalog: str | None = None

    def __post_init__(self) -> None:
        source_id = check_workspace_id(_required_text(self.source_id, field="source_id"))
        object.__setattr__(self, "source_id", source_id)
        object.__setattr__(
            self,
            "name",
            normalize_identifier(self.name, field="table name"),
        )
        object.__setattr__(self, "schema", _optional_identifier(self.schema, field="schema"))
        object.__setattr__(self, "catalog", _optional_identifier(self.catalog, field="catalog"))
        columns = tuple(self.columns)
        if not all(isinstance(column, ProfileColumn) for column in columns):
            raise TypeError("columns must contain only ProfileColumn values")
        names = [column.name for column in columns]
        if len(names) != len(set(names)):
            raise ValueError("columns cannot contain duplicate names")
        object.__setattr__(self, "columns", columns)

    @property
    def identifier(self) -> RelationIdentifier:
        """Return this table as a structured relation identifier."""
        return RelationIdentifier(
            relation=self.name,
            schema=self.schema,
            catalog=self.catalog,
        )

    @property
    def stable_id(self) -> str:
        """Return the canonical source-scoped relation identifier."""
        return self.identifier.stable_id

    def column_identifier(self, name: str) -> ColumnIdentifier:
        """Return one table-owned structured column identifier.

        Args:
            name (str): Reflected source column component.

        Returns:
            ColumnIdentifier: Source-scoped structured column identity.
        """
        return self.identifier.column(name)


@dataclass(frozen=True, slots=True)
class SnapshotRelation:
    """Name one Hive relation through typed, separately quoted components.

    Args:
        catalog (str): Trino catalog identifier.
        schema (str): Trino schema identifier.
        name (str): Trino relation identifier.
    """

    catalog: str
    schema: str
    name: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "catalog",
            normalize_identifier(self.catalog, field="relation catalog"),
        )
        object.__setattr__(
            self,
            "schema",
            normalize_identifier(self.schema, field="relation schema"),
        )
        object.__setattr__(
            self,
            "name",
            normalize_identifier(self.name, field="relation name"),
        )

    @classmethod
    def from_table(cls, table: ProfileTable) -> "SnapshotRelation":
        """Build a relation identity from one fully qualified Hive table.

        Args:
            table (ProfileTable): Hive table with catalog and schema.

        Returns:
            SnapshotRelation: Typed relation identity.

        Raises:
            ValueError: If the table has no catalog or schema.
        """
        if table.catalog is None or table.schema is None:
            raise ValueError("Hive snapshot relations require catalog and schema")
        return cls(table.catalog, table.schema, table.name)

    @property
    def identifier(self) -> RelationIdentifier:
        """Return the binding relation as structured source components."""
        return RelationIdentifier(
            relation=self.name,
            schema=self.schema,
            catalog=self.catalog,
        )

    def to_sql(self) -> str:
        """Render this relation with every identifier component quoted.

        Args:
            None.

        Returns:
            str: Dialect-safe qualified relation name.
        """
        return self.identifier.to_sql("trino")


@dataclass(frozen=True, slots=True)
class HiveSnapshotBinding:
    """Carry verified evidence that Hive queries address an immutable view.

    A source adapter creates this value only after it verifies the source
    revision and relation binding. A `manifest-lease` must stay held through
    result validation; an `immutable-relation` names a separately materialized
    immutable relation; and `time-travel` emits a version bind against the
    original relation.

    Args:
        kind (HiveBindingKind): Immutable binding mechanism.
        binding_id (str): Credential-safe verification/audit identifier.
        source_relation (SnapshotRelation): Mutable logical source relation.
        query_relation (SnapshotRelation): Relation actually scanned. It may
            differ only for `immutable-relation`.
        source_revision (str): Exact revision/digest observed during verification.
        scope_digest (str): Reflected schema and relation-scope digest.
        verified_at (datetime): UTC-aware verification time.
        version_value (BindValue | None): Typed Trino version value. Required
            only for `time-travel`; its canonical string must equal the source
            snapshot id supplied to the plan.
        lease_id (str | None): Held manifest lease identifier. Required only for
            `manifest-lease`.
        lease_expires_at (datetime | None): UTC-aware lease expiry. Required only
            for `manifest-lease`.
    """

    kind: HiveBindingKind
    binding_id: str
    source_relation: SnapshotRelation
    query_relation: SnapshotRelation
    source_revision: str
    scope_digest: str
    verified_at: datetime
    version_value: BindValue | None = None
    lease_id: str | None = None
    lease_expires_at: datetime | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"immutable-relation", "time-travel", "manifest-lease"}:
            raise ValueError(f"unknown Hive snapshot binding kind {self.kind!r}")
        if not isinstance(self.source_relation, SnapshotRelation):
            raise TypeError("source_relation must be a SnapshotRelation")
        if not isinstance(self.query_relation, SnapshotRelation):
            raise TypeError("query_relation must be a SnapshotRelation")
        object.__setattr__(self, "binding_id", _required_text(self.binding_id, field="binding_id"))
        object.__setattr__(
            self,
            "source_revision",
            _required_text(self.source_revision, field="source_revision"),
        )
        object.__setattr__(self, "scope_digest", _required_text(self.scope_digest, field="scope_digest"))
        object.__setattr__(self, "verified_at", _utc(self.verified_at, field="verified_at"))

        version_value = self.version_value
        if version_value is not None:
            if isinstance(version_value, bool) or not isinstance(version_value, (str, int)):
                raise TypeError("version_value must be a string, integer, or None")
            if isinstance(version_value, str):
                version_value = _required_text(version_value, field="version_value")
        if self.kind == "time-travel":
            if version_value is None:
                raise ValueError("time-travel bindings require a typed version_value")
        elif version_value is not None:
            raise ValueError(f"{self.kind} bindings cannot declare a version_value")

        lease_id = None if self.lease_id is None else _required_text(self.lease_id, field="lease_id")
        lease_expires_at = (
            None
            if self.lease_expires_at is None
            else _utc(self.lease_expires_at, field="lease_expires_at")
        )
        if self.kind == "manifest-lease":
            if lease_id is None or lease_expires_at is None:
                raise ValueError("manifest-lease bindings require lease_id and lease_expires_at")
            if lease_expires_at <= self.verified_at:
                raise ValueError("manifest lease must expire after verified_at")
            if self.query_relation != self.source_relation:
                raise ValueError("manifest-lease query_relation must match source_relation")
        elif lease_id is not None or lease_expires_at is not None:
            raise ValueError(f"{self.kind} bindings cannot declare manifest lease fields")
        if self.kind == "immutable-relation" and self.query_relation == self.source_relation:
            raise ValueError(
                "immutable-relation query_relation must be a separately materialized relation"
            )
        if self.kind == "time-travel" and self.query_relation != self.source_relation:
            raise ValueError("time-travel query_relation must match source_relation")
        object.__setattr__(self, "version_value", version_value)
        object.__setattr__(self, "lease_id", lease_id)
        object.__setattr__(self, "lease_expires_at", lease_expires_at)


@dataclass(frozen=True, slots=True)
class SourceSnapshot:
    """Identify the immutable source view used by every planned query.

    Args:
        kind (SnapshotKind): Snapshot mechanism. `oracle-scn` is bound in every
            Oracle statement. Hive snapshots require a verified binding.
        snapshot_id (str): Oracle SCN, transactional snapshot id, or immutable
            manifest identifier recorded for audit and publication validation.
        scope_digest (str): Reflected schema and relation-scope digest used by
            result validation and the profile publication state machine.
        hive_binding (HiveSnapshotBinding | None): Verified immutable Hive
            relation, time-travel, or manifest-lease binding. Required for Hive
            kinds and rejected for Oracle.
    """

    kind: SnapshotKind
    snapshot_id: str
    scope_digest: str
    hive_binding: HiveSnapshotBinding | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"oracle-scn", "hive-snapshot", "frozen-manifest"}:
            raise ValueError(f"unknown snapshot kind {self.kind!r}")
        object.__setattr__(self, "snapshot_id", _required_text(self.snapshot_id, field="snapshot_id"))
        object.__setattr__(self, "scope_digest", _required_text(self.scope_digest, field="scope_digest"))
        binding = self.hive_binding
        if self.kind == "oracle-scn":
            if binding is not None:
                raise ValueError("Oracle SCN snapshots cannot declare a Hive binding")
            return
        if not isinstance(binding, HiveSnapshotBinding):
            raise ValueError("Hive snapshots require a verified HiveSnapshotBinding")
        if binding.scope_digest != self.scope_digest:
            raise ValueError("Hive binding scope_digest must match the source snapshot")
        expected_kind = "manifest-lease" if self.kind == "frozen-manifest" else None
        if expected_kind is not None and binding.kind != expected_kind:
            raise ValueError("frozen-manifest snapshots require a manifest-lease binding")
        if self.kind == "hive-snapshot" and binding.kind == "manifest-lease":
            raise ValueError("hive-snapshot requires immutable-relation or time-travel binding")
        if binding.kind == "time-travel" and str(binding.version_value) != self.snapshot_id:
            raise ValueError("time-travel version_value must match snapshot_id")


@dataclass(frozen=True, slots=True)
class SnapshotObservation:
    """Report source consistency after every query in a table plan completes.

    Args:
        version_id (str): Profile-job version fixed before planning.
        snapshot_id (str): Snapshot identifier attached to the query results.
        scope_digest (str): Schema/scope digest observed by the executor.
        plan_digest (str): Exact planned SQL/bind/table digest executed by the
            adapter. This prevents query ids from another table being replayed.
        observed_at (datetime): UTC-aware time of the post-query verification.
        query_ids (tuple[str, ...]): Complete ordered query ids whose results
            were included in the observation.
        binding_id (str | None): Hive binding identifier observed at completion.
        source_revision (str | None): Hive relation/manifest revision observed at
            completion. A different value means the source changed during scan.
        lease_id (str | None): Manifest lease still held at completion.
        lease_active (bool | None): Whether the lease authority confirmed the
            lease remained active. Required for manifest-bound results.
    """

    version_id: str
    snapshot_id: str
    scope_digest: str
    plan_digest: str
    observed_at: datetime
    query_ids: tuple[str, ...]
    binding_id: str | None = None
    source_revision: str | None = None
    lease_id: str | None = None
    lease_active: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "version_id", _job_version(self.version_id))
        object.__setattr__(self, "snapshot_id", _required_text(self.snapshot_id, field="snapshot_id"))
        object.__setattr__(self, "scope_digest", _required_text(self.scope_digest, field="scope_digest"))
        if not isinstance(self.plan_digest, str) or not _DIGEST_RE.fullmatch(self.plan_digest):
            raise ValueError("plan_digest must be a lowercase sha256 digest")
        object.__setattr__(self, "observed_at", _utc(self.observed_at, field="observed_at"))
        query_ids = tuple(_required_text(value, field="query_id") for value in self.query_ids)
        if len(query_ids) != len(set(query_ids)):
            raise ValueError("query_ids cannot contain duplicates")
        object.__setattr__(self, "query_ids", query_ids)
        for field in ("binding_id", "source_revision", "lease_id"):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, _required_text(value, field=field))
        if self.lease_active is not None and type(self.lease_active) is not bool:
            raise TypeError("lease_active must be a bool or None")


@dataclass(frozen=True, slots=True)
class QueryBind:
    """Carry one immutable named SQL bind value.

    Args:
        name (str): Lowercase SQLAlchemy-style named parameter without a colon.
        value (BindValue): String or integer execution value.
    """

    name: str
    value: BindValue

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _BIND_NAME_RE.fullmatch(self.name):
            raise ValueError("bind name must match [a-z][a-z0-9_]{0,63}")
        if isinstance(self.value, bool) or not isinstance(self.value, (str, int)):
            raise TypeError("bind value must be a string or integer")


@dataclass(frozen=True, slots=True)
class ExactFactsArtifact:
    """Describe canonical exact facts produced by every query in one plan.

    The executor computes `digest` over its canonical aggregate-fact payload.
    The payload itself stays in bounded staging storage and never contains raw
    source rows in this contract.

    Args:
        version_id (str): Profile-job version fixed before planning.
        source_id (str): Source that produced the facts.
        snapshot_id (str): Fixed snapshot used by the queries.
        scope_digest (str): Reflected schema/scope digest.
        plan_digest (str): Exact plan that produced the payload.
        query_ids (tuple[str, ...]): Complete ordered query coverage.
        item_count (int): Number of column/table fact records.
        digest (str): Lowercase SHA-256 digest of canonical fact records.
    """

    version_id: str
    source_id: str
    snapshot_id: str
    scope_digest: str
    plan_digest: str
    query_ids: tuple[str, ...]
    item_count: int
    digest: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "version_id", _job_version(self.version_id))
        object.__setattr__(
            self,
            "source_id",
            check_workspace_id(_required_text(self.source_id, field="source_id")),
        )
        for name in ("snapshot_id", "scope_digest"):
            object.__setattr__(self, name, _required_text(getattr(self, name), field=name))
        for name in ("plan_digest", "digest"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _DIGEST_RE.fullmatch(value):
                raise ValueError(f"{name} must be a lowercase sha256 digest")
        query_ids = tuple(_required_text(value, field="query_id") for value in self.query_ids)
        if not query_ids or len(query_ids) != len(set(query_ids)):
            raise ValueError("fact query_ids must be non-empty and unique")
        if type(self.item_count) is not int or self.item_count < 0:
            raise ValueError("fact item_count must be a non-negative integer")
        object.__setattr__(self, "query_ids", query_ids)


@dataclass(frozen=True, slots=True, init=False)
class ValidatedProfileResult:
    """Sealed exact-result delivery created only by plan validation.

    Callers cannot construct this dataclass through its public constructor.
    The profile-job boundary must consume `to_profile_job()` and persist/check
    `validation_id`; Python object sealing protects API invariants but is not a
    substitute for that durable state-machine check.
    """

    version_id: str
    source_id: str
    table: ProfileTable
    provider: str
    snapshot_kind: SnapshotKind
    snapshot_strategy: SnapshotEnforcement
    snapshot_id: str
    scope_digest: str
    plan_digest: str
    fixed_at: datetime
    observed_at: datetime
    binding_id: str | None
    source_revision: str | None
    lease_id: str | None
    lease_expires_at: datetime | None
    lease_active: Literal[True] | None
    query_ids: tuple[str, ...]
    facts: ExactFactsArtifact
    exact: Literal[True]
    publishable: Literal[True]

    def __new__(cls) -> "ValidatedProfileResult":
        raise TypeError("ValidatedProfileResult is created only by ExactProfilePlan.validate_result")

    @classmethod
    def _validated(
        cls,
        *,
        plan: "ExactProfilePlan",
        observation: SnapshotObservation,
        facts: ExactFactsArtifact,
    ) -> "ValidatedProfileResult":
        binding = plan.snapshot.hive_binding
        result = object.__new__(cls)
        values: dict[str, object] = {
            "version_id": plan.version_id,
            "source_id": plan.table.source_id,
            "table": plan.table,
            "provider": plan.provider,
            "snapshot_kind": plan.snapshot.kind,
            "snapshot_strategy": plan.queries[0].metadata.snapshot_enforcement,
            "snapshot_id": plan.snapshot.snapshot_id,
            "scope_digest": plan.snapshot.scope_digest,
            "plan_digest": plan.plan_digest,
            "fixed_at": plan.planned_at if binding is None else binding.verified_at,
            "observed_at": observation.observed_at,
            "binding_id": None if binding is None else binding.binding_id,
            "source_revision": None if binding is None else binding.source_revision,
            "lease_id": None if binding is None else binding.lease_id,
            "lease_expires_at": None if binding is None else binding.lease_expires_at,
            "lease_active": True if binding is not None and binding.kind == "manifest-lease" else None,
            "query_ids": facts.query_ids,
            "facts": facts,
            "exact": True,
            "publishable": True,
        }
        for name, value in values.items():
            object.__setattr__(result, name, value)
        return result

    @property
    def validation_id(self) -> str:
        """Return a stable integrity id for the complete validated delivery."""
        return _digest(
            {
                "version_id": self.version_id,
                "source_id": self.source_id,
                "table": [self.table.catalog, self.table.schema, self.table.name],
                "provider": self.provider,
                "snapshot_kind": self.snapshot_kind,
                "snapshot_strategy": self.snapshot_strategy,
                "snapshot_id": self.snapshot_id,
                "scope_digest": self.scope_digest,
                "plan_digest": self.plan_digest,
                "fixed_at": self.fixed_at.isoformat(),
                "observed_at": self.observed_at.isoformat(),
                "binding_id": self.binding_id,
                "source_revision": self.source_revision,
                "lease_id": self.lease_id,
                "lease_expires_at": None
                if self.lease_expires_at is None
                else self.lease_expires_at.isoformat(),
                "lease_active": self.lease_active,
                "query_ids": self.query_ids,
                "facts_digest": self.facts.digest,
                "facts_item_count": self.facts.item_count,
            }
        )

    def to_profile_job(self) -> "ProfileJobHandoff":
        """Create the sole neutral payload accepted by the job adapter.

        The adapter maps the snapshot fields to `profile_job.SourceSnapshot`
        and the fact fields to `profile_job.ArtifactManifest`, then records the
        validation id alongside the scan before either transition is allowed.
        """
        return ProfileJobHandoff._from_result(result=self)


@dataclass(frozen=True, slots=True, init=False)
class ProfileJobHandoff:
    """Neutral, sealed mapping from source validation into the profile job."""

    version_id: str
    source_id: str
    catalog: str | None
    schema: str | None
    table_name: str
    snapshot_id: str
    strategy: str
    scope_digest: str
    fixed_at: datetime
    facts_item_count: int
    facts_digest: str
    query_ids: tuple[str, ...]
    references: tuple[str, ...]
    checked_at: datetime
    validation_id: str
    plan_digest: str
    binding_id: str | None
    source_revision: str | None
    lease_id: str | None
    lease_expires_at: datetime | None
    lease_active: Literal[True] | None

    def __new__(cls) -> "ProfileJobHandoff":
        raise TypeError("ProfileJobHandoff is created only by ValidatedProfileResult.to_profile_job")

    @classmethod
    def _from_result(
        cls,
        *,
        result: ValidatedProfileResult,
    ) -> "ProfileJobHandoff":
        normalized_version = _job_version(result.version_id)
        for name, value in {
            "source_id": result.source_id,
            "snapshot_id": result.snapshot_id,
            "scope_digest": result.scope_digest,
        }.items():
            if not _JOB_TOKEN_RE.fullmatch(value):
                raise ValueError(
                    f"{name} must be a credential-safe profile-job identifier"
                )
        handoff = object.__new__(cls)
        values: dict[str, object] = {
            "version_id": normalized_version,
            "source_id": result.source_id,
            "catalog": result.table.catalog,
            "schema": result.table.schema,
            "table_name": result.table.name,
            "snapshot_id": result.snapshot_id,
            "strategy": result.snapshot_strategy,
            "scope_digest": result.scope_digest,
            "fixed_at": result.fixed_at,
            "facts_item_count": result.facts.item_count,
            "facts_digest": result.facts.digest,
            "query_ids": result.query_ids,
            "references": (*result.query_ids, result.plan_digest, result.validation_id),
            "checked_at": result.observed_at,
            "validation_id": result.validation_id,
            "plan_digest": result.plan_digest,
            "binding_id": result.binding_id,
            "source_revision": result.source_revision,
            "lease_id": result.lease_id,
            "lease_expires_at": result.lease_expires_at,
            "lease_active": result.lease_active,
        }
        for name, value in values.items():
            object.__setattr__(handoff, name, value)
        return handoff

    def _binding_reference(self) -> str:
        """Return one credential-safe reference shared by snapshot and evidence."""
        if self.binding_id is not None and _JOB_TOKEN_RE.fullmatch(self.binding_id):
            return self.binding_id
        if self.binding_id is not None:
            return _digest({"binding_id": self.binding_id})
        reference = f"oracle-scn:{self.snapshot_id}"
        return reference if _JOB_TOKEN_RE.fullmatch(reference) else _digest(reference)

    def snapshot_fields(self) -> dict[str, object]:
        """Return exact keyword fields for `profile_job.SourceSnapshot`."""
        return {
            "source_id": self.source_id,
            "snapshot_id": self.snapshot_id,
            "strategy": self.strategy,
            "scope_digest": self.scope_digest,
            "fixed_at": self.fixed_at,
            "binding_reference": self._binding_reference(),
            "valid_until": self.lease_expires_at,
        }

    def facts_fields(self) -> dict[str, object]:
        """Return exact keyword fields for `profile_job.ArtifactManifest`."""
        return {
            "version_id": self.version_id,
            "snapshot_id": self.snapshot_id,
            "item_count": self.facts_item_count,
            "digest": self.facts_digest,
            "references": self.references,
        }

    def source_evidence_fields(self) -> dict[str, object]:
        """Return exact keyword fields for `profile_job.SourceScanEvidence`."""
        return {
            "version_id": self.version_id,
            "source_id": self.source_id,
            "snapshot_id": self.snapshot_id,
            "scope_digest": self.scope_digest,
            "query_ids": self.query_ids,
            "plan_digest": self.plan_digest,
            "validation_id": self.validation_id,
            "binding_reference": self._binding_reference(),
            "result_digest": self.facts_digest,
            "observed_at": self.checked_at,
            "exact": True,
            "returns_raw_rows": False,
            "binding_valid": True,
        }


@dataclass(frozen=True, slots=True)
class MetricContract:
    """Declare whether one requested metric has an exact provider implementation.

    Args:
        name (MetricName): Stable metric identifier.
        status (MetricStatus): `exact` when planned, or `unsupported` when the
            source type has no safe exact operation. Approximate is not a state.
        result_fields (tuple[str, ...]): Result fields carrying this metric.
        reason (str | None): Provider/type explanation required for unsupported
            metrics.
    """

    name: MetricName
    status: MetricStatus
    result_fields: tuple[str, ...]
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.name not in _METRIC_NAMES:
            raise ValueError(f"unknown profile metric {self.name!r}")
        if self.status not in {"exact", "unsupported"}:
            raise ValueError(f"unknown metric status {self.status!r}")
        fields = tuple(self.result_fields)
        if self.status == "unsupported":
            if fields:
                raise ValueError("unsupported metrics cannot declare result fields")
            if not self.reason:
                raise ValueError("unsupported metrics require a reason")
        elif not fields:
            raise ValueError("exact metrics require at least one result field")
        object.__setattr__(self, "result_fields", fields)


@dataclass(frozen=True, slots=True)
class ColumnProfileContract:
    """Bind a source column to exact/unsupported metric outcomes.

    Args:
        key (str): Short stable key used in query result aliases.
        column (ProfileColumn): Reflected source column.
        metrics (tuple[MetricContract, ...]): Complete metric contract in the
            canonical metric order.
        semantics (tuple[str, ...]): Provider facts needed to interpret results.
    """

    key: str
    column: ProfileColumn
    metrics: tuple[MetricContract, ...]
    semantics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if tuple(metric.name for metric in self.metrics) != _METRIC_NAMES:
            raise ValueError("metrics must contain the complete canonical metric sequence")

    def metric(self, name: MetricName) -> MetricContract:
        """Return one metric contract by exact name.

        Args:
            name (MetricName): One canonical metric identifier.

        Returns:
            MetricContract: Contract for the requested metric.

        Raises:
            KeyError: If `name` is not present in this contract.
        """
        for metric in self.metrics:
            if metric.name == name:
                return metric
        raise KeyError(name)


@dataclass(frozen=True, slots=True)
class QueryMetadata:
    """Record immutable provenance and execution expectations for one query.

    Args:
        version_id (str): Profile-job version fixed before this query was planned.
        source_id (str): Logical read-only source identifier.
        provider (str): Source profiler provider.
        dialect (str): SQL dialect emitted by the planner.
        relation (str): Safely quoted source relation.
        snapshot_kind (SnapshotKind): Consistency mechanism for the source view.
        snapshot_id (str): SCN, snapshot id, or frozen manifest id.
        snapshot_enforcement (SnapshotEnforcement): Whether SQL or the external
            job owner freezes the view.
        scope_digest (str): Schema/scope digest bound to the query.
        binding_id (str | None): Verified Hive binding id, or `None` for Oracle.
        source_revision (str | None): Verified Hive relation/manifest revision.
        batch_index (int): One-based batch index within this query kind.
        batch_count (int): Total batches within this query kind.
        exact (Literal[True]): Accuracy guarantee for all returned statistics.
        returns_raw_rows (Literal[False]): Boundary guarantee that only aggregate
            rows are returned.
    """

    version_id: str
    source_id: str
    provider: str
    dialect: str
    relation: str
    snapshot_kind: SnapshotKind
    snapshot_id: str
    snapshot_enforcement: SnapshotEnforcement
    scope_digest: str
    binding_id: str | None
    source_revision: str | None
    batch_index: int
    batch_count: int
    exact: Literal[True] = True
    returns_raw_rows: Literal[False] = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "version_id", _job_version(self.version_id))
        if self.exact is not True or self.returns_raw_rows is not False:
            raise ValueError("profile queries must be exact aggregate-only operations")
        if self.snapshot_enforcement == "oracle-flashback-scn":
            if self.binding_id is not None or self.source_revision is not None:
                raise ValueError("Oracle query metadata cannot carry a Hive binding")
        elif self.binding_id is None or self.source_revision is None:
            raise ValueError("Hive query metadata requires binding and source revision evidence")


@dataclass(frozen=True, slots=True)
class ProfileQuery:
    """Carry one executable aggregate statement and its typed result shape.

    Args:
        query_id (str): Deterministic identifier within a table plan.
        kind (QueryKind): `aggregate` for scalar facts or `top-k` for exact
            grouped frequencies.
        sql (str): Oracle or Trino SQL containing no credentials or row values.
        binds (tuple[QueryBind, ...]): Immutable values for every dynamic SQL
            parameter. Identifiers are separately quoted and never appear here.
        columns (tuple[str, ...]): Source columns covered by this batch.
        result_fields (tuple[str, ...]): Expected result column names.
        metadata (QueryMetadata): Snapshot and audit metadata.
    """

    query_id: str
    kind: QueryKind
    sql: str
    binds: tuple[QueryBind, ...]
    columns: tuple[str, ...]
    result_fields: tuple[str, ...]
    metadata: QueryMetadata

    def __post_init__(self) -> None:
        if self.kind not in {"aggregate", "top-k"}:
            raise ValueError(f"unknown profile query kind {self.kind!r}")
        if not isinstance(self.metadata, QueryMetadata):
            raise TypeError("profile query metadata must be QueryMetadata")
        if not isinstance(self.sql, str):
            raise TypeError(f"profile query SQL must be a string, got {type(self.sql).__name__}")
        sql = self.sql.strip()
        if not sql:
            raise ValueError("profile query SQL cannot be empty")
        if "\x00" in sql:
            raise ValueError("profile query SQL cannot contain NUL characters")
        if not _is_single_readonly_statement(sql, dialect=self.metadata.dialect):
            raise ValueError("profile query SQL must be one read-only SELECT/WITH statement")
        binds = tuple(self.binds)
        if not all(isinstance(bind, QueryBind) for bind in binds):
            raise TypeError("profile query binds must contain only QueryBind values")
        bind_names = tuple(bind.name for bind in binds)
        if len(bind_names) != len(set(bind_names)):
            raise ValueError("profile query bind names cannot contain duplicates")
        placeholders = _sql_bind_names(sql)
        if set(placeholders) != set(bind_names):
            raise ValueError(
                f"profile query binds do not match SQL placeholders: "
                f"SQL={sorted(placeholders)!r}, binds={sorted(bind_names)!r}"
            )
        object.__setattr__(self, "sql", sql)
        object.__setattr__(self, "binds", binds)

    def parameters(self) -> dict[str, BindValue]:
        """Return a fresh SQLAlchemy-style execution-parameter mapping.

        Args:
            None.

        Returns:
            dict[str, BindValue]: Named values corresponding exactly to the SQL
            placeholders in this query.
        """
        return {bind.name: bind.value for bind in self.binds}


@dataclass(frozen=True, slots=True)
class ExactProfilePlan:
    """Contain a complete immutable exact-profile plan for one source table.

    Args:
        version_id (str): Profile-job version acquired before source planning.
        provider (str): Provider that emitted the plan.
        dialect (str): SQL dialect used by all statements.
        table (ProfileTable): Credential-free source table description.
        snapshot (SourceSnapshot): Immutable source view shared by all queries.
        planned_at (datetime): UTC time when snapshot validity was checked.
        row_count_field (str): Exact table-row-count field present in aggregate
            results.
        columns (tuple[ColumnProfileContract, ...]): Per-column metric contracts.
        queries (tuple[ProfileQuery, ...]): Ordered source-side aggregate queries.
        plan_digest (str): Computed digest binding table, snapshot, SQL, binds,
            and result shapes. It is not accepted from callers.
        partition_columns (tuple[str, ...]): Hive partition columns included in
            the same exact snapshot scan.
    """

    version_id: str
    provider: str
    dialect: str
    table: ProfileTable
    snapshot: SourceSnapshot
    planned_at: datetime
    row_count_field: str
    columns: tuple[ColumnProfileContract, ...]
    queries: tuple[ProfileQuery, ...]
    plan_digest: str = field(init=False)
    partition_columns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        version_id = _job_version(self.version_id)
        if not isinstance(self.table, ProfileTable):
            raise TypeError("exact profile table must be a ProfileTable")
        if not isinstance(self.snapshot, SourceSnapshot):
            raise TypeError("exact profile snapshot must be a SourceSnapshot")
        planned_at = _utc(self.planned_at, field="planned_at")
        queries = tuple(self.queries)
        if not queries or not all(isinstance(query, ProfileQuery) for query in queries):
            raise ValueError("exact profile plans require at least one ProfileQuery")
        query_ids = tuple(query.query_id for query in queries)
        if len(query_ids) != len(set(query_ids)):
            raise ValueError("exact profile query ids cannot contain duplicates")
        binding = self.snapshot.hive_binding
        if self.snapshot.kind != "oracle-scn" and binding is None:
            raise ValueError("Hive exact profile plans require verified snapshot binding evidence")
        if binding is not None and binding.kind == "manifest-lease":
            lease_expires_at = binding.lease_expires_at
            if lease_expires_at is None or planned_at >= lease_expires_at:
                raise ValueError("Hive manifest lease must be active when an exact plan is created")
        expected_binding_id = None if binding is None else binding.binding_id
        expected_revision = None if binding is None else binding.source_revision
        for query in queries:
            metadata = query.metadata
            if (
                metadata.version_id != version_id
                or metadata.source_id != self.table.source_id
                or metadata.provider != self.provider
                or metadata.dialect != self.dialect
                or metadata.snapshot_kind != self.snapshot.kind
                or metadata.snapshot_id != self.snapshot.snapshot_id
                or metadata.scope_digest != self.snapshot.scope_digest
                or metadata.binding_id != expected_binding_id
                or metadata.source_revision != expected_revision
            ):
                raise ValueError("profile query metadata does not match its exact plan")
        object.__setattr__(self, "version_id", version_id)
        object.__setattr__(self, "planned_at", planned_at)
        object.__setattr__(self, "queries", queries)
        object.__setattr__(
            self,
            "plan_digest",
            _digest(
                {
                    "version_id": version_id,
                    "provider": self.provider,
                    "dialect": self.dialect,
                    "source_id": self.table.source_id,
                    "table": [self.table.catalog, self.table.schema, self.table.name],
                    "columns": [
                        [column.name, column.data_type, column.is_partition]
                        for column in self.table.columns
                    ],
                    "snapshot": {
                        "kind": self.snapshot.kind,
                        "id": self.snapshot.snapshot_id,
                        "scope_digest": self.snapshot.scope_digest,
                        "binding_id": expected_binding_id,
                        "source_revision": expected_revision,
                        "binding_kind": None if binding is None else binding.kind,
                        "query_relation": None
                        if binding is None
                        else [
                            binding.query_relation.catalog,
                            binding.query_relation.schema,
                            binding.query_relation.name,
                        ],
                        "verified_at": None
                        if binding is None
                        else binding.verified_at.isoformat(),
                        "version_value": None if binding is None else binding.version_value,
                        "lease_id": None if binding is None else binding.lease_id,
                        "lease_expires_at": None
                        if binding is None or binding.lease_expires_at is None
                        else binding.lease_expires_at.isoformat(),
                    },
                    "planned_at": planned_at.isoformat(),
                    "queries": [
                        {
                            "id": query.query_id,
                            "kind": query.kind,
                            "sql": query.sql,
                            "binds": [[bind.name, bind.value] for bind in query.binds],
                            "columns": query.columns,
                            "result_fields": query.result_fields,
                            "enforcement": query.metadata.snapshot_enforcement,
                        }
                        for query in queries
                    ],
                }
            ),
        )

    def validate_result(
        self,
        observation: SnapshotObservation,
        facts: ExactFactsArtifact,
    ) -> ValidatedProfileResult:
        """Validate source stability before exact facts become publishable.

        Args:
            observation (SnapshotObservation): Post-query evidence returned by
                the source adapter after every planned query completed.
            facts (ExactFactsArtifact): Canonical aggregate-fact artifact tied
                to this plan and the same complete query set.

        Returns:
            ValidatedProfileResult: Capability token that authorizes the exact
            facts to enter logical-main staging and later publication checks.

        Raises:
            TypeError: If `observation` has the wrong type.
            ValueError: If query coverage, snapshot identity, schema scope,
                source revision, binding, or manifest lease is invalid.
        """
        if not isinstance(observation, SnapshotObservation):
            raise TypeError("observation must be a SnapshotObservation")
        if not isinstance(facts, ExactFactsArtifact):
            raise TypeError("facts must be an ExactFactsArtifact")
        expected_queries = tuple(query.query_id for query in self.queries)
        if observation.version_id != self.version_id:
            raise ValueError("snapshot observation does not match the profile job version")
        if observation.query_ids != expected_queries:
            raise ValueError("snapshot observation must cover every planned query in order")
        if observation.snapshot_id != self.snapshot.snapshot_id:
            raise ValueError("result snapshot_id does not match the exact profile plan")
        if observation.scope_digest != self.snapshot.scope_digest:
            raise ValueError("result scope_digest does not match the exact profile plan")
        if observation.plan_digest != self.plan_digest:
            raise ValueError("result plan_digest does not match the exact profile plan")
        if observation.observed_at < self.planned_at:
            raise ValueError("result observation cannot predate exact profile planning")

        if facts.version_id != self.version_id:
            raise ValueError("facts do not match the profile job version")
        if facts.source_id != self.table.source_id:
            raise ValueError("fact source_id does not match the exact profile plan")
        if facts.snapshot_id != self.snapshot.snapshot_id:
            raise ValueError("fact snapshot_id does not match the exact profile plan")
        if facts.scope_digest != self.snapshot.scope_digest:
            raise ValueError("fact scope_digest does not match the exact profile plan")
        if facts.plan_digest != self.plan_digest:
            raise ValueError("fact plan_digest does not match the exact profile plan")
        if facts.query_ids != expected_queries:
            raise ValueError("facts must cover every planned query in order")
        if facts.item_count != len(self.columns):
            raise ValueError("fact item_count must match the exact profile column count")

        binding = self.snapshot.hive_binding
        if binding is None:
            if any(
                value is not None
                for value in (
                    observation.binding_id,
                    observation.source_revision,
                    observation.lease_id,
                    observation.lease_active,
                )
            ):
                raise ValueError("Oracle SCN result cannot carry Hive binding evidence")
        else:
            if observation.binding_id != binding.binding_id:
                raise ValueError("Hive binding changed before exact profile results completed")
            if observation.source_revision != binding.source_revision:
                raise ValueError("Hive source changed before exact profile results completed")
            if binding.kind == "manifest-lease":
                if observation.lease_id != binding.lease_id or observation.lease_active is not True:
                    raise ValueError("Hive manifest lease was not held through result completion")
                lease_expires_at = binding.lease_expires_at
                if lease_expires_at is None or observation.observed_at >= lease_expires_at:
                    raise ValueError("Hive manifest lease expired before result completion")
            elif observation.lease_id is not None or observation.lease_active is not None:
                raise ValueError(f"{binding.kind} results cannot carry manifest lease evidence")

        return ValidatedProfileResult._validated(
            plan=self,
            observation=observation,
            facts=facts,
        )


class SourceProfiler(ABC):
    """Plan exact source-side aggregates behind one provider-neutral interface.

    Args:
        config (ExactProfileConfig | None): Validated SQL batch and result-size
            settings. Defaults preserve exact calculations while returning ten
            top values of at most 256 characters each.
        clock (Callable[[], datetime] | None): UTC-aware planning clock used to
            validate snapshot evidence and manifest-lease expiry. Defaults to
            the current UTC time.
    """

    provider: str
    dialect: str
    snapshot_kinds: frozenset[SnapshotKind]

    def __init__(
        self,
        config: ExactProfileConfig | None = None,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.config = ExactProfileConfig() if config is None else config
        if not isinstance(self.config, ExactProfileConfig):
            raise TypeError("config must be an ExactProfileConfig")
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable")
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def contract(self, column: ProfileColumn) -> ColumnProfileContract:
        """Return the exact metric contract for one reflected column.

        Args:
            column (ProfileColumn): Reflected source column.

        Returns:
            ColumnProfileContract: Supported and explicitly unsupported metrics.
        """
        if not isinstance(column, ProfileColumn):
            raise TypeError("column must be a ProfileColumn")
        return self._contract(column, "c000")

    def plan(
        self,
        table: ProfileTable,
        snapshot: SourceSnapshot,
        *,
        version_id: str,
    ) -> ExactProfilePlan:
        """Plan all exact aggregates for one table at one immutable snapshot.

        Args:
            table (ProfileTable): Credential-free source table metadata.
            snapshot (SourceSnapshot): Fixed source snapshot shared by every
                emitted statement.
            version_id (str): Already-created profile-job version.

        Returns:
            ExactProfilePlan: Ordered SQL batches and their metric/result contract.

        Raises:
            TypeError: If either input has the wrong contract type.
            ValueError: If table qualification or snapshot kind is incompatible
                with this provider.
        """
        if not isinstance(table, ProfileTable):
            raise TypeError("table must be a ProfileTable")
        if not isinstance(snapshot, SourceSnapshot):
            raise TypeError("snapshot must be a SourceSnapshot")
        version = _job_version(version_id)
        self._validate_table(table)
        if snapshot.kind not in self.snapshot_kinds:
            choices = ", ".join(sorted(self.snapshot_kinds))
            raise ValueError(f"{self.provider} requires snapshot kind: {choices}")

        planned_at = _utc(self._clock(), field="clock result")
        self._validate_snapshot(table, snapshot, planned_at)
        relation, relation_binds = self._relation(table, snapshot)
        contracts = tuple(
            self._contract(column, f"c{index:03d}")
            for index, column in enumerate(table.columns)
        )
        aggregate_batches = _chunks(contracts, self.config.aggregate_batch_size) or ((),)
        top_contracts = tuple(
            contract for contract in contracts if contract.metric("top_k").status == "exact"
        )
        top_batches = _chunks(top_contracts, self.config.top_k_batch_size)

        queries: list[ProfileQuery] = []
        for index, raw_batch in enumerate(aggregate_batches, start=1):
            batch = tuple(raw_batch)
            queries.append(
                self._aggregate_query(
                    table,
                    snapshot,
                    relation,
                    relation_binds,
                    batch,
                    version_id=version,
                    batch_index=index,
                    batch_count=len(aggregate_batches),
                )
            )
        for index, raw_batch in enumerate(top_batches, start=1):
            batch = tuple(raw_batch)
            queries.append(
                self._top_k_query(
                    table,
                    snapshot,
                    relation,
                    relation_binds,
                    batch,
                    version_id=version,
                    batch_index=index,
                    batch_count=len(top_batches),
                )
            )

        return ExactProfilePlan(
            version_id=version,
            provider=self.provider,
            dialect=self.dialect,
            table=table,
            snapshot=snapshot,
            planned_at=planned_at,
            row_count_field="row_count",
            columns=contracts,
            queries=tuple(queries),
            partition_columns=tuple(column.name for column in table.columns if column.is_partition),
        )

    def _metadata(
        self,
        table: ProfileTable,
        snapshot: SourceSnapshot,
        relation: str,
        *,
        version_id: str,
        batch_index: int,
        batch_count: int,
    ) -> QueryMetadata:
        binding = snapshot.hive_binding
        return QueryMetadata(
            version_id=version_id,
            source_id=table.source_id,
            provider=self.provider,
            dialect=self.dialect,
            relation=relation,
            snapshot_kind=snapshot.kind,
            snapshot_id=snapshot.snapshot_id,
            snapshot_enforcement=self._enforcement(snapshot),
            scope_digest=snapshot.scope_digest,
            binding_id=None if binding is None else binding.binding_id,
            source_revision=None if binding is None else binding.source_revision,
            batch_index=batch_index,
            batch_count=batch_count,
        )

    def _aggregate_query(
        self,
        table: ProfileTable,
        snapshot: SourceSnapshot,
        relation: str,
        relation_binds: tuple[QueryBind, ...],
        batch: tuple[ColumnProfileContract, ...],
        *,
        version_id: str,
        batch_index: int,
        batch_count: int,
    ) -> ProfileQuery:
        expressions = [
            f'COUNT(*) AS {quote_identifier("row_count", dialect=self.dialect)}'
        ]
        fields = ["row_count"]
        for contract in batch:
            column = quote_identifier(
                contract.column.name,
                dialect=self.dialect,
            )
            key = contract.key
            expressions.extend(
                (
                    f'COUNT({column}) AS {quote_identifier(key + "_non_null_count", dialect=self.dialect)}',
                    f'COUNT(*) - COUNT({column}) AS {quote_identifier(key + "_null_count", dialect=self.dialect)}',
                )
            )
            fields.extend((key + "_non_null_count", key + "_null_count"))
            metric_functions: tuple[tuple[MetricName, str], ...] = (
                ("distinct_count", "COUNT(DISTINCT {column})"),
                ("min", "MIN({column})"),
                ("max", "MAX({column})"),
            )
            for metric, function in metric_functions:
                metric_contract = contract.metric(metric)
                if metric_contract.status == "exact":
                    expression = function.format(column=column)
                    field = metric_contract.result_fields[0]
                    expressions.append(
                        f"{expression} AS {quote_identifier(field, dialect=self.dialect)}"
                    )
                    fields.append(field)
        rendered = ",\n  ".join(expressions)
        sql = f"SELECT\n  {rendered}\nFROM {relation}"
        return ProfileQuery(
            query_id=f"aggregate-{batch_index:04d}",
            kind="aggregate",
            sql=sql,
            binds=relation_binds,
            columns=tuple(contract.column.name for contract in batch),
            result_fields=tuple(fields),
            metadata=self._metadata(
                table,
                snapshot,
                relation,
                version_id=version_id,
                batch_index=batch_index,
                batch_count=batch_count,
            ),
        )

    def _top_k_query(
        self,
        table: ProfileTable,
        snapshot: SourceSnapshot,
        relation: str,
        relation_binds: tuple[QueryBind, ...],
        batch: tuple[ColumnProfileContract, ...],
        *,
        version_id: str,
        batch_index: int,
        batch_count: int,
    ) -> ProfileQuery:
        metric_key = quote_identifier("metric_key", dialect=self.dialect)
        value_text = quote_identifier("value_text", dialect=self.dialect)
        value_count = quote_identifier("value_count", dialect=self.dialect)
        value_rank = quote_identifier("value_rank", dialect=self.dialect)
        value = quote_identifier("value", dialect=self.dialect)
        value_truncated = quote_identifier(
            "value_truncated",
            dialect=self.dialect,
        )
        key_cases: list[str] = []
        text_cases: list[str] = []
        grouping_sets: list[str] = []
        binds = list(relation_binds)
        columns = tuple(
            quote_identifier(contract.column.name, dialect=self.dialect)
            for contract in batch
        )
        for index, (contract, column) in enumerate(zip(batch, columns)):
            grouping_args, grouping_mask = self._grouping(columns, index)
            mask_name = f"grouping_mask_{index}"
            key_name = f"metric_key_{index}"
            condition = f"GROUPING({grouping_args}) = :{mask_name}"
            binds.extend(
                (
                    QueryBind(mask_name, grouping_mask),
                    QueryBind(key_name, contract.key),
                )
            )
            key_cases.append(f"WHEN {condition} THEN :{key_name}")
            text_cases.append(
                f"WHEN {condition} THEN {self._value_text(contract.column)}"
            )
            grouping_sets.append(f"({column})")

        key_case = "\n      ".join(key_cases)
        text_case = "\n      ".join(text_cases)
        sets = ", ".join(grouping_sets)
        binds.extend(
            (
                QueryBind("max_value_chars", self.config.max_value_chars),
                QueryBind("top_k", self.config.top_k),
            )
        )
        sql = f"""WITH grouped AS (
  SELECT
    CASE
      {key_case}
    END AS {metric_key},
    CASE
      {text_case}
    END AS {value_text},
    COUNT(*) AS {value_count}
  FROM {relation}
  GROUP BY GROUPING SETS ({sets})
), ranked AS (
  SELECT
    {metric_key},
    {value_text},
    {value_count},
    ROW_NUMBER() OVER (
      PARTITION BY {metric_key}
      ORDER BY {value_count} DESC, {value_text} ASC
    ) AS {value_rank}
  FROM grouped
  WHERE {value_text} IS NOT NULL
)
SELECT
  {metric_key},
  SUBSTR({value_text}, 1, :max_value_chars) AS {value},
  {value_count},
  {value_rank},
  CASE WHEN LENGTH({value_text}) > :max_value_chars THEN 1 ELSE 0 END AS {value_truncated}
FROM ranked
WHERE {value_rank} <= :top_k
ORDER BY {metric_key}, {value_rank}"""
        return ProfileQuery(
            query_id=f"top-k-{batch_index:04d}",
            kind="top-k",
            sql=sql,
            binds=tuple(binds),
            columns=tuple(contract.column.name for contract in batch),
            result_fields=(
                "metric_key",
                "value",
                "value_count",
                "value_rank",
                "value_truncated",
            ),
            metadata=self._metadata(
                table,
                snapshot,
                relation,
                version_id=version_id,
                batch_index=batch_index,
                batch_count=batch_count,
            ),
        )

    def _metrics(
        self,
        key: str,
        *,
        distinct: bool,
        extrema: bool,
        top_k: bool,
        reason: str | None,
    ) -> tuple[MetricContract, ...]:
        def scalar(name: MetricName, supported: bool, suffix: str) -> MetricContract:
            return MetricContract(
                name=name,
                status="exact" if supported else "unsupported",
                result_fields=(key + suffix,) if supported else (),
                reason=None if supported else reason,
            )

        return (
            scalar("non_null_count", True, "_non_null_count"),
            scalar("null_count", True, "_null_count"),
            scalar("distinct_count", distinct, "_distinct_count"),
            scalar("min", extrema, "_min"),
            scalar("max", extrema, "_max"),
            MetricContract(
                name="top_k",
                status="exact" if top_k else "unsupported",
                result_fields=(
                    "metric_key",
                    "value",
                    "value_count",
                    "value_rank",
                    "value_truncated",
                )
                if top_k
                else (),
                reason=None if top_k else reason,
            ),
        )

    @abstractmethod
    def _validate_table(self, table: ProfileTable) -> None:
        """Validate provider-specific table qualification."""

    @abstractmethod
    def _validate_snapshot(
        self,
        table: ProfileTable,
        snapshot: SourceSnapshot,
        planned_at: datetime,
    ) -> None:
        """Validate provider snapshot evidence at the planning boundary."""

    @abstractmethod
    def _relation(
        self,
        table: ProfileTable,
        snapshot: SourceSnapshot,
    ) -> tuple[str, tuple[QueryBind, ...]]:
        """Render the fixed source relation and dynamic execution binds."""

    @abstractmethod
    def _enforcement(self, snapshot: SourceSnapshot) -> SnapshotEnforcement:
        """Return the concrete snapshot-enforcement route."""

    @abstractmethod
    def _contract(self, column: ProfileColumn, key: str) -> ColumnProfileContract:
        """Build one provider-specific metric contract."""

    @abstractmethod
    def _value_text(self, column: ProfileColumn) -> str:
        """Render a lossless display expression after native exact grouping."""

    @abstractmethod
    def _grouping(self, columns: tuple[str, ...], index: int) -> tuple[str, int]:
        """Return grouping arguments and the active-set bit mask."""


class OracleProfiler(SourceProfiler):
    """Plan exact Oracle aggregates against one fixed Flashback Query SCN.

    Args:
        config (ExactProfileConfig | None): Exact query batching and bounded
            top-value result settings.
        clock (Callable[[], datetime] | None): UTC-aware planning clock.
    """

    provider = "oracle"
    dialect = "oracle"
    snapshot_kinds: frozenset[SnapshotKind] = frozenset({"oracle-scn"})

    def _validate_table(self, table: ProfileTable) -> None:
        if table.catalog is not None:
            raise ValueError("Oracle profile tables cannot declare a catalog")
        if any(column.is_partition for column in table.columns):
            raise ValueError("Oracle profile columns cannot be marked as Hive partitions")

    def _validate_snapshot(
        self,
        table: ProfileTable,
        snapshot: SourceSnapshot,
        planned_at: datetime,
    ) -> None:
        del table, planned_at
        if not snapshot.snapshot_id.isascii() or not snapshot.snapshot_id.isdecimal():
            raise ValueError("Oracle snapshot_id must be a decimal SCN")

    def _relation(
        self,
        table: ProfileTable,
        snapshot: SourceSnapshot,
    ) -> tuple[str, tuple[QueryBind, ...]]:
        return (
            f"{table.identifier.to_sql(self.dialect)} AS OF SCN :snapshot_scn",
            (QueryBind("snapshot_scn", int(snapshot.snapshot_id)),),
        )

    def _enforcement(self, snapshot: SourceSnapshot) -> SnapshotEnforcement:
        del snapshot
        return "oracle-flashback-scn"

    def _contract(self, column: ProfileColumn, key: str) -> ColumnProfileContract:
        dtype = " ".join(column.data_type.upper().split())
        scalar = bool(
            _ORACLE_NUMBER_RE.match(dtype)
            or _ORACLE_TEXT_RE.match(dtype)
            or dtype == "DATE"
            or dtype.startswith("TIMESTAMP")
            or dtype.startswith("INTERVAL")
            or _ORACLE_RAW_RE.match(dtype)
            or _ORACLE_ROWID_RE.match(dtype)
        )
        orderable = bool(
            _ORACLE_NUMBER_RE.match(dtype)
            or _ORACLE_TEXT_RE.match(dtype)
            or dtype == "DATE"
            or dtype.startswith("TIMESTAMP")
            or dtype.startswith("INTERVAL")
        )
        if _ORACLE_LOB_RE.match(dtype):
            reason = f"Oracle {column.data_type} has no safe exact DISTINCT, extrema, or GROUP BY contract"
        elif not scalar:
            reason = f"Oracle type {column.data_type} is not in the exact scalar metric contract"
        elif not orderable:
            reason = f"Oracle type {column.data_type} is groupable but has no exact MIN/MAX contract"
        else:
            reason = None
        metrics = self._metrics(
            key,
            distinct=scalar,
            extrema=orderable,
            top_k=scalar,
            reason=reason,
        )
        semantics = ["Oracle empty strings have NULL semantics and are included in null_count."]
        if scalar:
            semantics.append(
                f"Top-K excludes NULL and returns unmasked source values, truncated only after "
                f"{self.config.max_value_chars} characters."
            )
        if _ORACLE_NUMBER_RE.match(dtype):
            semantics.append(
                "NUMBER precision stays native for extrema and grouping; top values use locale-stable TM9 text."
            )
        if dtype == "DATE":
            semantics.append("DATE top values preserve seconds and carry no timezone.")
        elif dtype.startswith("TIMESTAMP") and "TIME ZONE" in dtype:
            semantics.append("Timezone-aware TIMESTAMP top values are normalized to UTC with nanosecond text precision.")
        elif dtype.startswith("TIMESTAMP"):
            semantics.append("Timezone-naive TIMESTAMP top values preserve nine fractional-second digits.")
        return ColumnProfileContract(
            key=key,
            column=column,
            metrics=metrics,
            semantics=tuple(semantics),
        )

    def _value_text(self, column: ProfileColumn) -> str:
        dtype = " ".join(column.data_type.upper().split())
        value = quote_identifier(column.name, dialect=self.dialect)
        if _ORACLE_NUMBER_RE.match(dtype):
            return f"TO_CHAR({value}, 'TM9', 'NLS_NUMERIC_CHARACTERS=''.,''')"
        if dtype == "DATE":
            return f"TO_CHAR({value}, 'YYYY-MM-DD\"T\"HH24:MI:SS')"
        if dtype.startswith("TIMESTAMP") and "TIME ZONE" in dtype:
            return f"TO_CHAR(SYS_EXTRACT_UTC({value}), 'YYYY-MM-DD\"T\"HH24:MI:SS.FF9\"Z\"')"
        if dtype.startswith("TIMESTAMP"):
            return f"TO_CHAR({value}, 'YYYY-MM-DD\"T\"HH24:MI:SS.FF9')"
        if _ORACLE_RAW_RE.match(dtype):
            return f"RAWTOHEX({value})"
        if _ORACLE_TEXT_RE.match(dtype):
            return value
        return f"TO_CHAR({value})"

    def _grouping(self, columns: tuple[str, ...], index: int) -> tuple[str, int]:
        return columns[index], 0


class HiveProfiler(SourceProfiler):
    """Plan exact Trino SQL over one externally frozen Hive snapshot.

    Args:
        config (ExactProfileConfig | None): Exact query batching and bounded
            top-value result settings.
        clock (Callable[[], datetime] | None): UTC-aware planning clock used to
            reject an expired manifest lease.
    """

    provider = "trino-hive"
    dialect = "trino"
    snapshot_kinds: frozenset[SnapshotKind] = frozenset({"hive-snapshot", "frozen-manifest"})

    def _validate_table(self, table: ProfileTable) -> None:
        if table.catalog is None or table.schema is None:
            raise ValueError("Trino-Hive profile tables require catalog and schema")

    def _validate_snapshot(
        self,
        table: ProfileTable,
        snapshot: SourceSnapshot,
        planned_at: datetime,
    ) -> None:
        binding = snapshot.hive_binding
        if binding is None:
            raise ValueError("Hive exact planning requires a verified snapshot binding")
        if binding.source_relation != SnapshotRelation.from_table(table):
            raise ValueError("Hive snapshot binding source_relation does not match the profile table")
        if binding.verified_at > planned_at:
            raise ValueError("Hive snapshot binding verification cannot be in the future")
        if binding.kind == "manifest-lease":
            lease_expires_at = binding.lease_expires_at
            if lease_expires_at is None or planned_at >= lease_expires_at:
                raise ValueError("Hive manifest lease must be active when exact planning starts")

    def _relation(
        self,
        table: ProfileTable,
        snapshot: SourceSnapshot,
    ) -> tuple[str, tuple[QueryBind, ...]]:
        del table
        binding = snapshot.hive_binding
        if binding is None:
            raise ValueError("Hive exact planning requires a verified snapshot binding")
        relation = binding.query_relation.to_sql()
        if binding.kind == "time-travel":
            version_value = binding.version_value
            if version_value is None:
                raise ValueError("time-travel binding has no executable version_value")
            return (
                f"{relation} FOR VERSION AS OF :snapshot_version",
                (QueryBind("snapshot_version", version_value),),
            )
        return relation, ()

    def _enforcement(self, snapshot: SourceSnapshot) -> SnapshotEnforcement:
        binding = snapshot.hive_binding
        if binding is None:
            raise ValueError("Hive exact planning requires a verified snapshot binding")
        return {
            "immutable-relation": "hive-immutable-relation",
            "time-travel": "hive-time-travel",
            "manifest-lease": "hive-manifest-lease",
        }[binding.kind]

    def _contract(self, column: ProfileColumn, key: str) -> ColumnProfileContract:
        dtype = " ".join(column.data_type.upper().split())
        complex_type = bool(_HIVE_COMPLEX_RE.match(dtype))
        scalar = bool(
            _HIVE_NUMBER_RE.match(dtype)
            or _HIVE_TEXT_RE.match(dtype)
            or dtype in {"BOOLEAN", "DATE"}
            or dtype.startswith("TIMESTAMP")
            or dtype.startswith("TIME")
            or _HIVE_BINARY_RE.match(dtype)
        )
        orderable = bool(
            _HIVE_NUMBER_RE.match(dtype)
            or _HIVE_TEXT_RE.match(dtype)
            or dtype == "DATE"
            or dtype.startswith("TIMESTAMP")
            or dtype.startswith("TIME")
        )
        if complex_type:
            reason = f"Hive complex type {column.data_type} has no portable exact DISTINCT, extrema, or GROUP BY contract"
        elif not scalar:
            reason = f"Hive type {column.data_type} is not in the Trino exact scalar metric contract"
        elif not orderable:
            reason = f"Hive type {column.data_type} is groupable but has no portable exact MIN/MAX contract"
        else:
            reason = None
        metrics = self._metrics(
            key,
            distinct=scalar,
            extrema=orderable,
            top_k=scalar,
            reason=reason,
        )
        semantics = ["All aggregates use Trino semantics over the externally fixed Hive view."]
        if scalar:
            semantics.append(
                f"Top-K excludes NULL and returns unmasked source values, truncated only after "
                f"{self.config.max_value_chars} characters."
            )
        if column.is_partition:
            semantics.append("Partition values are aggregated across the complete frozen partition manifest.")
        if _HIVE_NUMBER_RE.match(dtype):
            semantics.append("Numeric precision stays native for extrema and grouping; text conversion occurs after grouping.")
        if dtype.startswith("TIMESTAMP"):
            semantics.append("Timestamp top values retain Trino's explicit timezone representation when present.")
        return ColumnProfileContract(
            key=key,
            column=column,
            metrics=metrics,
            semantics=tuple(semantics),
        )

    def _value_text(self, column: ProfileColumn) -> str:
        dtype = " ".join(column.data_type.upper().split())
        value = quote_identifier(column.name, dialect=self.dialect)
        if _HIVE_BINARY_RE.match(dtype):
            return f"TO_HEX({value})"
        return f"CAST({value} AS VARCHAR)"

    def _grouping(self, columns: tuple[str, ...], index: int) -> tuple[str, int]:
        args = ", ".join(columns)
        mask = (1 << len(columns)) - 1 - (1 << (len(columns) - index - 1))
        return args, mask
