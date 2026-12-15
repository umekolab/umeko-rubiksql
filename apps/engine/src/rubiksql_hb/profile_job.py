"""Versioned exact-profile jobs with capability-based publication.

The module is deliberately provider-neutral. Oracle and Hive adapters establish a
stable source snapshot and produce compact artifacts; the logical main backend owns
the durable run plus active-version pointer; the logical vector backend proves that
the same version is queryable. No source connection configuration or raw business
row belongs in this model.
"""

from __future__ import annotations

__all__ = [
    "ActiveProfilePointer",
    "ArtifactManifest",
    "ColumnProfileRecord",
    "ColumnStage",
    "column_records_digest",
    "ExactProfileJob",
    "InMemoryProfileRepository",
    "InMemoryVectorSink",
    "ProfileConflictError",
    "ProfileFailureCode",
    "ProfileJobError",
    "ProfileManifest",
    "ProfilePublicationError",
    "ProfileRepository",
    "ProfileRun",
    "ProfileSourceEvidenceVerifier",
    "ProfileState",
    "ProfileStore",
    "ProfileTransitionError",
    "ProfileValidationError",
    "ProfileVectorSink",
    "PublicationAction",
    "PublicationEvent",
    "SourceSnapshot",
    "SourceScanEvidence",
    "StateEvent",
    "ValidationCheck",
    "ValidationReport",
]

import hashlib
import json
import math
import re
import threading
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from typing import Protocol, cast

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Engine,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    and_,
    func,
    inspect,
    insert,
    select,
    text,
    update,
)
from sqlalchemy.exc import IntegrityError

from .identifiers import ColumnIdentifier, RelationIdentifier
from .redaction import contains_secret_assignment


class ProfileState(StrEnum):
    """Closed lifecycle states for one exact-profile version."""

    BUILDING = "BUILDING"
    SNAPSHOT_FIXED = "SNAPSHOT_FIXED"
    FULL_SCAN = "FULL_SCAN"
    FACTS_READY = "FACTS_READY"
    LLM_PROFILE = "LLM_PROFILE"
    MAIN_READY = "MAIN_READY"
    VECTOR_READY = "VECTOR_READY"
    VALIDATED = "VALIDATED"
    ACTIVE = "ACTIVE"
    FAILED = "FAILED"


class ProfileFailureCode(StrEnum):
    """Closed, credential-free reasons persisted for failed profile versions."""

    BATCH_EXECUTION_FAILED = "PROFILE_BATCH_FAILED"
    SOURCE_VALIDATION_FAILED = "SOURCE_VALIDATION_FAILED"
    MAIN_PUBLICATION_FAILED = "MAIN_PUBLICATION_FAILED"
    VECTOR_PUBLICATION_FAILED = "VECTOR_PUBLICATION_FAILED"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    ACTIVATION_FAILED = "ACTIVATION_FAILED"


class PublicationAction(StrEnum):
    """Audited active-pointer operations."""

    ACTIVATE = "activate"
    ROLLBACK = "rollback"


PIPELINE_STATES: tuple[ProfileState, ...] = (
    ProfileState.BUILDING,
    ProfileState.SNAPSHOT_FIXED,
    ProfileState.FULL_SCAN,
    ProfileState.FACTS_READY,
    ProfileState.LLM_PROFILE,
    ProfileState.MAIN_READY,
    ProfileState.VECTOR_READY,
    ProfileState.VALIDATED,
    ProfileState.ACTIVE,
)
REQUIRED_VALIDATION_CHECKS = frozenset(
    {
        "source_coverage",
        "snapshot_consistency",
        "fact_invariants",
        "main_vector_reconciliation",
        "llm_profile_integrity",
    }
)
_VALIDATION_DETAIL_ALLOWLIST = {
    "source_coverage": frozenset(
        {
            "source_coverage passed",
            "source_coverage failed",
            "every planned aggregate query and manifest column is covered",
        }
    ),
    "snapshot_consistency": frozenset(
        {
            "snapshot_consistency passed",
            "snapshot_consistency failed",
            "snapshot, scope, plan, and provider evidence reconcile",
        }
    ),
    "fact_invariants": frozenset(
        {
            "fact_invariants passed",
            "fact_invariants failed",
            "bounded deterministic column facts and digests reconcile",
        }
    ),
    "main_vector_reconciliation": frozenset(
        {
            "main_vector_reconciliation passed",
            "main_vector_reconciliation failed",
            "logical main/vector artifacts and queryability reconcile",
        }
    ),
    "llm_profile_integrity": frozenset(
        {
            "llm_profile_integrity passed",
            "llm_profile_integrity failed",
            "deterministic description artifact is schema- and fact-valid; no LLM invoked",
        }
    ),
}
MAX_METRICS_BYTES = 64 * 1024
MAX_PROFILE_TEXT_CHARS = 16 * 1024
MAX_METRIC_VALUE_CHARS = 1_024
MAX_SOURCE_NAME_CHARS = 255
MAX_DATA_TYPE_CHARS = 4_095
MAX_FACT_DIGEST_CHARS = 512
MAX_TOP_K = 10
_COUNT_METRICS = frozenset(
    {"row_count", "non_null_count", "null_count", "distinct_count", "ndv", "min_length", "max_length"}
)
_NUMBER_METRICS = frozenset({"avg_length"})
_SCALAR_METRICS = frozenset({"min", "max"})
_STRUCTURED_METRICS = frozenset({"top_k", "type_counts", "unsupported"})
_ALLOWED_METRICS = _COUNT_METRICS | _NUMBER_METRICS | _SCALAR_METRICS | _STRUCTURED_METRICS
_FORBIDDEN_METRIC_KEYS = frozenset(
    {"raw_rows", "rows", "password", "passwd", "pwd", "token", "secret", "api_key", "access_token", "dsn"}
)
_NEXT_STATE = dict(zip(PIPELINE_STATES, PIPELINE_STATES[1:]))
_STATE_INDEX = {state: index for index, state in enumerate(PIPELINE_STATES)}
_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,254}$")
_DSN_RE = re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://\S+")


class ProfileJobError(RuntimeError):
    """Base error for an exact-profile lifecycle operation."""


class ProfileTransitionError(ProfileJobError):
    """Raised when a caller attempts to skip or resume after a terminal phase."""


class ProfileConflictError(ProfileJobError):
    """Raised when a durable compare-and-set detects a concurrent writer."""


class ProfileValidationError(ProfileJobError):
    """Raised after an invalid report moves the candidate version to `FAILED`."""


class ProfilePublicationError(ProfileJobError):
    """Raised when a version cannot be activated or rolled back safely."""


def _text(value: object, *, field: str, token: bool = False) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string, got {type(value).__name__}")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field} cannot be empty")
    if any(char in normalized for char in ("\x00", "\r", "\n")):
        raise ValueError(f"{field} cannot contain control characters")
    if _DSN_RE.search(normalized) or contains_secret_assignment(normalized):
        raise ValueError(f"{field} cannot contain a DSN or credential")
    if token and not _TOKEN_RE.fullmatch(normalized):
        raise ValueError(f"{field} must be a credential-safe identifier")
    return normalized


def _texts(values: Iterable[str], *, field: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{field} must be an iterable of strings")
    normalized = tuple(_text(value, field=field) for value in values)
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"{field} cannot contain duplicates")
    return normalized


def _utc(value: datetime, *, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _failure_code(value: object) -> ProfileFailureCode:
    if not isinstance(value, ProfileFailureCode):
        raise TypeError("failure must be a ProfileFailureCode")
    return value


def _validation_detail(name: str, passed: bool, value: object) -> str:
    """Keep only fixed validation prose or a status derived from a safe check id."""

    if not isinstance(value, str):
        raise TypeError("validation check detail must be a string")
    normalized = value.strip()
    if not normalized:
        raise ValueError("validation check detail cannot be empty")
    fallback = f"{name} {'passed' if passed else 'failed'}"
    if normalized in _VALIDATION_DETAIL_ALLOWLIST.get(name, frozenset()):
        return normalized
    return fallback


def _metric_scalar(value: object, *, field: str) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field} must be finite")
        return
    if isinstance(value, str):
        if len(value) > MAX_METRIC_VALUE_CHARS:
            raise ValueError(f"{field} cannot exceed {MAX_METRIC_VALUE_CHARS} characters")
        if "\x00" in value:
            raise ValueError(f"{field} cannot contain NUL characters")
        return
    raise TypeError(f"{field} must be a JSON scalar")


def _metric_count(value: object, *, field: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")


def _validate_metrics(metrics: dict[str, object]) -> None:
    unknown = set(metrics) - _ALLOWED_METRICS
    forbidden = {name for name in metrics if name.casefold() in _FORBIDDEN_METRIC_KEYS}
    if forbidden:
        raise ValueError(f"metrics_json cannot contain raw-row or credential fields: {', '.join(sorted(forbidden))}")
    if unknown:
        raise ValueError(f"metrics_json contains unsupported metrics: {', '.join(sorted(unknown))}")
    for name in _COUNT_METRICS & metrics.keys():
        _metric_count(metrics[name], field=name)
    for name in _NUMBER_METRICS & metrics.keys():
        value = metrics[name]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
    for name in _SCALAR_METRICS & metrics.keys():
        _metric_scalar(metrics[name], field=name)

    top_k = metrics.get("top_k")
    if top_k is not None:
        if not isinstance(top_k, list) or len(top_k) > MAX_TOP_K:
            raise ValueError(f"top_k must be a list of at most {MAX_TOP_K} values")
        for index, item in enumerate(top_k):
            if not isinstance(item, dict) or set(item) != {"value", "count"}:
                raise ValueError("top_k items must contain exactly value and count")
            _metric_scalar(item["value"], field=f"top_k[{index}].value")
            _metric_count(item["count"], field=f"top_k[{index}].count")

    type_counts = metrics.get("type_counts")
    if type_counts is not None:
        if not isinstance(type_counts, dict) or len(type_counts) > 64:
            raise ValueError("type_counts must be an object with at most 64 entries")
        for dtype, count in type_counts.items():
            _text(dtype, field="type_counts key")
            _metric_count(count, field=f"type_counts[{dtype!r}]")

    unsupported = metrics.get("unsupported")
    if unsupported is not None:
        if not isinstance(unsupported, list) or len(unsupported) > 32:
            raise ValueError("unsupported must be a list of at most 32 metric names")
        for value in unsupported:
            _text(value, field="unsupported metric", token=True)

    row_count = metrics.get("row_count")
    null_count = metrics.get("null_count")
    non_null_count = metrics.get("non_null_count")
    distinct_count = metrics.get("distinct_count", metrics.get("ndv"))
    if all(isinstance(value, int) for value in (row_count, null_count, non_null_count)):
        if cast(int, null_count) + cast(int, non_null_count) != row_count:
            raise ValueError("null_count + non_null_count must equal row_count")
    if isinstance(distinct_count, int) and isinstance(non_null_count, int) and distinct_count > non_null_count:
        raise ValueError("distinct_count cannot exceed non_null_count")


@dataclass(frozen=True, slots=True)
class ProfileManifest:
    """Declare the exact source scope for one version.

    Args:
        source_id (str): Credential-safe logical source identifier.
        relations (tuple[str, ...]): Fully qualified relations included in the run.
        columns (tuple[str, ...]): Fully qualified columns included in the run.
        schema_digest (str): Stable digest of the reflected source schema and scope.
        require_llm_validation (bool): Whether every staged description must pass
            the LLM schema and fact-consistency checks. Defaults to strict mode.
    """

    source_id: str
    relations: tuple[str, ...]
    columns: tuple[str, ...]
    schema_digest: str
    require_llm_validation: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_id", _text(self.source_id, field="source_id", token=True))
        relations = tuple(
            RelationIdentifier.from_stable_id(value).stable_id
            for value in _texts(self.relations, field="relations")
        )
        columns = tuple(
            ColumnIdentifier.from_stable_id(value).stable_id
            for value in _texts(self.columns, field="columns")
        )
        if len(relations) != len(set(relations)):
            raise ValueError("relations cannot contain canonical duplicates")
        if len(columns) != len(set(columns)):
            raise ValueError("columns cannot contain canonical duplicates")
        object.__setattr__(self, "relations", relations)
        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "schema_digest", _text(self.schema_digest, field="schema_digest", token=True))
        if not isinstance(self.require_llm_validation, bool):
            raise TypeError("require_llm_validation must be a bool")
        if not self.relations:
            raise ValueError("relations cannot be empty")
        if len(self.relations) != 1:
            raise ValueError(
                "Phase-1 profile manifests require exactly one relation; "
                "composite publication is deferred"
            )
        if not self.columns:
            raise ValueError("columns cannot be empty")
        relation = RelationIdentifier.from_stable_id(self.relations[0])
        if any(
            ColumnIdentifier.from_stable_id(column).relation != relation
            for column in self.columns
        ):
            raise ValueError("manifest columns must belong to its single relation")

    @property
    def relation_ids(self) -> tuple[RelationIdentifier, ...]:
        """Return structured relation identities for this manifest."""
        return tuple(
            RelationIdentifier.from_stable_id(value) for value in self.relations
        )

    @property
    def column_ids(self) -> tuple[ColumnIdentifier, ...]:
        """Return structured column identities for this manifest."""
        return tuple(ColumnIdentifier.from_stable_id(value) for value in self.columns)


@dataclass(frozen=True, slots=True)
class SourceSnapshot:
    """Identify the immutable source view used by every exact aggregation.

    Args:
        source_id (str): Logical source identifier matching the profile manifest.
        snapshot_id (str): Oracle SCN, lake snapshot id, or frozen-file manifest id.
        strategy (str): Provider-owned snapshot strategy identifier.
        scope_digest (str): Schema/scope digest matching the profile manifest.
        fixed_at (datetime): UTC-aware time when the source view became fixed.
        binding_reference (str): Credential-safe Oracle SCN query, lake snapshot,
            or frozen-manifest lease reference.
        valid_until (datetime | None): Optional UTC expiry for a leased frozen view.
    """

    source_id: str
    snapshot_id: str
    strategy: str
    scope_digest: str
    fixed_at: datetime
    binding_reference: str
    valid_until: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_id", _text(self.source_id, field="source_id", token=True))
        object.__setattr__(self, "snapshot_id", _text(self.snapshot_id, field="snapshot_id", token=True))
        object.__setattr__(self, "strategy", _text(self.strategy, field="strategy", token=True))
        object.__setattr__(self, "scope_digest", _text(self.scope_digest, field="scope_digest", token=True))
        object.__setattr__(self, "fixed_at", _utc(self.fixed_at, field="fixed_at"))
        object.__setattr__(
            self,
            "binding_reference",
            _text(self.binding_reference, field="binding_reference", token=True),
        )
        if self.valid_until is not None:
            valid_until = _utc(self.valid_until, field="valid_until")
            if valid_until <= self.fixed_at:
                raise ValueError("valid_until must be later than fixed_at")
            object.__setattr__(self, "valid_until", valid_until)


@dataclass(frozen=True, slots=True)
class SourceScanEvidence:
    """Prove that exact aggregates came from the fixed, still-valid source view.

    Trusted Oracle/Hive profiler adapters construct this boundary only after their
    post-query snapshot/lease observation succeeds.

    Args:
        version_id (str): Candidate profile version.
        source_id (str): Logical read-only source identifier.
        snapshot_id (str): Fixed source snapshot used by every query.
        scope_digest (str): Schema/scope digest bound before scanning.
        query_ids (tuple[str, ...]): Source query/job ids covering the manifest.
        plan_digest (str): Stable digest of the exact provider query plan.
        validation_id (str): Stable id of the provider's sealed validation result.
        binding_reference (str): Binding/lease identifier matching the fixed snapshot.
        result_digest (str): Digest of the complete exact aggregate result.
        observed_at (datetime): UTC-aware post-query validation time.
        exact (bool): Whether every supported metric used exact full-data semantics.
        returns_raw_rows (bool): Whether any query returned raw source rows; must be
            `False` for publication.
        binding_valid (bool): Whether the snapshot binding or manifest lease remained
            valid through `observed_at`.
    """

    version_id: str
    source_id: str
    snapshot_id: str
    scope_digest: str
    query_ids: tuple[str, ...]
    plan_digest: str
    validation_id: str
    binding_reference: str
    result_digest: str
    observed_at: datetime
    exact: bool
    returns_raw_rows: bool
    binding_valid: bool

    def __post_init__(self) -> None:
        for field in ("version_id", "source_id", "snapshot_id", "scope_digest", "result_digest"):
            object.__setattr__(self, field, _text(getattr(self, field), field=field, token=True))
        query_ids = _texts(self.query_ids, field="query_ids")
        if not query_ids:
            raise ValueError("query_ids cannot be empty")
        object.__setattr__(self, "query_ids", query_ids)
        object.__setattr__(
            self,
            "plan_digest",
            _text(self.plan_digest, field="plan_digest", token=True),
        )
        object.__setattr__(
            self,
            "validation_id",
            _text(self.validation_id, field="validation_id", token=True),
        )
        object.__setattr__(
            self,
            "binding_reference",
            _text(self.binding_reference, field="binding_reference", token=True),
        )
        object.__setattr__(self, "observed_at", _utc(self.observed_at, field="observed_at"))
        for field in ("exact", "returns_raw_rows", "binding_valid"):
            if not isinstance(getattr(self, field), bool):
                raise TypeError(f"{field} must be a bool")


@dataclass(frozen=True, slots=True)
class ArtifactManifest:
    """Summarize a versioned build artifact without carrying source rows.

    Args:
        version_id (str): Profile version that owns the artifact.
        snapshot_id (str): Fixed source snapshot used to produce the artifact.
        item_count (int): Number of fact, description, row, or vector records.
        digest (str): Stable content digest used for reconciliation.
        references (tuple[str, ...]): Credential-safe source query or job identifiers.
    """

    version_id: str
    snapshot_id: str
    item_count: int
    digest: str
    references: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "version_id", _text(self.version_id, field="version_id", token=True))
        object.__setattr__(self, "snapshot_id", _text(self.snapshot_id, field="snapshot_id", token=True))
        if not isinstance(self.item_count, int) or isinstance(self.item_count, bool):
            raise TypeError("item_count must be an integer")
        if self.item_count < 0:
            raise ValueError("item_count cannot be negative")
        object.__setattr__(self, "digest", _text(self.digest, field="digest", token=True))
        object.__setattr__(self, "references", _texts(self.references, field="references"))


@dataclass(frozen=True, slots=True)
class ColumnProfileRecord:
    """Store one versioned column profile in logical-main staging.

    The record contains compact aggregate facts and description text only. It has no
    field for an Oracle/Hive connection, credential, raw source row, or embedding.

    Args:
        source_id (str): Logical read-only business source identifier.
        version_id (str): Profile version that owns the record.
        snapshot_id (str): Fixed source snapshot used for every metric.
        schema_name (str): Source schema containing the relation.
        table_name (str): Source relation name.
        column_name (str): Source column name.
        data_type (str): Reflected provider data type.
        metrics_json (str): JSON object containing deterministic exact statistics.
        profile_text (str): Bounded factual and LLM-authored profile description.
        fact_digest (str): Stable digest of deterministic facts.
        llm_validated (bool): Whether the LLM portion passed schema/fact checks.
    """

    source_id: str
    version_id: str
    snapshot_id: str
    schema_name: str
    table_name: str
    column_name: str
    data_type: str
    metrics_json: str
    profile_text: str
    fact_digest: str
    llm_validated: bool

    def __post_init__(self) -> None:
        for field in ("source_id", "version_id", "snapshot_id"):
            object.__setattr__(self, field, _text(getattr(self, field), field=field, token=True))
        for field in ("schema_name", "table_name", "column_name"):
            value = _text(getattr(self, field), field=field)
            if len(value) > MAX_SOURCE_NAME_CHARS:
                raise ValueError(
                    f"{field} cannot exceed {MAX_SOURCE_NAME_CHARS} characters"
                )
            object.__setattr__(self, field, value)
        data_type = _text(self.data_type, field="data_type")
        if len(data_type) > MAX_DATA_TYPE_CHARS:
            raise ValueError(
                f"data_type cannot exceed {MAX_DATA_TYPE_CHARS} characters"
            )
        object.__setattr__(self, "data_type", data_type)
        fact_digest = _text(self.fact_digest, field="fact_digest")
        if len(fact_digest) > MAX_FACT_DIGEST_CHARS:
            raise ValueError(
                f"fact_digest cannot exceed {MAX_FACT_DIGEST_CHARS} characters"
            )
        object.__setattr__(self, "fact_digest", fact_digest)
        if not isinstance(self.profile_text, str):
            raise TypeError("profile_text must be a string")
        profile_text = self.profile_text.strip()
        if not profile_text:
            raise ValueError("profile_text cannot be empty")
        if "\x00" in profile_text:
            raise ValueError("profile_text cannot contain NUL characters")
        if len(profile_text) > MAX_PROFILE_TEXT_CHARS:
            raise ValueError(f"profile_text cannot exceed {MAX_PROFILE_TEXT_CHARS} characters")
        if _DSN_RE.search(profile_text) or contains_secret_assignment(profile_text):
            raise ValueError("profile_text cannot contain a DSN or credential assignment")
        object.__setattr__(self, "profile_text", profile_text)
        if not isinstance(self.metrics_json, str):
            raise TypeError("metrics_json must be a string")
        if len(self.metrics_json.encode("utf-8")) > MAX_METRICS_BYTES:
            raise ValueError(f"metrics_json cannot exceed {MAX_METRICS_BYTES} UTF-8 bytes")
        try:
            metrics = json.loads(self.metrics_json)
        except json.JSONDecodeError:
            raise ValueError("metrics_json must contain valid JSON") from None
        if not isinstance(metrics, dict):
            raise ValueError("metrics_json must contain a JSON object")
        _validate_metrics(metrics)
        encoded = json.dumps(metrics, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        if len(encoded.encode("utf-8")) > MAX_METRICS_BYTES:
            raise ValueError(f"metrics_json cannot exceed {MAX_METRICS_BYTES} UTF-8 bytes")
        object.__setattr__(
            self,
            "metrics_json",
            encoded,
        )
        if not isinstance(self.llm_validated, bool):
            raise TypeError("llm_validated must be a bool")

    @property
    def column_id(self) -> str:
        """Stable schema-qualified column identity within the source."""
        return self.identifier.stable_id

    @property
    def relation_id(self) -> str:
        """Stable schema-qualified relation identity within the source."""
        return self.identifier.relation.stable_id

    @property
    def identifier(self) -> ColumnIdentifier:
        """Return this record's structured source column identity."""
        return ColumnIdentifier(
            relation=RelationIdentifier(
                relation=self.table_name,
                schema=self.schema_name,
            ),
            column=self.column_name,
        )


@dataclass(frozen=True, slots=True)
class ColumnStage:
    """Identify one atomically staged logical-main profile generation.

    Args:
        version_id (str): Candidate profile version.
        snapshot_id (str): Fixed source snapshot.
        generation (int): Monotonic replacement generation within the version.
        item_count (int): Exact number of staged column records.
        digest (str): Repository-computed digest of the complete ordered set.
    """

    version_id: str
    snapshot_id: str
    generation: int
    item_count: int
    digest: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "version_id", _text(self.version_id, field="version_id", token=True))
        object.__setattr__(self, "snapshot_id", _text(self.snapshot_id, field="snapshot_id", token=True))
        for field in ("generation", "item_count"):
            value = getattr(self, field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer")
        if self.generation < 1:
            raise ValueError("generation must be greater than zero")
        object.__setattr__(self, "digest", _text(self.digest, field="stage digest", token=True))

    def artifact(self) -> ArtifactManifest:
        """Return the matching logical-main artifact manifest.

        Args:
            None.

        Returns:
            ArtifactManifest: Count and digest bound to this version and snapshot.
        """

        return ArtifactManifest(
            version_id=self.version_id,
            snapshot_id=self.snapshot_id,
            item_count=self.item_count,
            digest=self.digest,
        )


@dataclass(frozen=True, slots=True)
class ValidationCheck:
    """Record one deterministic publication check.

    Args:
        name (str): One required Phase 1 check identifier.
        passed (bool): Whether the check accepted this version.
        detail (str): Credential-safe evidence or failure summary.
    """

    name: str
    passed: bool
    detail: str

    def __post_init__(self) -> None:
        name = _text(self.name, field="validation check name", token=True)
        if name not in REQUIRED_VALIDATION_CHECKS:
            raise ValueError("validation check name is not supported")
        object.__setattr__(self, "name", name)
        if not isinstance(self.passed, bool):
            raise TypeError("validation check passed must be a bool")
        object.__setattr__(
            self,
            "detail",
            _validation_detail(self.name, self.passed, self.detail),
        )


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Bind strict publication checks to one version and source snapshot.

    Args:
        version_id (str): Version validated by the report.
        snapshot_id (str): Source snapshot validated by the report.
        checked_at (datetime): UTC-aware report completion time.
        checks (tuple[ValidationCheck, ...]): Required Phase 1 checks.
    """

    version_id: str
    snapshot_id: str
    checked_at: datetime
    checks: tuple[ValidationCheck, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "version_id", _text(self.version_id, field="version_id", token=True))
        object.__setattr__(self, "snapshot_id", _text(self.snapshot_id, field="snapshot_id", token=True))
        object.__setattr__(self, "checked_at", _utc(self.checked_at, field="checked_at"))
        checks = tuple(self.checks)
        if not checks:
            raise ValueError("validation checks cannot be empty")
        names = [check.name for check in checks]
        if len(names) != len(set(names)):
            raise ValueError("validation checks cannot contain duplicate names")
        object.__setattr__(self, "checks", checks)

    @property
    def missing_checks(self) -> tuple[str, ...]:
        """Required checks absent from the report."""

        present = {check.name for check in self.checks}
        return tuple(sorted(REQUIRED_VALIDATION_CHECKS - present))

    @property
    def failed_checks(self) -> tuple[str, ...]:
        """Checks whose deterministic predicate failed."""

        return tuple(check.name for check in self.checks if not check.passed)

    @property
    def passed(self) -> bool:
        """Whether every required and supplied check passed."""

        return not self.missing_checks and not self.failed_checks


@dataclass(frozen=True, slots=True)
class StateEvent:
    """Audit one state transition.

    Args:
        from_state (ProfileState | None): Prior state, or `None` for creation.
        to_state (ProfileState): Persisted destination state.
        at (datetime): UTC-aware transition time.
        detail (str): Credential-safe phase evidence.
    """

    from_state: ProfileState | None
    to_state: ProfileState
    at: datetime
    detail: str

    def __post_init__(self) -> None:
        if self.from_state is not None and not isinstance(self.from_state, ProfileState):
            raise TypeError("from_state must be a ProfileState or None")
        if not isinstance(self.to_state, ProfileState):
            raise TypeError("to_state must be a ProfileState")
        object.__setattr__(self, "at", _utc(self.at, field="state event time"))
        object.__setattr__(self, "detail", _text(self.detail, field="state event detail"))


@dataclass(frozen=True, slots=True)
class ActiveProfilePointer:
    """Immutable identity of one logical source's published profile generation.

    `publication_epoch` starts at zero before first publication. Every successful
    activation or rollback replaces the pointer and increments its prior epoch by
    exactly one in the same atomic operation. It therefore distinguishes the two
    appearances of `v1` in a `v1 -> v2 -> v1` sequence.

    Args:
        source_id (str): Logical source that owns the pointer.
        version_id (str | None): Active immutable version, or `None` before first
            publication.
        publication_epoch (int): Non-negative monotonic pointer generation.
    """

    source_id: str
    version_id: str | None
    publication_epoch: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "source_id",
            _text(self.source_id, field="source_id", token=True),
        )
        if self.version_id is not None:
            object.__setattr__(
                self,
                "version_id",
                _text(self.version_id, field="version_id", token=True),
            )
        if (
            not isinstance(self.publication_epoch, int)
            or isinstance(self.publication_epoch, bool)
            or self.publication_epoch < 0
        ):
            raise ValueError("publication_epoch must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class PublicationEvent:
    """Audit one logical active-version switch.

    Args:
        event_id (str): Unique credential-safe event identifier.
        source_id (str): Logical source whose active pointer changed.
        action (PublicationAction): Activation or rollback operation.
        from_version_id (str | None): Previously active version, when present.
        to_version_id (str): Newly active version.
        at (datetime): UTC-aware commit time.
        retain_previous_until (datetime | None): Retention deadline for the version
            that was active before this event.
    """

    event_id: str
    source_id: str
    action: PublicationAction
    from_version_id: str | None
    to_version_id: str
    at: datetime
    retain_previous_until: datetime | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_id", _text(self.event_id, field="event_id", token=True))
        object.__setattr__(self, "source_id", _text(self.source_id, field="source_id", token=True))
        if not isinstance(self.action, PublicationAction):
            raise TypeError("publication action must be a PublicationAction")
        if self.from_version_id is not None:
            object.__setattr__(
                self,
                "from_version_id",
                _text(self.from_version_id, field="from_version_id", token=True),
            )
        object.__setattr__(self, "to_version_id", _text(self.to_version_id, field="to_version_id", token=True))
        object.__setattr__(self, "at", _utc(self.at, field="publication time"))
        if self.retain_previous_until is not None:
            retained = _utc(self.retain_previous_until, field="retain_previous_until")
            if retained <= self.at:
                raise ValueError("retain_previous_until must be later than publication time")
            object.__setattr__(self, "retain_previous_until", retained)


@dataclass(frozen=True, slots=True)
class ProfileRun:
    """Immutable, auditable snapshot of one profile build.

    Args:
        version_id (str): Unique profile version identifier.
        state (ProfileState): Current lifecycle state.
        manifest (ProfileManifest): Exact source scope for the version.
        started_at (datetime): UTC-aware creation time.
        updated_at (datetime): UTC-aware most recent transition time.
        finished_at (datetime | None): Terminal transition time.
        revision (int): Optimistic concurrency revision.
        events (tuple[StateEvent, ...]): Complete ordered state history.
        snapshot (SourceSnapshot | None): Fixed source view.
        scan_id (str | None): Source-side full-scan query or job identifier.
        facts (ArtifactManifest | None): Exact aggregate facts artifact.
        source_evidence (SourceScanEvidence | None): Provider-verified post-query
            observation bound to the exact facts artifact.
        llm_profile (ArtifactManifest | None): Validated LLM description artifact.
        main_artifact (ArtifactManifest | None): Logical-main staging artifact.
        vector_artifact (ArtifactManifest | None): Logical-vector artifact.
        validation (ValidationReport | None): Strict publication report.
        failure (ProfileFailureCode | None): Closed terminal failure code.
    """

    version_id: str
    state: ProfileState
    manifest: ProfileManifest
    started_at: datetime
    updated_at: datetime
    finished_at: datetime | None
    revision: int
    events: tuple[StateEvent, ...]
    snapshot: SourceSnapshot | None = None
    scan_id: str | None = None
    facts: ArtifactManifest | None = None
    source_evidence: SourceScanEvidence | None = None
    llm_profile: ArtifactManifest | None = None
    main_artifact: ArtifactManifest | None = None
    vector_artifact: ArtifactManifest | None = None
    validation: ValidationReport | None = None
    failure: ProfileFailureCode | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "version_id", _text(self.version_id, field="version_id", token=True))
        if not isinstance(self.state, ProfileState):
            raise TypeError("state must be a ProfileState")
        object.__setattr__(self, "started_at", _utc(self.started_at, field="started_at"))
        object.__setattr__(self, "updated_at", _utc(self.updated_at, field="updated_at"))
        if self.finished_at is not None:
            object.__setattr__(self, "finished_at", _utc(self.finished_at, field="finished_at"))
        if not isinstance(self.revision, int) or isinstance(self.revision, bool) or self.revision < 0:
            raise ValueError("revision must be a non-negative integer")
        events = tuple(self.events)
        object.__setattr__(self, "events", events)
        if self.scan_id is not None:
            object.__setattr__(self, "scan_id", _text(self.scan_id, field="scan_id", token=True))
        if self.failure is not None:
            object.__setattr__(self, "failure", _failure_code(self.failure))
        self._validate_history()
        self._validate_evidence()

    def _validate_history(self) -> None:
        if not self.events:
            raise ValueError("events cannot be empty")
        first = self.events[0]
        if first.from_state is not None or first.to_state is not ProfileState.BUILDING:
            raise ValueError("first event must create the BUILDING state")
        previous = first
        for event in self.events[1:]:
            if previous.to_state in {ProfileState.ACTIVE, ProfileState.FAILED}:
                raise ValueError("terminal states cannot have later events")
            if event.from_state is not previous.to_state:
                raise ValueError("state event history is not contiguous")
            expected = _NEXT_STATE[previous.to_state]
            if event.to_state not in {expected, ProfileState.FAILED}:
                raise ValueError(f"invalid state event {event.from_state} -> {event.to_state}")
            if event.at < previous.at:
                raise ValueError("state event times must be monotonic")
            previous = event
        if previous.to_state is not self.state:
            raise ValueError("last state event must match run state")
        if self.revision != len(self.events) - 1:
            raise ValueError("revision must equal the number of transitions")
        if self.started_at != first.at or self.updated_at != previous.at:
            raise ValueError("run timestamps must match the state event history")
        terminal = self.state in {ProfileState.ACTIVE, ProfileState.FAILED}
        if terminal and self.finished_at != self.updated_at:
            raise ValueError("terminal run must finish at its last transition")
        if not terminal and self.finished_at is not None:
            raise ValueError("non-terminal run cannot have finished_at")

    def _validate_evidence(self) -> None:
        if self.state is ProfileState.FAILED:
            if self.failure is None:
                raise ValueError("FAILED run requires a failure summary")
            reached = cast(ProfileState, self.events[-1].from_state)
        else:
            if self.failure is not None:
                raise ValueError("only FAILED runs may carry a failure summary")
            reached = self.state

        required = (
            (ProfileState.SNAPSHOT_FIXED, "snapshot", self.snapshot),
            (ProfileState.FULL_SCAN, "scan_id", self.scan_id),
            (ProfileState.FACTS_READY, "facts", self.facts),
            (ProfileState.FACTS_READY, "source_evidence", self.source_evidence),
            (ProfileState.LLM_PROFILE, "llm_profile", self.llm_profile),
            (ProfileState.MAIN_READY, "main_artifact", self.main_artifact),
            (ProfileState.VECTOR_READY, "vector_artifact", self.vector_artifact),
            (ProfileState.VALIDATED, "validation", self.validation),
        )
        for state, field, value in required:
            if _STATE_INDEX[reached] >= _STATE_INDEX[state] and value is None:
                raise ValueError(f"state {reached} requires {field}")

        if self.snapshot is not None:
            if self.snapshot.source_id != self.manifest.source_id:
                raise ValueError("snapshot source_id must match manifest source_id")
            if self.snapshot.scope_digest != self.manifest.schema_digest:
                raise ValueError("snapshot scope_digest must match manifest schema_digest")
        for artifact in (self.facts, self.llm_profile, self.main_artifact, self.vector_artifact):
            if artifact is None:
                continue
            if artifact.version_id != self.version_id:
                raise ValueError("artifact version_id must match run version_id")
            if self.snapshot is None or artifact.snapshot_id != self.snapshot.snapshot_id:
                raise ValueError("artifact snapshot_id must match the fixed source snapshot")
        if self.source_evidence is not None:
            evidence = self.source_evidence
            if evidence.version_id != self.version_id:
                raise ValueError("source evidence version_id must match run version_id")
            if evidence.source_id != self.manifest.source_id:
                raise ValueError("source evidence source_id must match manifest source_id")
            if self.snapshot is None or (
                evidence.snapshot_id != self.snapshot.snapshot_id
                or evidence.scope_digest != self.snapshot.scope_digest
                or evidence.binding_reference != self.snapshot.binding_reference
            ):
                raise ValueError("source evidence must match the fixed source snapshot")
            if self.facts is None or (
                evidence.result_digest != self.facts.digest
                or self.facts.references
                != (*evidence.query_ids, evidence.plan_digest, evidence.validation_id)
            ):
                raise ValueError("source evidence must match the exact facts artifact")
            if not evidence.exact or evidence.returns_raw_rows or not evidence.binding_valid:
                raise ValueError("source evidence must prove an exact aggregate-only bound scan")
        if self.validation is not None:
            if self.validation.version_id != self.version_id:
                raise ValueError("validation version_id must match run version_id")
            if self.snapshot is None or self.validation.snapshot_id != self.snapshot.snapshot_id:
                raise ValueError("validation snapshot_id must match the fixed source snapshot")
            if self.state is not ProfileState.FAILED and not self.validation.passed:
                raise ValueError("non-failed run cannot carry a failing validation report")


class ProfileStore(Protocol):
    """Authoritative logical-main contract for profile publication.

    Implementations must make `publish` and `rollback` transactional. Each successful
    operation must replace the active pointer with the requested version and
    `expected_active_pointer.publication_epoch + 1` in that same transaction. A
    rejected compare-and-set returns `False` without changing the run, pointer,
    retention metadata, or publication audit. `active_pointer` is required; callers do
    not fall back to a version-only read because that would reintroduce ABA races.
    """

    def create_run(self, run: ProfileRun) -> bool:
        """Insert a new run if its version is unused.

        Args:
            run (ProfileRun): Initial `BUILDING` run.

        Returns:
            bool: `True` when inserted, otherwise `False`.
        """

    def load_run(self, version_id: str) -> ProfileRun | None:
        """Load one immutable run snapshot.

        Args:
            version_id (str): Exact version identifier.

        Returns:
            ProfileRun | None: Persisted run, or `None` when absent.
        """

    def update_run(
        self,
        run: ProfileRun,
        *,
        expected_revision: int,
    ) -> bool:
        """Compare-and-set one ordinary state transition.

        Args:
            run (ProfileRun): Replacement run at `expected_revision + 1`.
            expected_revision (int): Revision that must still be persisted.
        Returns:
            bool: `True` when updated, otherwise `False`.
        """

    def active_pointer(self, source_id: str) -> ActiveProfilePointer:
        """Read the complete logical-main active pointer.

        Args:
            source_id (str): Logical source identifier.

        Returns:
            ActiveProfilePointer: Version plus monotonic publication epoch.
        """

    def active_version(self, source_id: str) -> str | None:
        """Project the version from the required complete active pointer.

        Args:
            source_id (str): Logical source identifier.

        Returns:
            str | None: Active version, or `None` before first publication.
        """

        return self.active_pointer(source_id).version_id

    def stage_columns(
        self,
        version_id: str,
        records: Iterable[ColumnProfileRecord],
    ) -> ColumnStage:
        """Atomically replace one candidate version's logical-main staging rows.

        Args:
            version_id (str): Candidate version in `LLM_PROFILE` state.
            records (Iterable[ColumnProfileRecord]): Complete column-profile batch.
        Returns:
            ColumnStage: Repository-computed generation, count, and digest.
        """

    def column_stage(self, version_id: str) -> ColumnStage | None:
        """Load the latest staged generation for a candidate version.

        Args:
            version_id (str): Exact candidate or historical version.

        Returns:
            ColumnStage | None: Current stage metadata, or `None` before staging.
        """

    def mark_main_ready(
        self,
        run: ProfileRun,
        stage: ColumnStage,
        *,
        expected_revision: int,
    ) -> bool:
        """CAS `MAIN_READY` against the same staged generation in one transaction.

        Args:
            run (ProfileRun): Replacement run transitioned to `MAIN_READY`.
            stage (ColumnStage): Exact generation/count/digest previously observed.
            expected_revision (int): Persisted run revision required for the update.
        Returns:
            bool: Whether the stage validation and transition committed atomically.
        """

    def count_columns(self, version_id: str) -> int:
        """Count staged logical-main column profiles for validation.

        Args:
            version_id (str): Exact candidate or historical version.

        Returns:
            int: Number of stored records for the version.
        """

    def read_active_columns(self, source_id: str) -> tuple[ColumnProfileRecord, ...]:
        """Read one complete version through the authoritative active pointer.

        Args:
            source_id (str): Logical business source identifier.

        Returns:
            tuple[ColumnProfileRecord, ...]: Active version records, or an empty tuple
            before first activation.
        """

    def publish(
        self,
        run: ProfileRun,
        event: PublicationEvent,
        *,
        expected_revision: int,
        expected_active_pointer: ActiveProfilePointer,
    ) -> bool:
        """Atomically persist `ACTIVE`, switch the pointer, and append its event.

        A successful transaction sets the pointer epoch to exactly
        `expected_active_pointer.publication_epoch + 1`.

        Args:
            run (ProfileRun): Candidate run transitioned to `ACTIVE`.
            event (PublicationEvent): Matching activation audit event.
            expected_revision (int): Persisted candidate revision before activation.
            expected_active_pointer (ActiveProfilePointer): Complete pointer
                identity required for CAS.
        Returns:
            bool: `True` only when the complete transaction committed.
        """

    def is_retained(self, source_id: str, version_id: str, *, at: datetime) -> bool:
        """Check whether an inactive version remains eligible for rollback.

        Args:
            source_id (str): Logical source identifier.
            version_id (str): Prior version identifier.
            at (datetime): UTC-aware rollback decision time.

        Returns:
            bool: Whether the version is retained and previously validated/active.
        """

    def rollback(
        self,
        event: PublicationEvent,
        *,
        expected_active_pointer: ActiveProfilePointer,
    ) -> bool:
        """Atomically switch to a retained version and append its audit event.

        A successful transaction sets the pointer epoch to exactly
        `expected_active_pointer.publication_epoch + 1`.

        Args:
            event (PublicationEvent): Matching rollback audit event.
            expected_active_pointer (ActiveProfilePointer): Complete pointer
                identity required for CAS.

        Returns:
            bool: `True` only when the complete transaction committed.
        """

    def list_publications(self, source_id: str) -> tuple[PublicationEvent, ...]:
        """List active-pointer changes in commit order.

        Args:
            source_id (str): Logical source identifier.

        Returns:
            tuple[PublicationEvent, ...]: Immutable publication audit history.
        """


class ProfileSourceEvidenceVerifier(Protocol):
    """Provider-owned verifier for immutable snapshot and post-query evidence.

    A public data class is not a security capability. Oracle/Hive adapters therefore
    implement this protocol and verify their own binding, lease, observation, or
    signed-result provenance before the core accepts either lifecycle boundary.
    """

    def verify_snapshot(
        self,
        version_id: str,
        manifest: ProfileManifest,
        snapshot: SourceSnapshot,
    ) -> bool:
        """Return whether the provider established this exact immutable binding."""

    def verify_scan(
        self,
        manifest: ProfileManifest,
        snapshot: SourceSnapshot,
        artifact: ArtifactManifest,
        evidence: SourceScanEvidence,
    ) -> bool:
        """Return whether post-query provider evidence authenticates the artifact."""


class ProfileVectorSink(Protocol):
    """Immutable logical-vector publication probe."""

    def is_queryable(
        self,
        version_id: str,
        *,
        expected: ArtifactManifest,
        expected_source_id: str,
        expected_column_ids: tuple[str, ...],
    ) -> bool:
        """Check that one complete version is queryable with its expected manifest.

        Args:
            version_id (str): Profile version identifier.
            expected (ArtifactManifest): Expected vector count, digest, and snapshot.
            expected_source_id (str): Source that must own every vector row.
            expected_column_ids (tuple[str, ...]): Exact manifest column identities.

        Returns:
            bool: Whether readers can query the complete expected version.
        """


class InMemoryVectorSink:
    """Deterministic process-local vector sink for contract tests and dry runs.

    Args:
        None.
    """

    def __init__(self) -> None:
        self._manifests: dict[
            str,
            tuple[ArtifactManifest, str, tuple[str, ...]],
        ] = {}

    def set_queryable(
        self,
        manifest: ArtifactManifest,
        *,
        source_id: str,
        column_ids: tuple[str, ...],
    ) -> None:
        """Seal an exact vector artifact as queryable and immutable.

        Args:
            manifest (ArtifactManifest): Complete vector artifact manifest.
            source_id (str): Source that owns the vector artifact.
            column_ids (tuple[str, ...]): Exact manifest column identities.

        Returns:
            None: A new version is sealed or an identical retry is accepted.

        Raises:
            ProfileConflictError: If the version was already sealed with different
                content or ownership metadata.
        """

        owner = _text(source_id, field="source_id", token=True)
        columns = _texts(column_ids, field="column_ids")
        if len(columns) != manifest.item_count:
            raise ValueError("column_ids must match the vector artifact item_count")
        current = self._manifests.get(manifest.version_id)
        candidate = (manifest, owner, columns)
        if current is not None and current != candidate:
            raise ProfileConflictError(
                f"vector version {manifest.version_id!r} is immutable once sealed"
            )
        self._manifests[manifest.version_id] = candidate

    def is_queryable(
        self,
        version_id: str,
        *,
        expected: ArtifactManifest,
        expected_source_id: str,
        expected_column_ids: tuple[str, ...],
    ) -> bool:
        """Check equality with the registered in-memory vector artifact.

        Args:
            version_id (str): Profile version identifier.
            expected (ArtifactManifest): Expected vector artifact manifest.
            expected_source_id (str): Source that must own the vector artifact.
            expected_column_ids (tuple[str, ...]): Exact manifest column identities.

        Returns:
            bool: Whether the exact manifest is registered.
        """

        return self._manifests.get(version_id) == (
            expected,
            _text(expected_source_id, field="expected_source_id", token=True),
            _texts(expected_column_ids, field="expected_column_ids"),
        )


class InMemoryProfileRepository:
    """Thread-safe process-local implementation of `ProfileStore`.

    This implementation is intended for deterministic tests and offline dry runs,
    not a durable service.

    Args:
        None.
    """

    def __init__(self) -> None:
        self._runs: dict[str, ProfileRun] = {}
        self._columns: dict[str, tuple[ColumnProfileRecord, ...]] = {}
        self._stages: dict[str, ColumnStage] = {}
        self._active: dict[str, ActiveProfilePointer] = {}
        self._retained: dict[str, datetime] = {}
        self._publications: list[PublicationEvent] = []
        self._lock = threading.RLock()

    def create_run(self, run: ProfileRun) -> bool:
        """Insert a new in-memory run if its version is unused.

        Args:
            run (ProfileRun): Initial `BUILDING` run.

        Returns:
            bool: Whether the run was inserted.
        """

        if run.state is not ProfileState.BUILDING or run.revision != 0:
            raise ValueError("new run must be at BUILDING revision 0")
        with self._lock:
            if run.version_id in self._runs:
                return False
            self._runs[run.version_id] = run
            self._active.setdefault(
                run.manifest.source_id,
                ActiveProfilePointer(run.manifest.source_id, None, 0),
            )
            return True

    def load_run(self, version_id: str) -> ProfileRun | None:
        """Load an immutable in-memory run.

        Args:
            version_id (str): Exact version identifier.

        Returns:
            ProfileRun | None: Stored run, or `None`.
        """

        with self._lock:
            return self._runs.get(version_id)

    def update_run(
        self,
        run: ProfileRun,
        *,
        expected_revision: int,
    ) -> bool:
        """Compare-and-set an in-memory run transition.

        Args:
            run (ProfileRun): Replacement run.
            expected_revision (int): Persisted revision required for the update.
        Returns:
            bool: Whether the run was updated.
        """

        if run.revision != expected_revision + 1:
            raise ValueError("replacement run revision must equal expected_revision + 1")
        with self._lock:
            current = self._runs.get(run.version_id)
            if (
                current is None
                or current.revision != expected_revision
            ):
                return False
            _check_run_derivation(current, run, expected_revision)
            self._runs[run.version_id] = run
            return True

    def active_pointer(self, source_id: str) -> ActiveProfilePointer:
        """Read the complete in-memory active pointer.

        Args:
            source_id (str): Logical source identifier.

        Returns:
            ActiveProfilePointer: Current version plus publication epoch.
        """

        source = _text(source_id, field="source_id", token=True)
        with self._lock:
            return self._active.get(source, ActiveProfilePointer(source, None, 0))

    def active_version(self, source_id: str) -> str | None:
        """Read only the in-memory active version.

        Args:
            source_id (str): Logical source identifier.

        Returns:
            str | None: Active version, or `None` before first publication.
        """

        return self.active_pointer(source_id).version_id

    def stage_columns(
        self,
        version_id: str,
        records: Iterable[ColumnProfileRecord],
    ) -> ColumnStage:
        """Atomically replace one in-memory candidate's column staging rows.

        Args:
            version_id (str): Candidate version in `LLM_PROFILE` state.
            records (Iterable[ColumnProfileRecord]): Complete column-profile batch.
        Returns:
            ColumnStage: Repository-computed stage metadata.
        """

        version = _text(version_id, field="version_id", token=True)
        batch = tuple(records)
        with self._lock:
            run = self._runs.get(version)
            _check_staging(run, version, batch)
            prior = self._stages.get(version)
            stage = ColumnStage(
                version_id=version,
                snapshot_id=cast(ProfileRun, run).snapshot.snapshot_id,
                generation=1 if prior is None else prior.generation + 1,
                item_count=len(batch),
                digest=column_records_digest(batch),
            )
            self._columns[version] = batch
            self._stages[version] = stage
        return stage

    def column_stage(self, version_id: str) -> ColumnStage | None:
        """Load the latest in-memory stage metadata.

        Args:
            version_id (str): Exact profile version.

        Returns:
            ColumnStage | None: Current stage, or `None`.
        """

        with self._lock:
            stage = self._stages.get(version_id)
            if stage is None:
                return None
            return _verified_stage(stage, self._columns.get(version_id, ()))

    def mark_main_ready(
        self,
        run: ProfileRun,
        stage: ColumnStage,
        *,
        expected_revision: int,
    ) -> bool:
        """Atomically validate a stage generation and persist `MAIN_READY` in memory.

        Args:
            run (ProfileRun): Replacement `MAIN_READY` run.
            stage (ColumnStage): Exact observed staged generation.
            expected_revision (int): Persisted run revision required for CAS.
        Returns:
            bool: Whether the complete CAS committed.
        """

        if run.state is not ProfileState.MAIN_READY or run.main_artifact != stage.artifact():
            raise ValueError("MAIN_READY run must match the staged column artifact")
        with self._lock:
            current = self._runs.get(run.version_id)
            records = self._columns.get(run.version_id, ())
            if (
                current is None
                or current.revision != expected_revision
                or self._stages.get(run.version_id) != stage
            ):
                return False
            _check_run_derivation(current, run, expected_revision)
            _check_staging(current, run.version_id, records)
            try:
                _verified_stage(stage, records)
            except ProfileValidationError:
                return False
            self._runs[run.version_id] = run
            return True

    def count_columns(self, version_id: str) -> int:
        """Count in-memory column records for one version.

        Args:
            version_id (str): Exact profile version.

        Returns:
            int: Number of staged records.
        """

        with self._lock:
            return len(self._columns.get(version_id, ()))

    def read_active_columns(self, source_id: str) -> tuple[ColumnProfileRecord, ...]:
        """Read in-memory columns through the active pointer.

        Args:
            source_id (str): Logical business source identifier.

        Returns:
            tuple[ColumnProfileRecord, ...]: Complete active-version records.
        """

        with self._lock:
            pointer = self._active.get(source_id)
            version = None if pointer is None else pointer.version_id
            return () if version is None else self._columns.get(version, ())

    def publish(
        self,
        run: ProfileRun,
        event: PublicationEvent,
        *,
        expected_revision: int,
        expected_active_pointer: ActiveProfilePointer,
    ) -> bool:
        """Atomically publish an in-memory candidate.

        Args:
            run (ProfileRun): Candidate transitioned to `ACTIVE`.
            event (PublicationEvent): Activation audit event.
            expected_revision (int): Candidate revision before activation.
            expected_active_pointer (ActiveProfilePointer): Complete required
                active pointer.
        Returns:
            bool: Whether the transaction committed.
        """

        _check_publication(run, event, expected_revision, expected_active_pointer)
        with self._lock:
            current = self._runs.get(run.version_id)
            active = self._active.get(
                run.manifest.source_id,
                ActiveProfilePointer(run.manifest.source_id, None, 0),
            )
            if (
                current is None
                or current.revision != expected_revision
                or active != expected_active_pointer
            ):
                return False
            _check_run_derivation(current, run, expected_revision)
            stage = self._stages.get(run.version_id)
            if stage is None or stage.artifact() != run.main_artifact:
                return False
            try:
                _verified_stage(stage, self._columns.get(run.version_id, ()))
            except ProfileValidationError:
                return False
            self._runs[run.version_id] = run
            self._active[run.manifest.source_id] = ActiveProfilePointer(
                run.manifest.source_id,
                run.version_id,
                expected_active_pointer.publication_epoch + 1,
            )
            if expected_active_pointer.version_id is not None:
                self._retained[expected_active_pointer.version_id] = cast(
                    datetime,
                    event.retain_previous_until,
                )
            self._publications.append(event)
            return True

    def is_retained(self, source_id: str, version_id: str, *, at: datetime) -> bool:
        """Check an in-memory rollback target and deadline.

        Args:
            source_id (str): Logical source identifier.
            version_id (str): Prior version identifier.
            at (datetime): UTC-aware rollback decision time.

        Returns:
            bool: Whether the target remains eligible.
        """

        checked_at = _utc(at, field="rollback time")
        with self._lock:
            run = self._runs.get(version_id)
            deadline = self._retained.get(version_id)
            return bool(
                run is not None
                and run.manifest.source_id == source_id
                and run.state is ProfileState.ACTIVE
                and deadline is not None
                and deadline > checked_at
            )

    def rollback(
        self,
        event: PublicationEvent,
        *,
        expected_active_pointer: ActiveProfilePointer,
    ) -> bool:
        """Atomically roll the in-memory pointer back.

        Args:
            event (PublicationEvent): Rollback audit event.
            expected_active_pointer (ActiveProfilePointer): Complete required
                current pointer.

        Returns:
            bool: Whether the transaction committed.
        """

        _check_rollback(event, expected_active_pointer)
        with self._lock:
            target = self._runs.get(event.to_version_id)
            deadline = self._retained.get(event.to_version_id)
            stage = self._stages.get(event.to_version_id)
            stage_valid = False
            if stage is not None:
                try:
                    _verified_stage(stage, self._columns.get(event.to_version_id, ()))
                except ProfileValidationError:
                    pass
                else:
                    stage_valid = target is not None and stage.artifact() == target.main_artifact
            if (
                self._active.get(event.source_id) != expected_active_pointer
                or target is None
                or target.manifest.source_id != event.source_id
                or target.state is not ProfileState.ACTIVE
                or deadline is None
                or deadline <= event.at
                or not stage_valid
            ):
                return False
            self._active[event.source_id] = ActiveProfilePointer(
                event.source_id,
                event.to_version_id,
                expected_active_pointer.publication_epoch + 1,
            )
            self._retained[cast(str, expected_active_pointer.version_id)] = cast(
                datetime,
                event.retain_previous_until,
            )
            self._publications.append(event)
            return True

    def list_publications(self, source_id: str) -> tuple[PublicationEvent, ...]:
        """List in-memory publication events in commit order.

        Args:
            source_id (str): Logical source identifier.

        Returns:
            tuple[PublicationEvent, ...]: Matching audit events.
        """

        with self._lock:
            return tuple(event for event in self._publications if event.source_id == source_id)


class _CasRejected(RuntimeError):
    pass


class ProfileRepository:
    """SQLAlchemy persistence for the authoritative logical main store.

    The schema uses portable SQLAlchemy scalar types. Schema creation is explicit so
    a deployment can replace it with its normal migration process. The repository
    never serializes its engine URL or any source connection configuration.

    Args:
        engine (Engine): Caller-owned transactional SQL engine. The repository never
            disposes this engine.
        table_prefix (str): Credential-safe prefix for the owned tables.
    """

    def __init__(
        self,
        engine: Engine,
        *,
        table_prefix: str = "rubiksql_",
    ) -> None:
        self._engine = engine
        prefix = _text(table_prefix, field="table_prefix", token=True)
        self._metadata = MetaData()
        self._runs = Table(
            f"{prefix}profile_runs",
            self._metadata,
            Column("version_id", String(255), primary_key=True),
            Column("source_id", String(255), nullable=False, index=True),
            Column("state", String(32), nullable=False),
            Column("revision", Integer, nullable=False),
            Column("payload", Text, nullable=False),
            Column("retained_until", DateTime(timezone=True), nullable=True),
            Column("started_at", DateTime(timezone=True), nullable=False),
            Column("updated_at", DateTime(timezone=True), nullable=False),
        )
        self._active = Table(
            f"{prefix}profile_active",
            self._metadata,
            Column("source_id", String(255), primary_key=True),
            Column("version_id", String(255), nullable=True),
            Column(
                "publication_epoch",
                BigInteger,
                nullable=False,
                server_default=text("0"),
            ),
            Column("updated_at", DateTime(timezone=True), nullable=False),
        )
        self._columns = Table(
            f"{prefix}profile_columns",
            self._metadata,
            Column("source_id", String(255), primary_key=True),
            Column("version_id", String(255), primary_key=True),
            Column("snapshot_id", String(255), nullable=False),
            Column("schema_name", String(255), primary_key=True),
            Column("table_name", String(255), primary_key=True),
            Column("column_name", String(255), primary_key=True),
            Column("data_type", Text, nullable=False),
            Column("metrics_json", Text, nullable=False),
            Column("profile_text", Text, nullable=False),
            Column("fact_digest", String(512), nullable=False),
            Column("llm_validated", Boolean, nullable=False),
        )
        self._stages = Table(
            f"{prefix}profile_column_stages",
            self._metadata,
            Column("version_id", String(255), primary_key=True),
            Column("snapshot_id", String(255), nullable=False),
            Column("generation", Integer, nullable=False),
            Column("item_count", Integer, nullable=False),
            Column("digest", String(255), nullable=False),
            Column("updated_at", DateTime(timezone=True), nullable=False),
        )
        self._events = Table(
            f"{prefix}profile_publications",
            self._metadata,
            Column("sequence", Integer, primary_key=True, autoincrement=True),
            Column("event_id", String(255), nullable=False, unique=True),
            Column("source_id", String(255), nullable=False, index=True),
            Column("action", String(32), nullable=False),
            Column("from_version_id", String(255), nullable=True),
            Column("to_version_id", String(255), nullable=False),
            Column("at", DateTime(timezone=True), nullable=False),
            Column("retain_previous_until", DateTime(timezone=True), nullable=True),
        )

    def create_schema(self) -> None:
        """Create the repository tables when absent.

        Args:
            None.

        Returns:
            None: DDL is committed through the caller-owned engine.
        """

        inspector = inspect(self._engine)
        if inspector.has_table(self._active.name, schema=self._active.schema):
            columns = {
                column["name"]
                for column in inspector.get_columns(
                    self._active.name,
                    schema=self._active.schema,
                )
            }
            if "publication_epoch" not in columns:
                raise RuntimeError(
                    "profile publication schema migration required: table "
                    f"{self._active.name!r} lacks publication_epoch; apply the "
                    "publication-epoch migration before startup"
                )
        self._metadata.create_all(self._engine)

    def has_schema(self) -> bool:
        """Return whether all five profile-control tables are provisioned.

        Raises:
            RuntimeError: Only part of the owned schema exists.
        """
        inspector = inspect(self._engine)
        present = [inspector.has_table(table.name, schema=table.schema)
                   for table in self._metadata.sorted_tables]
        if any(present) and not all(present):
            raise RuntimeError("profile-control schema is incomplete")
        return all(present)

    def active_versions(self) -> dict[str, str]:
        """Return published source/version identities, or an empty absent schema.

        This compact control-plane mapping does not include historical runs or
        column payloads. Callers must exclude concurrent profile writers.
        """
        if not self.has_schema():
            return {}
        with self._engine.connect() as connection:
            return {source_id: version_id for source_id, version_id in connection.execute(select(
                self._active.c.source_id, self._active.c.version_id,
            ).where(self._active.c.version_id.is_not(None)))}

    def clear(self) -> None:
        """Delete only owned profile rows in one transaction, without DDL.

        The caller must hold exclusive ownership of this inactive generation.
        Missing schemas are left untouched; partially provisioned schemas fail.
        """
        if self.has_schema():
            with self._engine.begin() as connection:
                for table in reversed(self._metadata.sorted_tables):
                    connection.execute(table.delete())

    def count_records(self) -> int:
        """Count every owned control row, including unpublished/failed history.

        Returns:
            Total across exactly the five owned tables, or zero for an entirely
            absent schema. No tables are created.

        Raises:
            RuntimeError: Only part of the profile-control schema exists.
        """
        if not self.has_schema():
            return 0
        with self._engine.connect() as connection:
            return sum(connection.execute(select(func.count()).select_from(table)).scalar_one()
                       for table in self._metadata.sorted_tables)

    def iter_active_columns(self, source_id: str, *, batch_size: int = 256) -> Iterator[ColumnProfileRecord]:
        """Yield validated active records with bounded column-payload memory.

        Args:
            source_id: Published logical source.
            batch_size: Maximum records fetched together.

        Yields:
            Immutable records in canonical digest order.

        Raises:
            RuntimeError: Pointer, artifact, scope or streamed digest is invalid.
            ValueError: The page size is invalid.

        Notes:
            Exhaust the iterator to perform the final digest/pointer check.
            The existing compact manifest holds the required column identities;
            column metric/text payloads are buffered only one batch at a time.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        pointer = self.active_pointer(source_id)
        if pointer.version_id is None:
            raise RuntimeError("source has no active profile")
        run = self.load_run(pointer.version_id)
        stage = self.column_stage(pointer.version_id)
        if (run is None or run.state is not ProfileState.ACTIVE
                or run.manifest.source_id != source_id or stage is None
                or run.snapshot is None or run.main_artifact != stage.artifact()
                or run.vector_artifact != stage.artifact()
                or stage.item_count != len(run.manifest.columns)
                or self.count_columns(pointer.version_id) != stage.item_count):
            raise RuntimeError("active exact-profile artifacts are inconsistent")
        identities = sorted(run.manifest.columns)
        digest = hashlib.sha256(b"[")
        first = True
        with self._engine.connect() as connection:
            for offset in range(0, len(identities), batch_size):
                expected = [ColumnIdentifier.from_stable_id(value) for value in identities[offset:offset + batch_size]]
                relation = expected[0].relation
                result = connection.execute(select(self._columns).where(and_(
                    self._columns.c.source_id == source_id,
                    self._columns.c.version_id == pointer.version_id,
                    self._columns.c.schema_name == relation.schema,
                    self._columns.c.table_name == relation.relation,
                    self._columns.c.column_name.in_([value.column for value in expected]),
                )))
                records = {}
                for row in result.mappings():
                    record = _column_from_mapping(row)
                    records[record.column_id] = record
                if set(records) != {value.stable_id for value in expected}:
                    raise RuntimeError("active exact-profile column scope is incomplete")
                for identity in expected:
                    record = records[identity.stable_id]
                    if record.snapshot_id != run.snapshot.snapshot_id or (run.manifest.require_llm_validation and not record.llm_validated):
                        raise RuntimeError("active exact-profile record evidence is inconsistent")
                    if not first:
                        digest.update(b",")
                    first = False
                    digest.update(json.dumps(_column_values(record), ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8"))
                    yield record
        digest.update(b"]")
        if digest.hexdigest() != stage.digest or self.active_pointer(source_id) != pointer:
            raise RuntimeError("active exact-profile digest or pointer changed")

    def copy_active_to(self, target: ProfileRepository, *, batch_size: int = 256) -> dict[str, str]:
        """Copy published profiles into an empty, isolated target control store.

        Args:
            target: Pre-provisioned, exclusively owned inactive repository.
            batch_size: Maximum number of column/audit rows buffered per insert.

        Returns:
            Source/version identities copied. Historic profile data is omitted;
            publication events for the selected artifacts retain audit lineage.

        Raises:
            ValueError: The page size is invalid or both repositories share an engine.
            RuntimeError: The target is not empty/provisioned or an active run is invalid.

        Notes:
            The publication owner must prove physical isolation and keep source
            writers excluded. Existing snapshots, versions, epochs and digests
            remain unchanged; this does not create a new exact-profile artifact.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if target is self or target._engine is self._engine:
            raise ValueError("profile copy requires isolated repositories")
        versions = self.active_versions()
        if not versions:
            return versions
        if not target.has_schema():
            raise RuntimeError("target profile-control schema must be provisioned")
        for source_id in versions:
            for _record in self.iter_active_columns(source_id, batch_size=batch_size):
                pass
        with self._engine.connect() as source, target._engine.begin() as destination:
            if any(destination.execute(select(func.count()).select_from(table)).scalar_one()
                   for table in target._metadata.sorted_tables):
                raise RuntimeError("target profile-control store must be empty")
            for source_id, version_id in versions.items():
                run = self.load_run(version_id)
                if run is None or run.state is not ProfileState.ACTIVE or run.manifest.source_id != source_id:
                    raise RuntimeError("active profile pointer has no matching published run")
                for table, target_table, predicate in (
                    (self._runs, target._runs, self._runs.c.version_id == version_id),
                    (self._active, target._active, self._active.c.source_id == source_id),
                    (self._columns, target._columns, and_(self._columns.c.source_id == source_id, self._columns.c.version_id == version_id)),
                    (self._stages, target._stages, self._stages.c.version_id == version_id),
                    (self._events, target._events, and_(self._events.c.source_id == source_id, self._events.c.to_version_id == version_id)),
                ):
                    statement = select(table).where(predicate).order_by(*table.primary_key.columns)
                    with source.execution_options(stream_results=True).execute(statement) as result:
                        for partition in result.mappings().partitions(batch_size):
                            rows = [dict(row) for row in partition]
                            if table is self._events:
                                for row in rows:
                                    row.pop("sequence")
                            destination.execute(insert(target_table), rows)
        if target.active_versions() != versions:
            raise RuntimeError("copied profile pointer readback failed")
        for source_id in versions:
            for _record in target.iter_active_columns(source_id, batch_size=batch_size):
                pass
        return versions

    def create_run(self, run: ProfileRun) -> bool:
        """Insert a new durable run if its version is unused.

        Args:
            run (ProfileRun): Initial `BUILDING` run.

        Returns:
            bool: Whether the run was inserted.
        """

        if run.state is not ProfileState.BUILDING or run.revision != 0:
            raise ValueError("new run must be at BUILDING revision 0")
        try:
            with self._engine.begin() as connection:
                try:
                    with connection.begin_nested():
                        connection.execute(
                            insert(self._active).values(
                                source_id=run.manifest.source_id,
                                version_id=None,
                                publication_epoch=0,
                                updated_at=run.started_at,
                            )
                        )
                except IntegrityError:
                    pass
                connection.execute(insert(self._runs).values(**_run_values(run)))
        except IntegrityError:
            return False
        return True

    def load_run(self, version_id: str) -> ProfileRun | None:
        """Load one durable run.

        Args:
            version_id (str): Exact version identifier.

        Returns:
            ProfileRun | None: Persisted run, or `None`.
        """

        normalized = _text(version_id, field="version_id", token=True)
        with self._engine.connect() as connection:
            payload = connection.execute(
                select(self._runs.c.payload).where(self._runs.c.version_id == normalized)
            ).scalar_one_or_none()
        return None if payload is None else _run_from_json(payload)

    def update_run(
        self,
        run: ProfileRun,
        *,
        expected_revision: int,
    ) -> bool:
        """Compare-and-set one durable run transition.

        Args:
            run (ProfileRun): Replacement run.
            expected_revision (int): Persisted revision required for the update.
        Returns:
            bool: Whether the run was updated.
        """

        if run.revision != expected_revision + 1:
            raise ValueError("replacement run revision must equal expected_revision + 1")
        with self._engine.begin() as connection:
            current_payload = connection.execute(
                select(self._runs.c.payload)
                .where(self._runs.c.version_id == run.version_id)
            ).scalar_one_or_none()
            if current_payload is None:
                return False
            current = _run_from_json(current_payload)
            if current.revision != expected_revision:
                return False
            _check_run_derivation(current, run, expected_revision)
            result = connection.execute(
                update(self._runs)
                .where(
                    and_(
                        self._runs.c.version_id == run.version_id,
                        self._runs.c.revision == expected_revision,
                    )
                )
                .values(
                    state=run.state.value,
                    revision=run.revision,
                    payload=_run_to_json(run),
                    updated_at=run.updated_at,
                )
            )
        return result.rowcount == 1

    def active_pointer(self, source_id: str) -> ActiveProfilePointer:
        """Read the complete durable active pointer.

        Args:
            source_id (str): Logical source identifier.

        Returns:
            ActiveProfilePointer: Current version plus publication epoch.
        """

        normalized = _text(source_id, field="source_id", token=True)
        with self._engine.connect() as connection:
            row = connection.execute(
                select(
                    self._active.c.version_id,
                    self._active.c.publication_epoch,
                ).where(self._active.c.source_id == normalized)
            ).one_or_none()
        if row is None:
            return ActiveProfilePointer(normalized, None, 0)
        return ActiveProfilePointer(
            normalized,
            row.version_id,
            int(row.publication_epoch),
        )

    def active_version(self, source_id: str) -> str | None:
        """Read only the durable active version.

        Args:
            source_id (str): Logical source identifier.

        Returns:
            str | None: Active version, or `None` before first publication.
        """

        return self.active_pointer(source_id).version_id

    def stage_columns(
        self,
        version_id: str,
        records: Iterable[ColumnProfileRecord],
    ) -> ColumnStage:
        """Atomically replace one durable candidate's column staging rows.

        Args:
            version_id (str): Candidate version in `LLM_PROFILE` state.
            records (Iterable[ColumnProfileRecord]): Complete column-profile batch.
        Returns:
            ColumnStage: Repository-computed stage metadata.

        Raises:
            ProfileTransitionError: If the candidate is absent or no longer writable.
            ProfileConflictError: If another writer replaces the stage concurrently.
        """

        version = _text(version_id, field="version_id", token=True)
        batch = tuple(records)
        with self._engine.begin() as connection:
            payload = connection.execute(
                select(self._runs.c.payload)
                .where(self._runs.c.version_id == version)
                .with_for_update()
            ).scalar_one_or_none()
            run = None if payload is None else _run_from_json(payload)
            _check_staging(run, version, batch)
            prior_generation = connection.execute(
                select(self._stages.c.generation)
                .where(self._stages.c.version_id == version)
                .with_for_update()
            ).scalar_one_or_none()
            stage = ColumnStage(
                version_id=version,
                snapshot_id=cast(SourceSnapshot, cast(ProfileRun, run).snapshot).snapshot_id,
                generation=1 if prior_generation is None else int(prior_generation) + 1,
                item_count=len(batch),
                digest=column_records_digest(batch),
            )
            connection.execute(
                self._columns.delete().where(self._columns.c.version_id == version)
            )
            if batch:
                connection.execute(insert(self._columns), [_column_values(record) for record in batch])
            stage_values = {
                "snapshot_id": stage.snapshot_id,
                "generation": stage.generation,
                "item_count": stage.item_count,
                "digest": stage.digest,
                "updated_at": cast(ProfileRun, run).updated_at,
            }
            if prior_generation is None:
                connection.execute(insert(self._stages).values(version_id=version, **stage_values))
            else:
                result = connection.execute(
                    update(self._stages)
                    .where(
                        and_(
                            self._stages.c.version_id == version,
                            self._stages.c.generation == prior_generation,
                        )
                    )
                    .values(**stage_values)
                )
                if result.rowcount != 1:
                    raise ProfileConflictError(
                        f"profile stage for version {version!r} changed concurrently"
                    )
        return stage

    def column_stage(self, version_id: str) -> ColumnStage | None:
        """Load the latest durable stage metadata.

        Args:
            version_id (str): Exact profile version.

        Returns:
            ColumnStage | None: Current stage, or `None` before staging.
        """

        version = _text(version_id, field="version_id", token=True)
        with self._engine.connect() as connection:
            row = connection.execute(
                select(self._stages).where(self._stages.c.version_id == version)
            ).mappings().one_or_none()
            if row is None:
                return None
            records = tuple(
                _column_from_mapping(record)
                for record in connection.execute(
                    select(self._columns).where(self._columns.c.version_id == version)
                ).mappings()
            )
        return _verified_stage(_stage_from_mapping(row), records)

    def mark_main_ready(
        self,
        run: ProfileRun,
        stage: ColumnStage,
        *,
        expected_revision: int,
    ) -> bool:
        """Atomically validate a staged generation and persist `MAIN_READY`.

        Args:
            run (ProfileRun): Replacement `MAIN_READY` run.
            stage (ColumnStage): Exact observed staged generation.
            expected_revision (int): Persisted run revision required for CAS.
        Returns:
            bool: Whether the complete transaction committed.
        """

        if run.state is not ProfileState.MAIN_READY or run.main_artifact != stage.artifact():
            raise ValueError("MAIN_READY run must match the staged column artifact")
        with self._engine.begin() as connection:
            current_payload = connection.execute(
                select(self._runs.c.payload)
                .where(self._runs.c.version_id == run.version_id)
            ).scalar_one_or_none()
            if current_payload is None:
                return False
            current = _run_from_json(current_payload)
            if current.revision != expected_revision:
                return False
            _check_run_derivation(current, run, expected_revision)
            current_stage = connection.execute(
                select(self._stages)
                .where(self._stages.c.version_id == run.version_id)
            ).mappings().one_or_none()
            if current_stage is None or _stage_from_mapping(current_stage) != stage:
                return False
            records = tuple(
                _column_from_mapping(record)
                for record in connection.execute(
                    select(self._columns)
                    .where(self._columns.c.version_id == run.version_id)
                ).mappings()
            )
            _check_staging(current, run.version_id, records)
            try:
                _verified_stage(stage, records)
            except ProfileValidationError:
                return False
            result = connection.execute(
                update(self._runs)
                .where(
                    and_(
                        self._runs.c.version_id == run.version_id,
                        self._runs.c.revision == expected_revision,
                    )
                )
                .values(
                    state=run.state.value,
                    revision=run.revision,
                    payload=_run_to_json(run),
                    updated_at=run.updated_at,
                )
            )
        return result.rowcount == 1

    def count_columns(self, version_id: str) -> int:
        """Count durable column profiles for one version.

        Args:
            version_id (str): Exact profile version.

        Returns:
            int: Number of staged records.
        """

        version = _text(version_id, field="version_id", token=True)
        with self._engine.connect() as connection:
            return int(
                connection.execute(
                    select(func.count()).select_from(self._columns).where(self._columns.c.version_id == version)
                ).scalar_one()
            )

    def read_active_columns(self, source_id: str) -> tuple[ColumnProfileRecord, ...]:
        """Read one complete durable version through its active pointer.

        One joined statement binds every returned row to the same authoritative
        pointer value, so a reader never composes staged and active versions.

        Args:
            source_id (str): Logical business source identifier.

        Returns:
            tuple[ColumnProfileRecord, ...]: Complete active-version records.
        """

        source = _text(source_id, field="source_id", token=True)
        statement = (
            select(self._columns)
            .select_from(
                self._active.join(
                    self._columns,
                    and_(
                        self._active.c.source_id == self._columns.c.source_id,
                        self._active.c.version_id == self._columns.c.version_id,
                    ),
                )
            )
            .where(self._active.c.source_id == source)
            .order_by(
                self._columns.c.schema_name,
                self._columns.c.table_name,
                self._columns.c.column_name,
            )
        )
        with self._engine.connect() as connection:
            return tuple(_column_from_mapping(row) for row in connection.execute(statement).mappings())

    def publish(
        self,
        run: ProfileRun,
        event: PublicationEvent,
        *,
        expected_revision: int,
        expected_active_pointer: ActiveProfilePointer,
    ) -> bool:
        """Atomically publish a durable candidate and audit the pointer switch.

        Args:
            run (ProfileRun): Candidate transitioned to `ACTIVE`.
            event (PublicationEvent): Activation audit event.
            expected_revision (int): Candidate revision before activation.
            expected_active_pointer (ActiveProfilePointer): Complete required
                active pointer.
        Returns:
            bool: Whether the full transaction committed.
        """

        _check_publication(run, event, expected_revision, expected_active_pointer)
        try:
            with self._engine.begin() as connection:
                current_payload = connection.execute(
                    select(self._runs.c.payload)
                    .where(self._runs.c.version_id == run.version_id)
                ).scalar_one_or_none()
                if current_payload is None:
                    raise _CasRejected
                current = _run_from_json(current_payload)
                if current.revision != expected_revision:
                    raise _CasRejected
                _check_run_derivation(current, run, expected_revision)
                stage_row = connection.execute(
                    select(self._stages)
                    .where(self._stages.c.version_id == run.version_id)
                ).mappings().one_or_none()
                if stage_row is None:
                    raise _CasRejected
                stage = _stage_from_mapping(stage_row)
                records = tuple(
                    _column_from_mapping(record)
                    for record in connection.execute(
                        select(self._columns)
                        .where(self._columns.c.version_id == run.version_id)
                    ).mappings()
                )
                if stage.artifact() != run.main_artifact:
                    raise _CasRejected
                try:
                    _verified_stage(stage, records)
                except ProfileValidationError as exc:
                    raise _CasRejected from exc
                run_result = connection.execute(
                    update(self._runs)
                    .where(
                        and_(
                            self._runs.c.version_id == run.version_id,
                            self._runs.c.revision == expected_revision,
                        )
                    )
                    .values(
                        state=run.state.value,
                        revision=run.revision,
                        payload=_run_to_json(run),
                        updated_at=run.updated_at,
                    )
                )
                if run_result.rowcount != 1:
                    raise _CasRejected
                pointer_condition = (
                    self._active.c.version_id.is_(None)
                    if expected_active_pointer.version_id is None
                    else self._active.c.version_id == expected_active_pointer.version_id
                )
                pointer_result = connection.execute(
                    update(self._active)
                    .where(
                        and_(
                            self._active.c.source_id == event.source_id,
                            pointer_condition,
                            self._active.c.publication_epoch
                            == expected_active_pointer.publication_epoch,
                        )
                    )
                    .values(
                        version_id=run.version_id,
                        publication_epoch=expected_active_pointer.publication_epoch + 1,
                        updated_at=event.at,
                    )
                )
                if pointer_result.rowcount != 1:
                    raise _CasRejected
                if expected_active_pointer.version_id is not None:
                    connection.execute(
                        update(self._runs)
                        .where(
                            self._runs.c.version_id
                            == expected_active_pointer.version_id
                        )
                        .values(retained_until=event.retain_previous_until)
                    )
                connection.execute(insert(self._events).values(**_event_values(event)))
        except (_CasRejected, IntegrityError):
            return False
        return True

    def is_retained(self, source_id: str, version_id: str, *, at: datetime) -> bool:
        """Check whether a durable version remains eligible for rollback.

        Args:
            source_id (str): Logical source identifier.
            version_id (str): Prior version identifier.
            at (datetime): UTC-aware rollback decision time.

        Returns:
            bool: Whether the version is retained and previously active.
        """

        source = _text(source_id, field="source_id", token=True)
        version = _text(version_id, field="version_id", token=True)
        checked_at = _utc(at, field="rollback time")
        with self._engine.connect() as connection:
            row = connection.execute(
                select(self._runs.c.source_id, self._runs.c.state, self._runs.c.retained_until).where(
                    self._runs.c.version_id == version
                )
            ).one_or_none()
        if row is None or row.source_id != source or row.state != ProfileState.ACTIVE.value:
            return False
        deadline = _stored_datetime(row.retained_until)
        return deadline is not None and deadline > checked_at

    def rollback(
        self,
        event: PublicationEvent,
        *,
        expected_active_pointer: ActiveProfilePointer,
    ) -> bool:
        """Atomically roll the durable pointer back and append its audit event.

        Args:
            event (PublicationEvent): Rollback audit event.
            expected_active_pointer (ActiveProfilePointer): Complete required
                current pointer.

        Returns:
            bool: Whether the full transaction committed.
        """

        _check_rollback(event, expected_active_pointer)
        try:
            with self._engine.begin() as connection:
                target = connection.execute(
                    select(
                        self._runs.c.source_id,
                        self._runs.c.state,
                        self._runs.c.retained_until,
                        self._runs.c.payload,
                    )
                    .where(self._runs.c.version_id == event.to_version_id)
                ).one_or_none()
                deadline = None if target is None else _stored_datetime(target.retained_until)
                target_run = None if target is None else _run_from_json(target.payload)
                if (
                    target is None
                    or target.source_id != event.source_id
                    or target.state != ProfileState.ACTIVE.value
                    or deadline is None
                    or deadline <= event.at
                ):
                    raise _CasRejected
                stage_row = connection.execute(
                    select(self._stages)
                    .where(self._stages.c.version_id == event.to_version_id)
                ).mappings().one_or_none()
                if stage_row is None:
                    raise _CasRejected
                stage = _stage_from_mapping(stage_row)
                records = tuple(
                    _column_from_mapping(record)
                    for record in connection.execute(
                        select(self._columns)
                        .where(self._columns.c.version_id == event.to_version_id)
                    ).mappings()
                )
                try:
                    _verified_stage(stage, records)
                except ProfileValidationError as exc:
                    raise _CasRejected from exc
                if stage.artifact() != cast(ProfileRun, target_run).main_artifact:
                    raise _CasRejected
                pointer_result = connection.execute(
                    update(self._active)
                    .where(
                        and_(
                            self._active.c.source_id == event.source_id,
                            self._active.c.version_id
                            == expected_active_pointer.version_id,
                            self._active.c.publication_epoch
                            == expected_active_pointer.publication_epoch,
                        )
                    )
                    .values(
                        version_id=event.to_version_id,
                        publication_epoch=expected_active_pointer.publication_epoch + 1,
                        updated_at=event.at,
                    )
                )
                if pointer_result.rowcount != 1:
                    raise _CasRejected
                connection.execute(
                    update(self._runs)
                    .where(
                        self._runs.c.version_id
                        == expected_active_pointer.version_id
                    )
                    .values(retained_until=event.retain_previous_until)
                )
                connection.execute(insert(self._events).values(**_event_values(event)))
        except (_CasRejected, IntegrityError):
            return False
        return True

    def list_publications(self, source_id: str) -> tuple[PublicationEvent, ...]:
        """List durable publication events in commit order.

        Args:
            source_id (str): Logical source identifier.

        Returns:
            tuple[PublicationEvent, ...]: Matching audit events.
        """

        normalized = _text(source_id, field="source_id", token=True)
        with self._engine.connect() as connection:
            rows = connection.execute(
                select(self._events)
                .where(self._events.c.source_id == normalized)
                .order_by(self._events.c.sequence)
            ).mappings()
            return tuple(_event_from_mapping(row) for row in rows)


class ExactProfileJob:
    """Advance one exact-profile version and publish it only after strict validation.

    Construct jobs with `create` or `load`. Every phase method persists exactly one
    compare-and-set transition; the class never performs source queries, LLM calls, or
    artifact writes itself.
    """

    def __init__(
        self,
        store: ProfileStore,
        vectors: ProfileVectorSink,
        source_evidence: ProfileSourceEvidenceVerifier,
        run: ProfileRun,
        clock: Callable[[], datetime],
    ) -> None:
        self._store = store
        self._vectors = vectors
        self._source_evidence = source_evidence
        self._run = run
        self._clock = clock

    @classmethod
    def create(
        cls,
        store: ProfileStore,
        vectors: ProfileVectorSink,
        source_evidence: ProfileSourceEvidenceVerifier,
        *,
        version_id: str,
        manifest: ProfileManifest,
        clock: Callable[[], datetime] | None = None,
    ) -> ExactProfileJob:
        """Create and persist a new `BUILDING` version.

        Args:
            store (ProfileStore): Authoritative logical-main run repository.
            vectors (ProfileVectorSink): Version-aware logical-vector probe.
            source_evidence (ProfileSourceEvidenceVerifier): Provider-owned verifier
                for snapshot bindings and post-query scan evidence.
            version_id (str): Globally unique profile version identifier.
            manifest (ProfileManifest): Exact reflected source scope.
            clock (Callable[[], datetime] | None): UTC-aware clock for deterministic
                tests. Defaults to the current UTC time.
        Returns:
            ExactProfileJob: Stateful coordinator bound to the new durable run.

        Raises:
            ProfileConflictError: If the version identifier is already used.
        """

        resolved_clock = clock or (lambda: datetime.now(timezone.utc))
        at = _utc(resolved_clock(), field="clock result")
        version = _text(version_id, field="version_id", token=True)
        run = ProfileRun(
            version_id=version,
            state=ProfileState.BUILDING,
            manifest=manifest,
            started_at=at,
            updated_at=at,
            finished_at=None,
            revision=0,
            events=(StateEvent(None, ProfileState.BUILDING, at, "profile version created"),),
        )
        if not store.create_run(run):
            raise ProfileConflictError(f"profile version {version!r} already exists")
        return cls(store, vectors, source_evidence, run, resolved_clock)

    @classmethod
    def load(
        cls,
        store: ProfileStore,
        vectors: ProfileVectorSink,
        source_evidence: ProfileSourceEvidenceVerifier,
        version_id: str,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> ExactProfileJob:
        """Load one terminal durable profile version for inspection or rollback.

        Args:
            store (ProfileStore): Authoritative logical-main run repository.
            vectors (ProfileVectorSink): Version-aware logical-vector probe.
            source_evidence (ProfileSourceEvidenceVerifier): Provider-owned verifier
                for snapshot bindings and post-query scan evidence.
            version_id (str): Exact version identifier.
            clock (Callable[[], datetime] | None): UTC-aware clock. Defaults to now.
        Returns:
            ExactProfileJob: Coordinator bound to an `ACTIVE` or `FAILED` run.

        Raises:
            ProfileJobError: If the version does not exist.
        """

        version = _text(version_id, field="version_id", token=True)
        run = store.load_run(version)
        if run is None:
            raise ProfileJobError(f"profile version {version!r} does not exist")
        if run.state not in {ProfileState.ACTIVE, ProfileState.FAILED}:
            raise ProfileTransitionError(
                f"profile version {version!r} is incomplete; Phase 1 does not resume "
                "profile builds, so start a new version"
            )
        resolved_clock = clock or (lambda: datetime.now(timezone.utc))
        return cls(store, vectors, source_evidence, run, resolved_clock)

    @property
    def run(self) -> ProfileRun:
        """Latest immutable run snapshot owned by this coordinator."""

        return self._run

    def stage_columns(self, records: Iterable[ColumnProfileRecord]) -> ColumnStage:
        """Atomically stage the complete logical-main profile version.

        Args:
            records (Iterable[ColumnProfileRecord]): Complete candidate batch.

        Returns:
            ColumnStage: Repository-computed generation, count, and digest.
        """

        self._expect(ProfileState.MAIN_READY)
        return self._store.stage_columns(
            self._run.version_id,
            records,
        )

    def fix_snapshot(self, snapshot: SourceSnapshot) -> ProfileRun:
        """Bind the version to one immutable source view.

        Args:
            snapshot (SourceSnapshot): Oracle SCN, lake snapshot, or frozen manifest.

        Returns:
            ProfileRun: Persisted `SNAPSHOT_FIXED` run.
        """

        if snapshot.source_id != self._run.manifest.source_id:
            raise ValueError("snapshot source_id must match the job manifest")
        if snapshot.scope_digest != self._run.manifest.schema_digest:
            raise ValueError("snapshot scope_digest must match the job manifest")
        if not self._source_evidence.verify_snapshot(
            self._run.version_id,
            self._run.manifest,
            snapshot,
        ):
            self.fail(ProfileFailureCode.SOURCE_VALIDATION_FAILED)
            raise ProfileValidationError("source provider did not verify the snapshot binding")
        return self._transition(
            ProfileState.SNAPSHOT_FIXED,
            detail=f"source snapshot fixed: {snapshot.snapshot_id}",
            snapshot=snapshot,
        )

    def begin_full_scan(self, scan_id: str) -> ProfileRun:
        """Record the source-side exact full-scan job identifier.

        Args:
            scan_id (str): Credential-safe Oracle or Hive query/job identifier.

        Returns:
            ProfileRun: Persisted `FULL_SCAN` run.
        """

        normalized = _text(scan_id, field="scan_id", token=True)
        return self._transition(
            ProfileState.FULL_SCAN,
            detail=f"exact full scan started: {normalized}",
            scan_id=normalized,
        )

    def record_facts(
        self,
        artifact: ArtifactManifest,
        evidence: SourceScanEvidence,
    ) -> ProfileRun:
        """Record the complete deterministic exact-facts artifact.

        Args:
            artifact (ArtifactManifest): Aggregate facts bound to this version/snapshot.
            evidence (SourceScanEvidence): Trusted provider adapter's post-query proof
                that the fixed snapshot remained valid and returned aggregates only.

        Returns:
            ProfileRun: Persisted `FACTS_READY` run.
        """

        self._check_artifact(artifact)
        if artifact.item_count != len(self._run.manifest.columns):
            raise ValueError(
                "exact facts item_count must equal the complete profile manifest column count"
            )
        snapshot = cast(SourceSnapshot, self._run.snapshot)
        if (
            evidence.version_id != self._run.version_id
            or evidence.source_id != self._run.manifest.source_id
            or evidence.snapshot_id != snapshot.snapshot_id
            or evidence.scope_digest != self._run.manifest.schema_digest
            or evidence.binding_reference != snapshot.binding_reference
            or evidence.result_digest != artifact.digest
            or artifact.references
            != (*evidence.query_ids, evidence.plan_digest, evidence.validation_id)
        ):
            raise ValueError("source scan evidence does not match the job, artifact, and fixed snapshot")
        if evidence.observed_at < snapshot.fixed_at:
            raise ValueError("source scan evidence predates the fixed snapshot")
        if snapshot.valid_until is not None and evidence.observed_at >= snapshot.valid_until:
            raise ValueError("source snapshot lease expired before post-query validation")
        if not evidence.exact or evidence.returns_raw_rows or not evidence.binding_valid:
            raise ValueError("source scan must be exact, aggregate-only, and bound to a valid snapshot")
        if not self._source_evidence.verify_scan(
            self._run.manifest,
            snapshot,
            artifact,
            evidence,
        ):
            self.fail(ProfileFailureCode.SOURCE_VALIDATION_FAILED)
            raise ProfileValidationError("source provider did not verify the exact scan evidence")
        return self._transition(
            ProfileState.FACTS_READY,
            detail=f"exact facts ready: {artifact.item_count} records",
            facts=artifact,
            source_evidence=evidence,
        )

    def record_llm_profile(self, artifact: ArtifactManifest) -> ProfileRun:
        """Record bounded, schema-validated LLM profile descriptions.

        Args:
            artifact (ArtifactManifest): Description artifact bound to this version.

        Returns:
            ProfileRun: Persisted `LLM_PROFILE` run.
        """

        self._check_artifact(artifact)
        return self._transition(
            ProfileState.LLM_PROFILE,
            detail=f"LLM profiles ready: {artifact.item_count} records",
            llm_profile=artifact,
        )

    def mark_main_ready(self, stage: ColumnStage | None = None) -> ProfileRun:
        """Record the complete logical-main staging artifact.

        Args:
            stage (ColumnStage | None): Exact generation returned by `stage_columns`.
                When omitted, the repository loads the latest generation.

        Returns:
            ProfileRun: Persisted `MAIN_READY` run.
        """

        self._expect(ProfileState.MAIN_READY)
        observed = self._store.column_stage(self._run.version_id) if stage is None else stage
        if observed is None:
            self.fail(ProfileFailureCode.MAIN_PUBLICATION_FAILED)
            raise ProfilePublicationError("logical-main column staging is absent")
        self._check_artifact(observed.artifact())
        at = self._now()
        candidate = self._next_run(
            ProfileState.MAIN_READY,
            at=at,
            detail=f"logical-main stage {observed.generation} ready: {observed.item_count} records",
            main_artifact=observed.artifact(),
        )
        if not self._store.mark_main_ready(
            candidate,
            observed,
            expected_revision=self._run.revision,
        ):
            self.fail(ProfileFailureCode.MAIN_PUBLICATION_FAILED)
            raise ProfilePublicationError(
                "logical-main staged generation changed before MAIN_READY"
            )
        self._run = candidate
        return candidate

    def mark_vector_ready(self, artifact: ArtifactManifest) -> ProfileRun:
        """Verify and record the complete logical-vector artifact.

        Args:
            artifact (ArtifactManifest): Vector artifact bound to this version.

        Returns:
            ProfileRun: Persisted `VECTOR_READY` run.

        Raises:
            ProfilePublicationError: If the vector backend cannot query the exact
                artifact.
        """

        self._expect(ProfileState.VECTOR_READY)
        self._check_artifact(artifact)
        main_artifact = cast(ArtifactManifest, self._run.main_artifact)
        if (
            artifact.snapshot_id != main_artifact.snapshot_id
            or artifact.item_count != main_artifact.item_count
            or artifact.digest != main_artifact.digest
        ):
            self.fail(ProfileFailureCode.VECTOR_PUBLICATION_FAILED)
            raise ProfilePublicationError(
                "vector count, source digest, and snapshot must match logical-main staging"
            )
        if not self._vectors.is_queryable(
            self._run.version_id,
            expected=artifact,
            expected_source_id=self._run.manifest.source_id,
            expected_column_ids=self._run.manifest.columns,
        ):
            self.fail(ProfileFailureCode.VECTOR_PUBLICATION_FAILED)
            raise ProfilePublicationError(
                f"vector version {self._run.version_id!r} is not queryable"
            )
        return self._transition(
            ProfileState.VECTOR_READY,
            detail=f"vector version ready: {artifact.item_count} vectors",
            vector_artifact=artifact,
        )

    def validate(self, report: ValidationReport) -> ProfileRun:
        """Accept a complete strict report or fail the candidate version.

        Args:
            report (ValidationReport): Required cross-store and source checks.

        Returns:
            ProfileRun: Persisted `VALIDATED` run.

        Raises:
            ProfileValidationError: If the report is incomplete, mismatched, or failed.
        """

        self._expect(ProfileState.VALIDATED)
        snapshot = cast(SourceSnapshot, self._run.snapshot)
        if report.version_id != self._run.version_id or report.snapshot_id != snapshot.snapshot_id:
            self.fail(ProfileFailureCode.VALIDATION_FAILED)
            raise ProfileValidationError("validation report version or snapshot does not match the job")
        if not report.passed:
            self._transition(
                ProfileState.FAILED,
                detail="strict validation failed",
                validation=report,
                failure=ProfileFailureCode.VALIDATION_FAILED,
            )
            raise ProfileValidationError("profile validation failed")
        return self._transition(
            ProfileState.VALIDATED,
            detail=f"strict validation passed: {len(report.checks)} checks",
            validation=report,
        )

    def activate(self, *, retain_previous_for: timedelta) -> PublicationEvent:
        """Logically atomically publish this validated version.

        The logical main backend commits the `ACTIVE` run, active pointer, retention
        deadline, and publication event in one transaction after the vector version
        is rechecked.

        Args:
            retain_previous_for (timedelta): Positive rollback window for the
                previously active version. The caller owns this deployment policy.

        Returns:
            PublicationEvent: Committed active-pointer audit event.

        Raises:
            ProfilePublicationError: If readiness or compare-and-set publication fails.
        """

        self._expect(ProfileState.ACTIVE)
        retention = _positive_duration(retain_previous_for, field="retain_previous_for")
        vectors = cast(ArtifactManifest, self._run.vector_artifact)
        if not self._vectors.is_queryable(
            self._run.version_id,
            expected=vectors,
            expected_source_id=self._run.manifest.source_id,
            expected_column_ids=self._run.manifest.columns,
        ):
            self.fail(ProfileFailureCode.VECTOR_PUBLICATION_FAILED)
            raise ProfilePublicationError(
                f"vector version {self._run.version_id!r} is not queryable"
            )

        at = self._now()
        previous = self._store.active_pointer(self._run.manifest.source_id)
        event = PublicationEvent(
            event_id=uuid.uuid4().hex,
            source_id=self._run.manifest.source_id,
            action=PublicationAction.ACTIVATE,
            from_version_id=previous.version_id,
            to_version_id=self._run.version_id,
            at=at,
            retain_previous_until=(
                None if previous.version_id is None else at + retention
            ),
        )
        active = self._next_run(ProfileState.ACTIVE, at=at, detail="profile version activated")
        if not self._store.publish(
            active,
            event,
            expected_revision=self._run.revision,
            expected_active_pointer=previous,
        ):
            self.fail(ProfileFailureCode.ACTIVATION_FAILED)
            raise ProfilePublicationError("profile activation compare-and-set was rejected")
        self._run = active
        return event

    def fail(self, code: ProfileFailureCode) -> ProfileRun:
        """Stop an incomplete version without changing the active pointer.

        Args:
            code (ProfileFailureCode): Closed credential-free failure code.

        Returns:
            ProfileRun: Persisted `FAILED` run. Repeated calls are idempotent.

        Raises:
            ProfileTransitionError: If the version is already `ACTIVE`.
        """

        if self._run.state is ProfileState.FAILED:
            return self._run
        if self._run.state is ProfileState.ACTIVE:
            raise ProfileTransitionError("an ACTIVE version cannot transition to FAILED")
        safe_code = _failure_code(code)
        return self._transition(
            ProfileState.FAILED,
            detail="profile build failed",
            failure=safe_code,
        )

    def rollback(self, target_version_id: str, *, retain_current_for: timedelta) -> PublicationEvent:
        """Atomically switch the pointer from this active version to a retained one.

        Args:
            target_version_id (str): Previously active, retained target version.
            retain_current_for (timedelta): Positive rollback window for the version
                being replaced, allowing a subsequent roll-forward.

        Returns:
            PublicationEvent: Committed rollback audit event.

        Raises:
            ProfilePublicationError: If this run is not current, the target is not
                retained/queryable, or the pointer compare-and-set fails.
        """

        if self._run.state is not ProfileState.ACTIVE:
            raise ProfilePublicationError("rollback must be invoked from an ACTIVE run")
        target_id = _text(target_version_id, field="target_version_id", token=True)
        if target_id == self._run.version_id:
            raise ProfilePublicationError("rollback target is already active")
        retention = _positive_duration(retain_current_for, field="retain_current_for")
        current = self._store.active_pointer(self._run.manifest.source_id)
        if current.version_id != self._run.version_id:
            raise ProfilePublicationError("job version is no longer the active pointer")
        at = self._now()
        target = self._store.load_run(target_id)
        if target is None or target.manifest.source_id != self._run.manifest.source_id:
            raise ProfilePublicationError(f"rollback target {target_id!r} does not exist for this source")
        if not self._store.is_retained(target.manifest.source_id, target_id, at=at):
            raise ProfilePublicationError(f"rollback target {target_id!r} is not retained")
        try:
            target_stage = self._store.column_stage(target_id)
        except ProfileValidationError as exc:
            raise ProfilePublicationError(
                f"rollback target {target_id!r} has corrupted logical-main staging"
            ) from exc
        if (
            target_stage is None
            or target.main_artifact is None
            or target_stage.artifact() != target.main_artifact
        ):
            raise ProfilePublicationError(
                f"rollback target {target_id!r} no longer matches logical-main staging"
            )
        target_vectors = target.vector_artifact
        if (
            target_vectors is None
            or not self._vectors.is_queryable(
                target_id,
                expected=target_vectors,
                expected_source_id=target.manifest.source_id,
                expected_column_ids=target.manifest.columns,
            )
        ):
            raise ProfilePublicationError(
                f"rollback target {target_id!r} is not queryable in the vector backend"
            )
        event = PublicationEvent(
            event_id=uuid.uuid4().hex,
            source_id=self._run.manifest.source_id,
            action=PublicationAction.ROLLBACK,
            from_version_id=self._run.version_id,
            to_version_id=target_id,
            at=at,
            retain_previous_until=at + retention,
        )
        if not self._store.rollback(event, expected_active_pointer=current):
            raise ProfilePublicationError("profile rollback compare-and-set was rejected")
        return event

    def _expect(self, target: ProfileState) -> None:
        expected = _NEXT_STATE.get(self._run.state)
        if expected is not target:
            actual = "terminal" if expected is None else expected.value
            raise ProfileTransitionError(
                f"cannot transition {self._run.state.value} -> {target.value}; next state is {actual}"
            )

    def _check_artifact(self, artifact: ArtifactManifest) -> None:
        snapshot = self._run.snapshot
        if artifact.version_id != self._run.version_id:
            raise ValueError("artifact version_id must match the job")
        if snapshot is None or artifact.snapshot_id != snapshot.snapshot_id:
            raise ValueError("artifact snapshot_id must match the fixed source snapshot")

    def _now(self) -> datetime:
        at = _utc(self._clock(), field="clock result")
        if at < self._run.updated_at:
            raise ValueError("clock cannot move backwards during a profile job")
        return at

    def _next_run(
        self,
        target: ProfileState,
        *,
        at: datetime,
        detail: str,
        **updates: object,
    ) -> ProfileRun:
        self._expect(target)
        terminal = target in {ProfileState.ACTIVE, ProfileState.FAILED}
        return replace(
            self._run,
            state=target,
            updated_at=at,
            finished_at=at if terminal else None,
            revision=self._run.revision + 1,
            events=(*self._run.events, StateEvent(self._run.state, target, at, detail)),
            **updates,
        )

    def _transition(self, target: ProfileState, *, detail: str, **updates: object) -> ProfileRun:
        at = self._now()
        if target is ProfileState.FAILED:
            terminal = replace(
                self._run,
                state=target,
                updated_at=at,
                finished_at=at,
                revision=self._run.revision + 1,
                events=(*self._run.events, StateEvent(self._run.state, target, at, detail)),
                **updates,
            )
            candidate = terminal
        else:
            candidate = self._next_run(target, at=at, detail=detail, **updates)
        if not self._store.update_run(
            candidate,
            expected_revision=self._run.revision,
        ):
            raise ProfileConflictError(
                f"profile version {self._run.version_id!r} changed at revision {self._run.revision}"
            )
        self._run = candidate
        return candidate


def _positive_duration(value: timedelta, *, field: str) -> timedelta:
    if not isinstance(value, timedelta):
        raise TypeError(f"{field} must be a timedelta")
    if value <= timedelta(0):
        raise ValueError(f"{field} must be positive")
    return value


def _check_publication(
    run: ProfileRun,
    event: PublicationEvent,
    expected_revision: int,
    expected_active_pointer: ActiveProfilePointer,
) -> None:
    if run.state is not ProfileState.ACTIVE or run.revision != expected_revision + 1:
        raise ValueError("published run must be ACTIVE at expected_revision + 1")
    if event.action is not PublicationAction.ACTIVATE:
        raise ValueError("publish requires an activation event")
    if event.source_id != run.manifest.source_id or event.to_version_id != run.version_id:
        raise ValueError("activation event must match the published run")
    if expected_active_pointer.source_id != event.source_id:
        raise ValueError("expected active pointer must match the activation source")
    if event.from_version_id != expected_active_pointer.version_id:
        raise ValueError("activation event must start from expected active pointer")
    if event.from_version_id is None and event.retain_previous_until is not None:
        raise ValueError("first activation cannot retain a nonexistent previous version")
    if event.from_version_id is not None and event.retain_previous_until is None:
        raise ValueError("replacement activation must retain the previous version")
    main_artifact = run.main_artifact
    vector_artifact = run.vector_artifact
    if main_artifact is None or vector_artifact is None:
        raise ValueError("published run requires logical-main and vector artifacts")
    if (
        main_artifact.snapshot_id != vector_artifact.snapshot_id
        or main_artifact.item_count != vector_artifact.item_count
        or main_artifact.digest != vector_artifact.digest
    ):
        raise ValueError("published logical-main and vector artifacts must reconcile")


_RUN_EVIDENCE_FIELDS = (
    "snapshot",
    "scan_id",
    "facts",
    "source_evidence",
    "llm_profile",
    "main_artifact",
    "vector_artifact",
    "validation",
    "failure",
)
_ALLOWED_TRANSITION_FIELDS = {
    ProfileState.SNAPSHOT_FIXED: frozenset({"snapshot"}),
    ProfileState.FULL_SCAN: frozenset({"scan_id"}),
    ProfileState.FACTS_READY: frozenset({"facts", "source_evidence"}),
    ProfileState.LLM_PROFILE: frozenset({"llm_profile"}),
    ProfileState.MAIN_READY: frozenset({"main_artifact"}),
    ProfileState.VECTOR_READY: frozenset({"vector_artifact"}),
    ProfileState.VALIDATED: frozenset({"validation"}),
    ProfileState.ACTIVE: frozenset(),
    ProfileState.FAILED: frozenset({"validation", "failure"}),
}


def _check_run_derivation(
    current: ProfileRun,
    candidate: ProfileRun,
    expected_revision: int,
) -> None:
    """Reject payload replacement unless it is one immutable, legal transition."""

    if current.revision != expected_revision:
        raise ValueError("persisted run revision does not match expected_revision")
    if current.state in {ProfileState.ACTIVE, ProfileState.FAILED}:
        raise ValueError("terminal profile runs cannot be replaced")
    if (
        candidate.version_id != current.version_id
        or candidate.manifest != current.manifest
        or candidate.started_at != current.started_at
        or candidate.revision != current.revision + 1
    ):
        raise ValueError("replacement run changed immutable identity or revision")
    expected = _NEXT_STATE[current.state]
    if candidate.state not in {expected, ProfileState.FAILED}:
        raise ValueError("replacement run is not the next legal state")
    if (
        len(candidate.events) != len(current.events) + 1
        or candidate.events[:-1] != current.events
    ):
        raise ValueError("replacement run must append exactly one audit event")
    event = candidate.events[-1]
    if (
        event.from_state is not current.state
        or event.to_state is not candidate.state
        or event.at != candidate.updated_at
        or event.at < current.updated_at
    ):
        raise ValueError("replacement run audit event does not match its transition")
    allowed = _ALLOWED_TRANSITION_FIELDS[candidate.state]
    for field in _RUN_EVIDENCE_FIELDS:
        before = getattr(current, field)
        after = getattr(candidate, field)
        if before is not None and after != before:
            raise ValueError(f"replacement run changed immutable {field}")
        if field not in allowed and after != before:
            raise ValueError(f"transition cannot change {field}")


def _verified_stage(
    stage: ColumnStage,
    records: tuple[ColumnProfileRecord, ...],
) -> ColumnStage:
    actual = ColumnStage(
        version_id=stage.version_id,
        snapshot_id=stage.snapshot_id,
        generation=stage.generation,
        item_count=len(records),
        digest=column_records_digest(records),
    )
    if actual != stage:
        raise ProfileValidationError(
            "staged column count or content digest does not match its generation"
        )
    return stage


def _check_rollback(
    event: PublicationEvent,
    expected_active_pointer: ActiveProfilePointer,
) -> None:
    if event.action is not PublicationAction.ROLLBACK:
        raise ValueError("rollback requires a rollback event")
    if expected_active_pointer.source_id != event.source_id:
        raise ValueError("expected active pointer must match the rollback source")
    if expected_active_pointer.version_id is None:
        raise ValueError("rollback requires an active version")
    if event.from_version_id != expected_active_pointer.version_id:
        raise ValueError("rollback event must start from expected active pointer")
    if event.to_version_id == expected_active_pointer.version_id:
        raise ValueError("rollback target must differ from the active version")
    if event.retain_previous_until is None:
        raise ValueError("rollback must retain the version it replaces")


def _check_staging(
    run: ProfileRun | None,
    version_id: str,
    records: tuple[ColumnProfileRecord, ...],
) -> None:
    if run is None:
        raise ProfileTransitionError(f"profile version {version_id!r} does not exist")
    if run.state is not ProfileState.LLM_PROFILE:
        raise ProfileTransitionError(
            f"column staging requires LLM_PROFILE, got {run.state.value}"
        )
    snapshot = cast(SourceSnapshot, run.snapshot)
    column_ids: set[str] = set()
    for record in records:
        if record.version_id != version_id:
            raise ValueError("all staged records must match version_id")
        if record.source_id != run.manifest.source_id:
            raise ValueError("all staged records must match the run source_id")
        if record.snapshot_id != snapshot.snapshot_id:
            raise ValueError("all staged records must match the fixed snapshot_id")
        if record.column_id in column_ids:
            raise ValueError(f"duplicate staged column {record.column_id!r}")
        column_ids.add(record.column_id)
        relation = record.relation_id
        if relation not in run.manifest.relations:
            raise ValueError(f"staged relation {relation!r} is outside the manifest")
        if run.manifest.require_llm_validation and not record.llm_validated:
            raise ValueError(f"staged column {record.column_id!r} has not passed LLM validation")
    expected = set(run.manifest.columns)
    if column_ids != expected:
        missing = ", ".join(sorted(expected - column_ids)) or "none"
        extra = ", ".join(sorted(column_ids - expected)) or "none"
        raise ValueError(f"staged columns must exactly match the manifest; missing: {missing}; extra: {extra}")


def column_records_digest(records: tuple[ColumnProfileRecord, ...]) -> str:
    """Return the canonical digest used by main staging and vector sealing."""
    payload = [_column_values(record) for record in sorted(records, key=lambda item: item.column_id)]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _stage_from_mapping(row: object) -> ColumnStage:
    values = cast(dict[str, object], row)
    return ColumnStage(
        version_id=cast(str, values["version_id"]),
        snapshot_id=cast(str, values["snapshot_id"]),
        generation=cast(int, values["generation"]),
        item_count=cast(int, values["item_count"]),
        digest=cast(str, values["digest"]),
    )


def _column_values(record: ColumnProfileRecord) -> dict[str, object]:
    return {
        "source_id": record.source_id,
        "version_id": record.version_id,
        "snapshot_id": record.snapshot_id,
        "schema_name": record.schema_name,
        "table_name": record.table_name,
        "column_name": record.column_name,
        "data_type": record.data_type,
        "metrics_json": record.metrics_json,
        "profile_text": record.profile_text,
        "fact_digest": record.fact_digest,
        "llm_validated": record.llm_validated,
    }


def _column_from_mapping(row: object) -> ColumnProfileRecord:
    values = cast(dict[str, object], row)
    return ColumnProfileRecord(
        source_id=cast(str, values["source_id"]),
        version_id=cast(str, values["version_id"]),
        snapshot_id=cast(str, values["snapshot_id"]),
        schema_name=cast(str, values["schema_name"]),
        table_name=cast(str, values["table_name"]),
        column_name=cast(str, values["column_name"]),
        data_type=cast(str, values["data_type"]),
        metrics_json=cast(str, values["metrics_json"]),
        profile_text=cast(str, values["profile_text"]),
        fact_digest=cast(str, values["fact_digest"]),
        llm_validated=cast(bool, values["llm_validated"]),
    )


def _stored_datetime(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _run_values(run: ProfileRun) -> dict[str, object]:
    return {
        "version_id": run.version_id,
        "source_id": run.manifest.source_id,
        "state": run.state.value,
        "revision": run.revision,
        "payload": _run_to_json(run),
        "retained_until": None,
        "started_at": run.started_at,
        "updated_at": run.updated_at,
    }


def _event_values(event: PublicationEvent) -> dict[str, object]:
    return {
        "event_id": event.event_id,
        "source_id": event.source_id,
        "action": event.action.value,
        "from_version_id": event.from_version_id,
        "to_version_id": event.to_version_id,
        "at": event.at,
        "retain_previous_until": event.retain_previous_until,
    }


def _event_from_mapping(row: object) -> PublicationEvent:
    values = cast(dict[str, object], row)
    return PublicationEvent(
        event_id=cast(str, values["event_id"]),
        source_id=cast(str, values["source_id"]),
        action=PublicationAction(cast(str, values["action"])),
        from_version_id=cast(str | None, values["from_version_id"]),
        to_version_id=cast(str, values["to_version_id"]),
        at=cast(datetime, _stored_datetime(cast(datetime, values["at"]))),
        retain_previous_until=_stored_datetime(cast(datetime | None, values["retain_previous_until"])),
    )


def _artifact_to_dict(artifact: ArtifactManifest | None) -> dict[str, object] | None:
    if artifact is None:
        return None
    return {
        "version_id": artifact.version_id,
        "snapshot_id": artifact.snapshot_id,
        "item_count": artifact.item_count,
        "digest": artifact.digest,
        "references": list(artifact.references),
    }


def _artifact_from_dict(value: object) -> ArtifactManifest | None:
    if value is None:
        return None
    data = cast(dict[str, object], value)
    return ArtifactManifest(
        version_id=cast(str, data["version_id"]),
        snapshot_id=cast(str, data["snapshot_id"]),
        item_count=cast(int, data["item_count"]),
        digest=cast(str, data["digest"]),
        references=tuple(cast(list[str], data["references"])),
    )


def _run_to_json(run: ProfileRun) -> str:
    snapshot = run.snapshot
    validation = run.validation
    payload = {
        "version_id": run.version_id,
        "state": run.state.value,
        "manifest": {
            "source_id": run.manifest.source_id,
            "relations": list(run.manifest.relations),
            "columns": list(run.manifest.columns),
            "schema_digest": run.manifest.schema_digest,
            "require_llm_validation": run.manifest.require_llm_validation,
        },
        "started_at": run.started_at.isoformat(),
        "updated_at": run.updated_at.isoformat(),
        "finished_at": None if run.finished_at is None else run.finished_at.isoformat(),
        "revision": run.revision,
        "events": [
            {
                "from_state": None if event.from_state is None else event.from_state.value,
                "to_state": event.to_state.value,
                "at": event.at.isoformat(),
                "detail": event.detail,
            }
            for event in run.events
        ],
        "snapshot": None
        if snapshot is None
        else {
            "source_id": snapshot.source_id,
            "snapshot_id": snapshot.snapshot_id,
            "strategy": snapshot.strategy,
            "scope_digest": snapshot.scope_digest,
            "fixed_at": snapshot.fixed_at.isoformat(),
            "binding_reference": snapshot.binding_reference,
            "valid_until": None if snapshot.valid_until is None else snapshot.valid_until.isoformat(),
        },
        "scan_id": run.scan_id,
        "facts": _artifact_to_dict(run.facts),
        "source_evidence": None
        if run.source_evidence is None
        else {
            "version_id": run.source_evidence.version_id,
            "source_id": run.source_evidence.source_id,
            "snapshot_id": run.source_evidence.snapshot_id,
            "scope_digest": run.source_evidence.scope_digest,
            "query_ids": list(run.source_evidence.query_ids),
            "plan_digest": run.source_evidence.plan_digest,
            "validation_id": run.source_evidence.validation_id,
            "binding_reference": run.source_evidence.binding_reference,
            "result_digest": run.source_evidence.result_digest,
            "observed_at": run.source_evidence.observed_at.isoformat(),
            "exact": run.source_evidence.exact,
            "returns_raw_rows": run.source_evidence.returns_raw_rows,
            "binding_valid": run.source_evidence.binding_valid,
        },
        "llm_profile": _artifact_to_dict(run.llm_profile),
        "main_artifact": _artifact_to_dict(run.main_artifact),
        "vector_artifact": _artifact_to_dict(run.vector_artifact),
        "validation": None
        if validation is None
        else {
            "version_id": validation.version_id,
            "snapshot_id": validation.snapshot_id,
            "checked_at": validation.checked_at.isoformat(),
            "checks": [
                {"name": check.name, "passed": check.passed, "detail": check.detail}
                for check in validation.checks
            ],
        },
        "failure": run.failure,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _run_from_json(payload: str) -> ProfileRun:
    try:
        data = json.loads(payload)
        if not isinstance(data, dict):
            raise TypeError("run payload must decode to an object")
        manifest_data = cast(dict[str, object], data["manifest"])
        snapshot_data = cast(dict[str, object] | None, data["snapshot"])
        validation_data = cast(dict[str, object] | None, data["validation"])
        evidence_data = cast(dict[str, object] | None, data.get("source_evidence"))
        manifest = ProfileManifest(
            source_id=cast(str, manifest_data["source_id"]),
            relations=tuple(cast(list[str], manifest_data["relations"])),
            columns=tuple(cast(list[str], manifest_data["columns"])),
            schema_digest=cast(str, manifest_data["schema_digest"]),
            require_llm_validation=cast(bool, manifest_data.get("require_llm_validation", True)),
        )
        snapshot = None
        if snapshot_data is not None:
            snapshot = SourceSnapshot(
                source_id=cast(str, snapshot_data["source_id"]),
                snapshot_id=cast(str, snapshot_data["snapshot_id"]),
                strategy=cast(str, snapshot_data["strategy"]),
                scope_digest=cast(str, snapshot_data["scope_digest"]),
                fixed_at=datetime.fromisoformat(cast(str, snapshot_data["fixed_at"])),
                binding_reference=cast(str, snapshot_data["binding_reference"]),
                valid_until=None
                if snapshot_data.get("valid_until") is None
                else datetime.fromisoformat(cast(str, snapshot_data["valid_until"])),
            )
        validation = None
        if validation_data is not None:
            validation = ValidationReport(
                version_id=cast(str, validation_data["version_id"]),
                snapshot_id=cast(str, validation_data["snapshot_id"]),
                checked_at=datetime.fromisoformat(cast(str, validation_data["checked_at"])),
                checks=tuple(
                    ValidationCheck(
                        name=cast(str, check["name"]),
                        passed=cast(bool, check["passed"]),
                        detail=cast(str, check["detail"]),
                    )
                    for check in cast(list[dict[str, object]], validation_data["checks"])
                ),
            )
        source_evidence = None
        if evidence_data is not None:
            source_evidence = SourceScanEvidence(
                version_id=cast(str, evidence_data["version_id"]),
                source_id=cast(str, evidence_data["source_id"]),
                snapshot_id=cast(str, evidence_data["snapshot_id"]),
                scope_digest=cast(str, evidence_data["scope_digest"]),
                query_ids=tuple(cast(list[str], evidence_data["query_ids"])),
                plan_digest=cast(str, evidence_data["plan_digest"]),
                validation_id=cast(str, evidence_data["validation_id"]),
                binding_reference=cast(str, evidence_data["binding_reference"]),
                result_digest=cast(str, evidence_data["result_digest"]),
                observed_at=datetime.fromisoformat(cast(str, evidence_data["observed_at"])),
                exact=cast(bool, evidence_data["exact"]),
                returns_raw_rows=cast(bool, evidence_data["returns_raw_rows"]),
                binding_valid=cast(bool, evidence_data["binding_valid"]),
            )
        return ProfileRun(
            version_id=cast(str, data["version_id"]),
            state=ProfileState(cast(str, data["state"])),
            manifest=manifest,
            started_at=datetime.fromisoformat(cast(str, data["started_at"])),
            updated_at=datetime.fromisoformat(cast(str, data["updated_at"])),
            finished_at=None
            if data["finished_at"] is None
            else datetime.fromisoformat(cast(str, data["finished_at"])),
            revision=cast(int, data["revision"]),
            events=tuple(
                StateEvent(
                    from_state=None
                    if event["from_state"] is None
                    else ProfileState(cast(str, event["from_state"])),
                    to_state=ProfileState(cast(str, event["to_state"])),
                    at=datetime.fromisoformat(cast(str, event["at"])),
                    detail=cast(str, event["detail"]),
                )
                for event in cast(list[dict[str, object]], data["events"])
            ),
            snapshot=snapshot,
            scan_id=cast(str | None, data["scan_id"]),
            facts=_artifact_from_dict(data["facts"]),
            source_evidence=source_evidence,
            llm_profile=_artifact_from_dict(data["llm_profile"]),
            main_artifact=_artifact_from_dict(data["main_artifact"]),
            vector_artifact=_artifact_from_dict(data["vector_artifact"]),
            validation=validation,
            failure=None
            if data["failure"] is None
            else ProfileFailureCode(cast(str, data["failure"])),
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        raise ProfileJobError("invalid persisted profile run") from None
