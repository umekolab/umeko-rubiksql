"""Execute one exact external-source profile plan and build bounded records.

The adapter is intentionally synchronous and single-relation.  It keeps aggregate
facts only for the lifetime of one :class:`ProfileBatch` execution, never returns raw
source rows, and leaves scheduling and durable recovery to deployment code.
"""

from __future__ import annotations

__all__ = ["DeterministicProfileAdapter"]

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any, cast

import sqlalchemy as sa

from .profile_batch import (
    ProfileBatchBuild,
    ProfileBatchRequest,
    ProfileVectorPublisher,
)
from .profile_job import (
    MAX_METRIC_VALUE_CHARS,
    MAX_PROFILE_TEXT_CHARS,
    REQUIRED_VALIDATION_CHECKS,
    ArtifactManifest,
    ColumnProfileRecord,
    ProfileManifest,
    ProfileRun,
    ProfileState,
    ProfileStore,
    SourceScanEvidence,
    SourceSnapshot as JobSourceSnapshot,
    ValidationCheck,
    ValidationReport,
)
from .profile_sources import (
    ColumnProfileContract,
    ExactFactsArtifact,
    ExactProfilePlan,
    HiveSnapshotBinding,
    ProfileJobHandoff,
    ProfileQuery,
    SnapshotObservation,
    ValidatedProfileResult,
)
from .redaction import public_error_envelope


_JOB_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,254}$")
_VALIDATION_ORDER = (
    "source_coverage",
    "snapshot_consistency",
    "fact_invariants",
    "main_vector_reconciliation",
    "llm_profile_integrity",
)
if frozenset(_VALIDATION_ORDER) != REQUIRED_VALIDATION_CHECKS:
    raise RuntimeError("profile adapter validation checks do not match the job contract")


@dataclass(frozen=True, slots=True)
class _ColumnFacts:
    contract: ColumnProfileContract
    metrics: dict[str, object]
    digest: str
    truncated_top_values: int


@dataclass(frozen=True, slots=True)
class _FactSet:
    columns: tuple[_ColumnFacts, ...]
    digest: str
    query_ids: tuple[str, ...]


def _digest(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def _utc(value: datetime, *, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _count(value: object, *, field: str, positive: bool = False) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < int(positive):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"{field} must be a {qualifier} integer")
    return value


def _scalar(value: object, *, field: str) -> object:
    normalized: object
    if value is None or isinstance(value, (bool, int, str)):
        normalized = value
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field} must be finite")
        normalized = value
    elif isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{field} must be finite")
        normalized = str(value)
    elif isinstance(value, datetime):
        normalized = value.isoformat()
    elif isinstance(value, date):
        normalized = value.isoformat()
    elif isinstance(value, (bytes, bytearray, memoryview)):
        normalized = bytes(value).hex()
    else:
        raise TypeError(
            f"{field} has unsupported aggregate value type {type(value).__name__}"
        )
    if isinstance(normalized, str):
        if "\x00" in normalized:
            raise ValueError(f"{field} cannot contain NUL characters")
        if len(normalized) > MAX_METRIC_VALUE_CHARS:
            raise ValueError(
                f"{field} exceeds the bounded {MAX_METRIC_VALUE_CHARS}-character "
                "profile metric contract"
            )
    return normalized


def _top_value(value: object, *, truncated: bool, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be text because the plan casts top values")
    if "\x00" in value:
        raise ValueError(f"{field} cannot contain NUL characters")
    needs_marker = truncated or len(value) > MAX_METRIC_VALUE_CHARS
    if not needs_marker:
        return value
    return value[: MAX_METRIC_VALUE_CHARS - 1] + "…"


def _binding_reference(plan: ExactProfilePlan) -> str:
    binding = plan.snapshot.hive_binding
    if binding is not None:
        if _JOB_TOKEN_RE.fullmatch(binding.binding_id):
            return binding.binding_id
        return _digest({"binding_id": binding.binding_id})
    reference = f"oracle-scn:{plan.snapshot.snapshot_id}"
    return reference if _JOB_TOKEN_RE.fullmatch(reference) else _digest(reference)


class DeterministicProfileAdapter:
    """Execute and validate one plan without invoking an LLM.

    The caller supplies the same logical-main store and logical-vector publisher
    passed to :class:`ProfileBatch`.  A Hive `manifest-lease` additionally requires
    an authority callback that confirms the binding before and after the scan.

    Args:
        database (Any): Caller-owned HeavenBase database facade returned by
            `SourceSpec.database()`.  It must support `execute` with the HeavenBase
            SQL response contract.
        store (ProfileStore): Logical-main publication repository.
        vectors (ProfileVectorPublisher): Logical-vector publisher and readiness
            probe.
        clock (Callable[[], datetime] | None): UTC-aware evidence clock.  It
            defaults to the current UTC time.
        hive_lease_verifier (Callable[[HiveSnapshotBinding], bool] | None):
            Deployment-owned manifest-lease authority check.  It must return the
            literal `True` while the exact binding and source revision remain held.

    Notes:
        This object is intentionally scoped to one batch execution.  It retains
        bounded aggregate facts in memory only until publication validation ends.
    """

    def __init__(
        self,
        database: Any,
        *,
        store: ProfileStore,
        vectors: ProfileVectorPublisher,
        clock: Callable[[], datetime] | None = None,
        hive_lease_verifier: Callable[[HiveSnapshotBinding], bool] | None = None,
    ) -> None:
        if not hasattr(database, "execute"):
            raise TypeError("database must provide the HeavenBase execute contract")
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable")
        if hive_lease_verifier is not None and not callable(hive_lease_verifier):
            raise TypeError("hive_lease_verifier must be callable")
        self._database = database
        self._store = store
        self._vectors = vectors
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._hive_lease_verifier = hive_lease_verifier
        self._request: ProfileBatchRequest | None = None
        self._plan: ExactProfilePlan | None = None
        self._snapshot: JobSourceSnapshot | None = None
        self._validated: ValidatedProfileResult | None = None
        self._facts: _FactSet | None = None
        self._build: ProfileBatchBuild | None = None
        self._lease_verified_after_scan = False

    def snapshot(
        self,
        request: ProfileBatchRequest,
        plan: ExactProfilePlan,
    ) -> JobSourceSnapshot:
        """Establish the plan's credential-free source evidence.

        Args:
            request (ProfileBatchRequest): Validated single-relation request.
            plan (ExactProfilePlan): Plan carrying the current job version.

        Returns:
            JobSourceSnapshot: Provider evidence accepted by the profile job.

        Raises:
            ValueError: If the request and plan do not describe one exact source.
            RuntimeError: If a manifest lease lacks a successful authority check.
        """
        self._bind(request, plan)
        binding = plan.snapshot.hive_binding
        if binding is not None and binding.kind == "manifest-lease":
            self._verify_manifest_lease(binding, phase="snapshot")
        if self._snapshot is None:
            fixed_at = plan.planned_at if binding is None else binding.verified_at
            self._snapshot = JobSourceSnapshot(
                source_id=request.source.source_id,
                snapshot_id=plan.snapshot.snapshot_id,
                strategy=plan.queries[0].metadata.snapshot_enforcement,
                scope_digest=plan.snapshot.scope_digest,
                fixed_at=fixed_at,
                binding_reference=_binding_reference(plan),
                valid_until=None if binding is None else binding.lease_expires_at,
            )
        return self._snapshot

    def execute_source(
        self,
        request: ProfileBatchRequest,
        plan: ExactProfilePlan,
    ) -> ValidatedProfileResult:
        """Execute every planned aggregate and seal its provider evidence.

        Args:
            request (ProfileBatchRequest): Request previously bound by `snapshot`.
            plan (ExactProfilePlan): Exact plan previously bound by `snapshot`.

        Returns:
            ValidatedProfileResult: Plan-validated aggregate facts and observation.

        Raises:
            RuntimeError: If snapshot establishment did not precede execution.
            ValueError: If a response is partial, malformed, inconsistent, or no
                longer covered by its snapshot evidence.
        """
        self._require_bound(request, plan)
        if self._snapshot is None:
            raise RuntimeError("snapshot must be established before source execution")
        if self._validated is not None:
            return self._validated

        rows_by_query: dict[str, tuple[dict[str, object], ...]] = {}
        for query in plan.queries:
            self._ensure_lease_time(plan, phase=f"before {query.query_id}")
            rows_by_query[query.query_id] = self._execute_query(query)

        binding = plan.snapshot.hive_binding
        if binding is not None and binding.kind == "manifest-lease":
            self._ensure_lease_time(plan, phase="after source scan")
            self._verify_manifest_lease(binding, phase="post-scan")
            self._lease_verified_after_scan = True
        observed_at = self._now()
        self._ensure_lease_time(plan, phase="at post-scan observation")

        facts = self._build_facts(plan, rows_by_query)
        observation = SnapshotObservation(
            version_id=plan.version_id,
            snapshot_id=plan.snapshot.snapshot_id,
            scope_digest=plan.snapshot.scope_digest,
            plan_digest=plan.plan_digest,
            observed_at=observed_at,
            query_ids=facts.query_ids,
            binding_id=None if binding is None else binding.binding_id,
            source_revision=None if binding is None else binding.source_revision,
            lease_id=None if binding is None else binding.lease_id,
            lease_active=(
                True
                if binding is not None
                and binding.kind == "manifest-lease"
                and self._lease_verified_after_scan
                else None
            ),
        )
        artifact = ExactFactsArtifact(
            version_id=plan.version_id,
            source_id=request.source.source_id,
            snapshot_id=plan.snapshot.snapshot_id,
            scope_digest=plan.snapshot.scope_digest,
            plan_digest=plan.plan_digest,
            query_ids=facts.query_ids,
            item_count=len(facts.columns),
            digest=facts.digest,
        )
        self._facts = facts
        self._validated = plan.validate_result(observation, artifact)
        return self._validated

    def build_profiles(
        self,
        request: ProfileBatchRequest,
        run: ProfileRun,
        handoff: ProfileJobHandoff,
    ) -> ProfileBatchBuild:
        """Build deterministic bounded column descriptions from exact facts.

        Args:
            request (ProfileBatchRequest): Bound single-relation request.
            run (ProfileRun): Durable run in `FACTS_READY` state.
            handoff (ProfileJobHandoff): Sealed provider result accepted by the job.

        Returns:
            ProfileBatchBuild: Complete column records and deterministic
            description artifact.

        Raises:
            RuntimeError: If source execution did not produce sealed facts first.
            ValueError: If run or handoff identity differs from those facts.
        """
        plan = self._require_request(request)
        if self._validated is None or self._facts is None:
            raise RuntimeError("source facts must be validated before profiles are built")
        expected_handoff = self._validated.to_profile_job()
        if handoff != expected_handoff:
            raise ValueError("profile handoff does not match this adapter's sealed facts")
        if (
            run.state is not ProfileState.FACTS_READY
            or run.version_id != plan.version_id
            or run.facts != ArtifactManifest(**handoff.facts_fields())
        ):
            raise ValueError("profile run does not match the sealed FACTS_READY handoff")
        if self._build is not None:
            return self._build

        schema_name = cast(str, request.table.schema)
        records = tuple(
            ColumnProfileRecord(
                source_id=request.source.source_id,
                version_id=run.version_id,
                snapshot_id=handoff.snapshot_id,
                schema_name=schema_name,
                table_name=request.table.name,
                column_name=facts.contract.column.name,
                data_type=facts.contract.column.data_type,
                metrics_json=json.dumps(
                    facts.metrics,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                ),
                profile_text=self._profile_text(request, facts),
                fact_digest=facts.digest,
                # There is no LLM portion in Phase 1.  The complete deterministic
                # description is schema- and fact-validated, so this predicate is
                # vacuously true rather than bypassed.
                llm_validated=True,
            )
            for facts in self._facts.columns
        )
        description_digest = _digest(
            [
                {
                    "column_id": record.column_id,
                    "fact_digest": record.fact_digest,
                    "profile_text": record.profile_text,
                    "validated": record.llm_validated,
                }
                for record in records
            ]
        )
        self._build = ProfileBatchBuild(
            records=records,
            llm_artifact=ArtifactManifest(
                version_id=run.version_id,
                snapshot_id=handoff.snapshot_id,
                item_count=len(records),
                digest=description_digest,
                references=(handoff.validation_id, handoff.facts_digest),
            ),
        )
        return self._build

    def validation_report(
        self,
        request: ProfileBatchRequest,
        run: ProfileRun,
    ) -> ValidationReport:
        """Evaluate every required publication check against this exact batch.

        Args:
            request (ProfileBatchRequest): Bound single-relation request.
            run (ProfileRun): Durable candidate in `VECTOR_READY` state.

        Returns:
            ValidationReport: All names in `REQUIRED_VALIDATION_CHECKS`, with no
            provider-dependent omissions.

        Raises:
            RuntimeError: If deterministic profiles were not built first.
            ValueError: If the request is not the adapter's bound request.
        """
        plan = self._require_request(request)
        if self._validated is None or self._facts is None or self._build is None:
            raise RuntimeError("profiles must be built before publication validation")
        if run.state is not ProfileState.VECTOR_READY:
            raise ValueError("publication validation requires a VECTOR_READY run")

        evidence = run.source_evidence
        expected_query_ids = tuple(query.query_id for query in plan.queries)
        source_coverage = bool(
            run.facts is not None
            and evidence is not None
            and run.facts.item_count == len(request.manifest.columns)
            and evidence.query_ids == expected_query_ids
            and evidence.exact
            and not evidence.returns_raw_rows
        )
        snapshot_consistency = bool(
            run.snapshot == self._snapshot
            and evidence is not None
            and evidence.snapshot_id == plan.snapshot.snapshot_id
            and evidence.scope_digest == plan.snapshot.scope_digest
            and evidence.plan_digest == plan.plan_digest
            and evidence.binding_valid
        )
        expected_columns = tuple(request.manifest.columns)
        records = self._build.records
        fact_invariants = bool(
            run.facts is not None
            and run.facts.digest == self._facts.digest
            and tuple(record.column_id for record in records) == expected_columns
            and tuple(record.fact_digest for record in records)
            == tuple(facts.digest for facts in self._facts.columns)
            and all(record.llm_validated for record in records)
        )
        main_vector_reconciliation = bool(
            run.main_artifact is not None
            and run.vector_artifact == run.main_artifact
            and self._store.count_columns(run.version_id) == len(records)
            and self._vectors.is_queryable(
                run.version_id,
                expected=run.vector_artifact,
                expected_source_id=request.source.source_id,
                expected_column_ids=expected_columns,
            )
        )
        llm_profile_integrity = bool(
            run.llm_profile == self._build.llm_artifact
            and self._build.llm_artifact.item_count == len(records)
            and (
                not request.manifest.require_llm_validation
                or all(record.llm_validated for record in records)
            )
        )
        outcomes = {
            "source_coverage": source_coverage,
            "snapshot_consistency": snapshot_consistency,
            "fact_invariants": fact_invariants,
            "main_vector_reconciliation": main_vector_reconciliation,
            "llm_profile_integrity": llm_profile_integrity,
        }
        details = {
            "source_coverage": "every planned aggregate query and manifest column is covered",
            "snapshot_consistency": "snapshot, scope, plan, and provider evidence reconcile",
            "fact_invariants": "bounded deterministic column facts and digests reconcile",
            "main_vector_reconciliation": "logical main/vector artifacts and queryability reconcile",
            "llm_profile_integrity": "deterministic description artifact is schema- and fact-valid; no LLM invoked",
        }
        return ValidationReport(
            version_id=run.version_id,
            snapshot_id=plan.snapshot.snapshot_id,
            checked_at=self._now(),
            checks=tuple(
                ValidationCheck(
                    name=name,
                    passed=outcomes[name],
                    detail=details[name] if outcomes[name] else f"{name} failed",
                )
                for name in _VALIDATION_ORDER
            ),
        )

    def verify_snapshot(
        self,
        version_id: str,
        manifest: ProfileManifest,
        snapshot: JobSourceSnapshot,
    ) -> bool:
        """Verify that the core received this adapter's exact issued snapshot.

        Args:
            version_id (str): Candidate profile version.
            manifest (ProfileManifest): Candidate source manifest.
            snapshot (JobSourceSnapshot): Snapshot evidence presented to the job.

        Returns:
            bool: Whether every identity field matches the bound plan and request.
        """
        return bool(
            self._request is not None
            and self._plan is not None
            and self._snapshot is not None
            and version_id == self._plan.version_id
            and manifest == self._request.manifest
            and snapshot == self._snapshot
        )

    def verify_scan(
        self,
        manifest: ProfileManifest,
        snapshot: JobSourceSnapshot,
        artifact: ArtifactManifest,
        evidence: SourceScanEvidence,
    ) -> bool:
        """Verify that the core received this adapter's sealed scan result.

        Args:
            manifest (ProfileManifest): Candidate source manifest.
            snapshot (JobSourceSnapshot): Previously accepted snapshot evidence.
            artifact (ArtifactManifest): Exact aggregate artifact.
            evidence (SourceScanEvidence): Post-query provider evidence.

        Returns:
            bool: Whether the complete handoff is identical to the sealed result.
        """
        if self._request is None or self._validated is None or self._snapshot is None:
            return False
        handoff = self._validated.to_profile_job()
        return bool(
            manifest == self._request.manifest
            and snapshot == self._snapshot
            and artifact == ArtifactManifest(**handoff.facts_fields())
            and evidence == SourceScanEvidence(**handoff.source_evidence_fields())
        )

    def _bind(self, request: ProfileBatchRequest, plan: ExactProfilePlan) -> None:
        if not isinstance(request, ProfileBatchRequest):
            raise TypeError("request must be a ProfileBatchRequest")
        if not isinstance(plan, ExactProfilePlan):
            raise TypeError("plan must be an ExactProfilePlan")
        expected_provider = "oracle" if request.source.provider == "oracle" else "trino-hive"
        if (
            plan.version_id != request.version_id
            or plan.table != request.table
            or plan.snapshot != request.snapshot
            or plan.provider != expected_provider
            or any(query.metadata.returns_raw_rows for query in plan.queries)
        ):
            raise ValueError("profile request and plan do not describe one exact source")
        if self._plan is not None and self._plan != plan:
            raise RuntimeError("one deterministic adapter cannot execute multiple profile plans")
        self._request = request
        self._plan = plan

    def _require_bound(
        self,
        request: ProfileBatchRequest,
        plan: ExactProfilePlan,
    ) -> None:
        if self._request != request or self._plan != plan:
            raise ValueError("profile request and plan are not bound to this adapter")

    def _require_request(self, request: ProfileBatchRequest) -> ExactProfilePlan:
        if self._request != request or self._plan is None:
            raise ValueError("profile request is not bound to this adapter")
        return self._plan

    def _now(self) -> datetime:
        return _utc(self._clock(), field="profile adapter clock result")

    def _verify_manifest_lease(
        self,
        binding: HiveSnapshotBinding,
        *,
        phase: str,
    ) -> None:
        verifier = self._hive_lease_verifier
        if verifier is None:
            raise RuntimeError(
                "Hive manifest-lease execution requires a deployment-owned lease authority verifier"
            )
        if verifier(binding) is not True:
            raise RuntimeError(f"Hive manifest lease authority rejected the {phase} binding")

    def _ensure_lease_time(self, plan: ExactProfilePlan, *, phase: str) -> None:
        binding = plan.snapshot.hive_binding
        if binding is None or binding.kind != "manifest-lease":
            return
        expires_at = binding.lease_expires_at
        if expires_at is None or self._now() >= expires_at:
            raise RuntimeError(f"Hive manifest lease expired {phase}")

    def _execute_query(self, query: ProfileQuery) -> tuple[dict[str, object], ...]:
        max_rows = 1
        if query.kind == "top-k":
            top_k = query.parameters().get("top_k")
            max_rows = len(query.columns) * _count(top_k, field="top_k", positive=True)
        try:
            response = self._database.execute(
                sa.text(query.sql),
                query.parameters(),
                readonly=True,
                safe=False,
            )
        except Exception as exc:
            raise RuntimeError(
                public_error_envelope(
                    exc,
                    code="SOURCE_QUERY_FAILED",
                    stage="SOURCE_EXECUTE",
                )
            ) from None
        try:
            if getattr(response, "ok", False) is not True:
                response.raise_on_error()
                raise RuntimeError(f"source aggregate {query.query_id!r} failed")
            columns = tuple(response.columns)
            if columns != query.result_fields or len(columns) != len(set(columns)):
                raise ValueError(
                    f"source aggregate {query.query_id!r} returned an unexpected column shape"
                )
            iterator = iter(response)
            rows: list[dict[str, object]] = []
            for _ in range(max_rows + 1):
                try:
                    raw = next(iterator)
                except StopIteration:
                    break
                if not isinstance(raw, Mapping) or set(raw) != set(columns):
                    raise ValueError(
                        f"source aggregate {query.query_id!r} returned an unexpected row shape"
                    )
                rows.append({name: raw[name] for name in columns})
            if len(rows) > max_rows:
                raise ValueError(
                    f"source aggregate {query.query_id!r} exceeded its bounded result size"
                )
            if query.kind == "aggregate" and len(rows) != 1:
                raise ValueError(
                    f"source aggregate {query.query_id!r} must return exactly one row"
                )
            result = tuple(rows)
        except Exception as exc:
            try:
                response.close()
            except Exception:
                pass
            raise RuntimeError(
                public_error_envelope(
                    exc,
                    code="SOURCE_QUERY_FAILED",
                    stage="SOURCE_RESPONSE",
                )
            ) from None
        try:
            response.close()
        except Exception as exc:
            raise RuntimeError(
                public_error_envelope(
                    exc,
                    code="SOURCE_QUERY_FAILED",
                    stage="SOURCE_CLOSE",
                )
            ) from None
        return result

    def _build_facts(
        self,
        plan: ExactProfilePlan,
        rows_by_query: Mapping[str, tuple[dict[str, object], ...]],
    ) -> _FactSet:
        metrics: dict[str, dict[str, object]] = {
            contract.key: {} for contract in plan.columns
        }
        top_rows: dict[str, list[tuple[int, str, int, bool]]] = {
            contract.key: []
            for contract in plan.columns
            if contract.metric("top_k").status == "exact"
        }
        top_limits: dict[str, int] = {}
        contracts = {contract.key: contract for contract in plan.columns}
        row_count: int | None = None

        for query in plan.queries:
            rows = rows_by_query.get(query.query_id)
            if rows is None:
                raise ValueError(f"source result is missing query {query.query_id!r}")
            if query.kind == "aggregate":
                row = rows[0]
                observed_count = _count(
                    row[plan.row_count_field],
                    field=f"{query.query_id}.{plan.row_count_field}",
                )
                if row_count is None:
                    row_count = observed_count
                elif row_count != observed_count:
                    raise ValueError("aggregate batches disagree on exact row_count")
                covered = {contract.column.name for contract in plan.columns}
                if not set(query.columns) <= covered:
                    raise ValueError(f"query {query.query_id!r} covers an unknown column")
                for contract in plan.columns:
                    if contract.column.name not in query.columns:
                        continue
                    for metric in contract.metrics:
                        if metric.status != "exact" or metric.name == "top_k":
                            continue
                        field = metric.result_fields[0]
                        value = row[field]
                        if metric.name in {
                            "non_null_count",
                            "null_count",
                            "distinct_count",
                        }:
                            normalized = _count(
                                value,
                                field=f"{query.query_id}.{field}",
                            )
                        else:
                            normalized = _scalar(
                                value,
                                field=f"{query.query_id}.{field}",
                            )
                        metrics[contract.key][metric.name] = normalized
                continue

            top_limit = _count(
                query.parameters().get("top_k"),
                field=f"{query.query_id}.top_k",
                positive=True,
            )
            for column_name in query.columns:
                key = next(
                    contract.key
                    for contract in plan.columns
                    if contract.column.name == column_name
                )
                top_limits[key] = top_limit
            for index, row in enumerate(rows):
                key = row["metric_key"]
                if not isinstance(key, str) or key not in top_rows:
                    raise ValueError(
                        f"{query.query_id}.row[{index}] has an unknown top-k metric_key"
                    )
                if contracts[key].column.name not in query.columns:
                    raise ValueError(
                        f"{query.query_id}.row[{index}] escapes its planned column batch"
                    )
                rank = _count(
                    row["value_rank"],
                    field=f"{query.query_id}.row[{index}].value_rank",
                    positive=True,
                )
                count = _count(
                    row["value_count"],
                    field=f"{query.query_id}.row[{index}].value_count",
                    positive=True,
                )
                raw_truncated = row["value_truncated"]
                if raw_truncated not in (0, 1, False, True):
                    raise ValueError(
                        f"{query.query_id}.row[{index}].value_truncated must be 0 or 1"
                    )
                truncated = bool(raw_truncated)
                raw_value = row["value"]
                value = _top_value(
                    raw_value,
                    truncated=truncated,
                    field=f"{query.query_id}.row[{index}].value",
                )
                top_rows[key].append(
                    (rank, value, count, truncated or value != raw_value)
                )

        if row_count is None:
            raise ValueError("source results do not contain an aggregate row_count")
        columns: list[_ColumnFacts] = []
        for contract in plan.columns:
            values = {"row_count": row_count, **metrics[contract.key]}
            unsupported = [
                metric.name for metric in contract.metrics if metric.status == "unsupported"
            ]
            top_values = sorted(top_rows.get(contract.key, []), key=lambda item: item[0])
            if contract.metric("top_k").status == "exact":
                ranks = [item[0] for item in top_values]
                if (
                    len(top_values) > top_limits[contract.key]
                    or ranks != list(range(1, len(ranks) + 1))
                ):
                    raise ValueError(
                        f"top-k ranks for column {contract.column.name!r} are incomplete"
                    )
                values["top_k"] = [
                    {"value": value, "count": count}
                    for _, value, count, _ in top_values
                ]
            if unsupported:
                values["unsupported"] = unsupported
            self._validate_column_metrics(contract, values)
            column_payload = {
                "column": contract.column.name,
                "data_type": contract.column.data_type,
                "metrics": values,
            }
            columns.append(
                _ColumnFacts(
                    contract=contract,
                    metrics=values,
                    digest=_digest(column_payload),
                    truncated_top_values=sum(item[3] for item in top_values),
                )
            )
        canonical = [
            {
                "column": facts.contract.column.name,
                "data_type": facts.contract.column.data_type,
                "metrics": facts.metrics,
            }
            for facts in columns
        ]
        return _FactSet(
            columns=tuple(columns),
            digest=_digest(canonical),
            query_ids=tuple(query.query_id for query in plan.queries),
        )

    @staticmethod
    def _validate_column_metrics(
        contract: ColumnProfileContract,
        metrics: Mapping[str, object],
    ) -> None:
        row_count = cast(int, metrics["row_count"])
        non_null = cast(int, metrics["non_null_count"])
        null = cast(int, metrics["null_count"])
        if non_null + null != row_count:
            raise ValueError(
                f"column {contract.column.name!r} violates null_count + non_null_count = row_count"
            )
        distinct = metrics.get("distinct_count")
        if isinstance(distinct, int):
            if distinct > non_null or (distinct == 0) != (non_null == 0):
                raise ValueError(
                    f"column {contract.column.name!r} has inconsistent distinct_count"
                )
        for name in ("min", "max"):
            if contract.metric(cast(Any, name)).status != "exact":
                continue
            if (metrics.get(name) is None) != (non_null == 0):
                raise ValueError(
                    f"column {contract.column.name!r} has inconsistent {name}"
                )
        top_k = metrics.get("top_k")
        if isinstance(top_k, list):
            total = sum(cast(int, item["count"]) for item in top_k)
            if total > non_null:
                raise ValueError(
                    f"column {contract.column.name!r} top-k counts exceed non_null_count"
                )

    @staticmethod
    def _profile_text(
        request: ProfileBatchRequest,
        facts: _ColumnFacts,
    ) -> str:
        metrics = facts.metrics
        parts = [
            (
                f"Deterministic exact profile for {request.relation}."
                f"{facts.contract.column.name} ({facts.contract.column.data_type}) at "
                f"snapshot {request.snapshot.snapshot_id}."
            ),
            (
                f"row_count={metrics['row_count']}; "
                f"non_null_count={metrics['non_null_count']}; "
                f"null_count={metrics['null_count']}"
                + (
                    f"; distinct_count={metrics['distinct_count']}"
                    if "distinct_count" in metrics
                    else ""
                )
                + "."
            ),
            "The description was generated from validated aggregate facts; no LLM was invoked.",
        ]
        if "min" in metrics or "max" in metrics:
            parts.append("Exact extrema are present in the structured profile metrics.")
        if "top_k" in metrics:
            parts.append(
                f"Top-K contains {len(cast(list[object], metrics['top_k']))} grouped values; "
                f"{facts.truncated_top_values} display values were truncated."
            )
        if "unsupported" in metrics:
            parts.append(
                "Unsupported exact metrics: "
                + ", ".join(cast(list[str], metrics["unsupported"]))
                + "."
            )
        parts.extend(facts.contract.semantics)
        return " ".join(parts)[:MAX_PROFILE_TEXT_CHARS]
