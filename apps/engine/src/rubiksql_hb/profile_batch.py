"""Minimal single-relation application boundary for external-source profile batches.

The module deliberately stops at application orchestration. Provider adapters own
source execution, immutable-snapshot evidence, bounded profile production, and the
strict validation report. Logical main and vector implementations remain behind the
profile-job contracts; no scheduler, worker registry, or DAG is introduced.
"""

from __future__ import annotations

__all__ = [
    "ProfileBatch",
    "ProfileBatchAdapter",
    "ProfileBatchBuild",
    "ProfileBatchError",
    "ProfileBatchRequest",
    "ProfileBatchResult",
    "ProfileVectorPublisher",
]

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Protocol, cast

from .profile_job import (
    ArtifactManifest,
    ColumnProfileRecord,
    ExactProfileJob,
    ProfileFailureCode,
    ProfileManifest,
    ProfileRun,
    ProfileSourceEvidenceVerifier,
    ProfileStore,
    ProfileVectorSink,
    PublicationEvent,
    SourceScanEvidence,
    SourceSnapshot as JobSourceSnapshot,
    ValidationReport,
)
from .profile_sources import (
    ExactProfileConfig,
    ExactProfilePlan,
    HiveProfiler,
    HiveSnapshotBinding,
    OracleProfiler,
    ProfileColumn,
    ProfileJobHandoff,
    ProfileTable,
    SnapshotRelation,
    SourceProfiler,
    SourceSnapshot,
    ValidatedProfileResult,
)
from .redaction import public_error_envelope
from .source import SourceSpec


_REQUEST_FIELDS = frozenset(
    {"version", "version_id", "source", "manifest", "table", "snapshot"}
)
_MANIFEST_FIELDS = frozenset(
    {"source_id", "relations", "columns", "schema_digest", "require_llm_validation"}
)
_TABLE_FIELDS = frozenset({"source_id", "name", "columns", "schema", "catalog"})
_COLUMN_FIELDS = frozenset({"name", "data_type", "is_partition"})
_SNAPSHOT_FIELDS = frozenset({"kind", "snapshot_id", "scope_digest", "hive_binding"})
_BINDING_FIELDS = frozenset(
    {
        "kind",
        "binding_id",
        "source_relation",
        "query_relation",
        "source_revision",
        "scope_digest",
        "verified_at",
        "version_value",
        "lease_id",
        "lease_expires_at",
    }
)
_RELATION_FIELDS = frozenset({"catalog", "schema", "name"})


class ProfileBatchError(RuntimeError):
    """Report a bounded, credential-redacted batch failure.

    ``public_envelope`` is populated by :class:`ProfileBatch` from the fixed-token
    redaction boundary.  Command-line adapters can preserve the precise lifecycle
    stage without rendering a provider exception or parsing the human message.
    """

    def __init__(
        self,
        message: str,
        *,
        public_envelope: str | None = None,
    ) -> None:
        super().__init__(message)
        self.public_envelope = public_envelope


class ProfileVectorPublisher(ProfileVectorSink, Protocol):
    """Seal immutable profile vectors and prove that the version is queryable."""

    def seal(
        self,
        records: tuple[ColumnProfileRecord, ...],
        *,
        expected: ArtifactManifest,
        expected_source_id: str,
        expected_column_ids: tuple[str, ...],
    ) -> None:
        """Seal one complete immutable vector version.

        Args:
            records (tuple[ColumnProfileRecord, ...]): Complete bounded profile
                records already staged in the logical main backend.
            expected (ArtifactManifest): Main-store manifest that the vector backend
                must reproduce exactly.
            expected_source_id (str): Source that must own every vector row.
            expected_column_ids (tuple[str, ...]): Complete manifest column set.

        Returns:
            None: The version is sealed or an identical retry is accepted.
        """


@dataclass(frozen=True, slots=True)
class ProfileBatchBuild:
    """Carry adapter-produced descriptions and their complete column records.

    Args:
        records (tuple[ColumnProfileRecord, ...]): Complete bounded column-profile
            records for the request manifest.
        llm_artifact (ArtifactManifest): Adapter-owned description artifact. Its
            count must equal the record count; the job and validation report own
            all stronger integrity decisions.
    """

    records: tuple[ColumnProfileRecord, ...]
    llm_artifact: ArtifactManifest

    def __post_init__(self) -> None:
        records = tuple(self.records)
        if not records or not all(isinstance(record, ColumnProfileRecord) for record in records):
            raise ValueError("profile batch build requires ColumnProfileRecord values")
        if not isinstance(self.llm_artifact, ArtifactManifest):
            raise TypeError("llm_artifact must be an ArtifactManifest")
        if self.llm_artifact.item_count != len(records):
            raise ValueError("LLM artifact item_count must match the profile record count")
        object.__setattr__(self, "records", records)


@dataclass(frozen=True, slots=True)
class ProfileBatchRequest:
    """Declare one credential-free, single-relation external profile request.

    Args:
        version_id (str): Globally unique profile version identifier.
        source (SourceSpec): External `exact-daily` source carrying only an
            environment-variable reference for its live DSN.
        manifest (ProfileManifest): Exact single-relation source and column scope.
        table (ProfileTable): Reflected credential-free table description.
        snapshot (SourceSnapshot): Declarative Oracle SCN or verified Hive binding
            that the injected provider adapter must independently authenticate.
    """

    version_id: str
    source: SourceSpec
    manifest: ProfileManifest
    table: ProfileTable
    snapshot: SourceSnapshot

    def __post_init__(self) -> None:
        if not isinstance(self.version_id, str) or not self.version_id.strip():
            raise ValueError("profile batch version_id must be a non-empty string")
        if not isinstance(self.source, SourceSpec):
            raise TypeError("profile batch source must be a SourceSpec")
        if not isinstance(self.manifest, ProfileManifest):
            raise TypeError("profile batch manifest must be a ProfileManifest")
        if not isinstance(self.table, ProfileTable):
            raise TypeError("profile batch table must be a ProfileTable")
        if not isinstance(self.snapshot, SourceSnapshot):
            raise TypeError("profile batch snapshot must be a SourceSnapshot")
        if not self.source.is_external or not self.source.profile:
            raise ValueError("profile batches require an external exact-daily SourceSpec")

        relation = self.relation
        expected_columns = tuple(
            self.table.column_identifier(column.name).stable_id
            for column in self.table.columns
        )
        if (
            self.source.source_id != self.manifest.source_id
            or self.table.source_id != self.source.source_id
        ):
            raise ValueError("source, manifest, and table must use one source_id")
        if self.source.relations != (relation,) or self.manifest.relations != (relation,):
            raise ValueError("source, manifest, and table must name the same single relation")
        if self.manifest.columns != expected_columns:
            raise ValueError("manifest columns must exactly match the reflected table order")
        if self.snapshot.scope_digest != self.manifest.schema_digest:
            raise ValueError("snapshot scope_digest must match the profile manifest")
        if self.source.provider == "oracle":
            if self.table.catalog is not None or self.snapshot.kind != "oracle-scn":
                raise ValueError("Oracle profile batches require an Oracle SCN and no catalog")
        elif self.source.provider == "trino":
            if (
                self.table.catalog != self.source.catalog
                or self.table.schema != self.source.schema
                or self.snapshot.kind not in {"hive-snapshot", "frozen-manifest"}
            ):
                raise ValueError(
                    "Trino-Hive profile batches require matching catalog/schema and a Hive snapshot"
                )
        else:  # SourceSpec currently closes the external family to Oracle and Trino.
            raise ValueError(f"unsupported external profile provider {self.source.provider!r}")

    @property
    def relation(self) -> str:
        """Return the request's schema-qualified relation.

        Returns:
            str: Exact `schema.table` identity shared by source and manifest.
        """
        if self.table.schema is None:
            raise ValueError("single-relation profile batches require a table schema")
        return self.table.stable_id

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "ProfileBatchRequest":
        """Build a strict credential-free request from JSON-shaped data.

        Args:
            data (Mapping[str, object]): Versioned request mapping. Version `1`
                accepts `source`, `manifest`, `table`, and `snapshot` objects.

        Returns:
            ProfileBatchRequest: Fully validated request.

        Raises:
            TypeError: If a nested value has the wrong JSON shape.
            ValueError: If fields are unknown, missing, credential-bearing, or
                inconsistent across the single-relation scope.
        """
        values = _object(data, field="profile batch request")
        _fields(
            values,
            allowed=_REQUEST_FIELDS,
            required=_REQUEST_FIELDS,
            field="profile batch request",
        )
        if type(values["version"]) is not int or values["version"] != 1:
            raise ValueError(
                f"unsupported profile batch request version {values['version']!r}; expected 1"
            )
        source = SourceSpec.from_dict(_object(values["source"], field="source"))
        manifest_data = _object(values["manifest"], field="manifest")
        _fields(
            manifest_data,
            allowed=_MANIFEST_FIELDS,
            required=_MANIFEST_FIELDS - {"require_llm_validation"},
            field="manifest",
        )
        manifest = ProfileManifest(
            source_id=cast(str, manifest_data["source_id"]),
            relations=_strings(manifest_data["relations"], field="manifest.relations"),
            columns=_strings(manifest_data["columns"], field="manifest.columns"),
            schema_digest=cast(str, manifest_data["schema_digest"]),
            require_llm_validation=cast(
                bool,
                manifest_data.get("require_llm_validation", True),
            ),
        )
        table = _table(values["table"])
        snapshot = _snapshot(values["snapshot"])
        return cls(
            version_id=cast(str, values["version_id"]),
            source=source,
            manifest=manifest,
            table=table,
            snapshot=snapshot,
        )


class ProfileBatchAdapter(ProfileSourceEvidenceVerifier, Protocol):
    """Supply provider-owned source, description, and validation work.

    Implementations are deployment composition, not persisted configuration.
    They may dereference `request.source.credential_env`, but must never return a
    DSN, credential, or raw source row through these contracts.
    """

    def snapshot(
        self,
        request: ProfileBatchRequest,
        plan: ExactProfilePlan,
    ) -> JobSourceSnapshot:
        """Establish the provider snapshot before any aggregate query starts.

        Args:
            request (ProfileBatchRequest): Credential-free source request.
            plan (ExactProfilePlan): Source plan bound to the current job version.

        Returns:
            JobSourceSnapshot: Provider-authenticated snapshot identity matching
            the plan. `ExactProfileJob.fix_snapshot` independently calls this
            adapter's `verify_snapshot` before the scan-start event is recorded.
        """

    def execute_source(
        self,
        request: ProfileBatchRequest,
        plan: ExactProfilePlan,
    ) -> ValidatedProfileResult:
        """Execute and validate every source aggregate in one exact plan.

        Args:
            request (ProfileBatchRequest): Credential-free source request.
            plan (ExactProfilePlan): Plan bound to the current job version.

        Returns:
            ValidatedProfileResult: Sealed result created by
            `ExactProfilePlan.validate_result` after complete source validation.
        """

    def build_profiles(
        self,
        request: ProfileBatchRequest,
        run: ProfileRun,
        handoff: ProfileJobHandoff,
    ) -> ProfileBatchBuild:
        """Produce bounded, validated descriptions for the sealed exact facts.

        Args:
            request (ProfileBatchRequest): Credential-free source request.
            run (ProfileRun): Durable `FACTS_READY` run.
            handoff (ProfileJobHandoff): Sealed provider handoff used to record
                the run's snapshot and exact facts.

        Returns:
            ProfileBatchBuild: Complete records and description artifact.
        """

    def validation_report(
        self,
        request: ProfileBatchRequest,
        run: ProfileRun,
    ) -> ValidationReport:
        """Build the strict cross-store publication report.

        Args:
            request (ProfileBatchRequest): Credential-free source request.
            run (ProfileRun): Durable `VECTOR_READY` candidate.

        Returns:
            ValidationReport: Complete required publication checks.
        """


@dataclass(frozen=True, slots=True)
class ProfileBatchResult:
    """Report one completed profile publication.

    Args:
        run (ProfileRun): Final durable `ACTIVE` run.
        publication (PublicationEvent): New activation event.
        plan_digest (str): Exact source plan digest for work performed.
    """

    run: ProfileRun
    publication: PublicationEvent
    plan_digest: str


class ProfileBatch:
    """Plan or execute one Oracle/Trino-Hive profile version.

    Args:
        config (ExactProfileConfig | None): Exact source-query batch settings.
        clock (Callable[[], datetime] | None): UTC-aware application clock.
    """

    def __init__(
        self,
        config: ExactProfileConfig | None = None,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._config = ExactProfileConfig() if config is None else config
        if not isinstance(self._config, ExactProfileConfig):
            raise TypeError("config must be an ExactProfileConfig")
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable")
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def plan(self, request: ProfileBatchRequest) -> ExactProfilePlan:
        """Create a credential-free source plan without opening any connection.

        Args:
            request (ProfileBatchRequest): Validated single-relation request.

        Returns:
            ExactProfilePlan: Immutable aggregate SQL, binds, and result contract.

        Raises:
            TypeError: If `request` has the wrong type.
            ValueError: If the source provider is incompatible.
        """
        if not isinstance(request, ProfileBatchRequest):
            raise TypeError("request must be a ProfileBatchRequest")
        return self._profiler(request).plan(
            request.table,
            request.snapshot,
            version_id=request.version_id,
        )

    def execute(
        self,
        request: ProfileBatchRequest,
        *,
        store: ProfileStore,
        vectors: ProfileVectorPublisher,
        adapter: ProfileBatchAdapter,
        retain_previous_for: timedelta,
    ) -> ProfileBatchResult:
        """Create and publish one exact profile version.

        A fresh call advances the existing state machine through a sealed source
        handoff, logical-main staging, vector sealing, strict validation, and one
        active-pointer switch. Phase 1 intentionally runs this boundary in one
        process and never resumes an interrupted build; every invocation must use
        a fresh version identifier.

        Args:
            request (ProfileBatchRequest): Validated credential-free request.
            store (ProfileStore): Authoritative logical-main job repository.
            vectors (ProfileVectorPublisher): Logical-vector publisher and probe.
            adapter (ProfileBatchAdapter): Deployment-owned provider execution,
                profile production, evidence verification, and validation adapter.
            retain_previous_for (timedelta): Positive rollback retention window.
        Returns:
            ProfileBatchResult: Active run and activation metadata.

        Raises:
            ProfileBatchError: If execution fails. The message is bounded and
                contains only a fixed stage and allowlisted exception category.
        """
        if not isinstance(request, ProfileBatchRequest):
            raise TypeError("request must be a ProfileBatchRequest")
        if not isinstance(retain_previous_for, timedelta):
            raise TypeError("retain_previous_for must be a timedelta")
        if retain_previous_for <= timedelta(0):
            raise ValueError("retain_previous_for must be positive")
        job: ExactProfileJob | None = None
        try:
            job = ExactProfileJob.create(
                store,
                vectors,
                adapter,
                version_id=request.version_id,
                manifest=request.manifest,
                clock=self._clock,
            )
            return self._execute(
                request,
                job=job,
                vectors=vectors,
                adapter=adapter,
                retain_previous_for=retain_previous_for,
            )
        except Exception as exc:
            stage = "CREATE_RUN" if job is None else job.run.state.value
            if job is not None:
                try:
                    job.fail(ProfileFailureCode.BATCH_EXECUTION_FAILED)
                except Exception:
                    # Failure persistence is best effort and must never replace the
                    # provider/publication exception returned to the caller.
                    pass
            envelope = public_error_envelope(
                exc,
                code="PROFILE_BATCH_FAILED",
                stage=stage,
            )
            raise ProfileBatchError(
                f"profile batch {request.version_id!r} failed: {envelope}",
                public_envelope=envelope,
            ) from None

    def _execute(
        self,
        request: ProfileBatchRequest,
        *,
        job: ExactProfileJob,
        vectors: ProfileVectorPublisher,
        adapter: ProfileBatchAdapter,
        retain_previous_for: timedelta,
    ) -> ProfileBatchResult:
        plan = self.plan(request)
        fixed_snapshot = adapter.snapshot(request, plan)
        if not isinstance(fixed_snapshot, JobSourceSnapshot):
            raise TypeError("adapter snapshot must return profile_job.SourceSnapshot")
        enforcement = plan.queries[0].metadata.snapshot_enforcement
        if (
            fixed_snapshot.source_id != request.source.source_id
            or fixed_snapshot.snapshot_id != plan.snapshot.snapshot_id
            or fixed_snapshot.strategy != enforcement
            or fixed_snapshot.scope_digest != plan.snapshot.scope_digest
        ):
            raise ValueError("adapter snapshot does not match the current source plan")
        job.fix_snapshot(fixed_snapshot)
        job.begin_full_scan(plan.plan_digest)
        validated = adapter.execute_source(request, plan)
        if not isinstance(validated, ValidatedProfileResult):
            raise TypeError("adapter execute_source must return ValidatedProfileResult")
        if (
            validated.version_id != job.run.version_id
            or validated.plan_digest != plan.plan_digest
        ):
            raise ValueError("sealed source result does not match the current job plan")
        handoff = validated.to_profile_job()
        if JobSourceSnapshot(**handoff.snapshot_fields()) != fixed_snapshot:
            raise ValueError("sealed source handoff does not match the pre-scan fixed snapshot")
        job.record_facts(
            ArtifactManifest(**handoff.facts_fields()),
            SourceScanEvidence(**handoff.source_evidence_fields()),
        )

        build = adapter.build_profiles(request, job.run, handoff)
        if not isinstance(build, ProfileBatchBuild):
            raise TypeError("adapter build_profiles must return ProfileBatchBuild")
        job.record_llm_profile(build.llm_artifact)
        stage = job.stage_columns(build.records)
        job.mark_main_ready(stage)
        vectors.seal(
            build.records,
            expected=stage.artifact(),
            expected_source_id=request.source.source_id,
            expected_column_ids=request.manifest.columns,
        )
        job.mark_vector_ready(stage.artifact())
        report = adapter.validation_report(request, job.run)
        if not isinstance(report, ValidationReport):
            raise TypeError("adapter validation_report must return ValidationReport")
        job.validate(report)
        publication = job.activate(retain_previous_for=retain_previous_for)
        return ProfileBatchResult(
            run=job.run,
            publication=publication,
            plan_digest=plan.plan_digest,
        )

    def _profiler(self, request: ProfileBatchRequest) -> SourceProfiler:
        if request.source.provider == "oracle":
            return OracleProfiler(self._config, clock=self._clock)
        if request.source.provider == "trino":
            return HiveProfiler(self._config, clock=self._clock)
        raise ValueError(f"unsupported external profile provider {request.source.provider!r}")


def _object(value: object, *, field: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{field} must be an object, got {type(value).__name__}")
    if not all(isinstance(key, str) for key in value):
        raise TypeError(f"{field} keys must be strings")
    return dict(value)


def _fields(
    data: Mapping[str, object],
    *,
    allowed: frozenset[str],
    required: frozenset[str],
    field: str,
) -> None:
    unknown = set(data) - allowed
    missing = required - set(data)
    if unknown:
        raise ValueError(f"{field} contains unknown fields: {', '.join(sorted(unknown))}")
    if missing:
        raise ValueError(f"{field} is missing fields: {', '.join(sorted(missing))}")


def _strings(value: object, *, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise TypeError(f"{field} must be a list of strings")
    return tuple(value)


def _datetime(value: object, *, field: str) -> datetime:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"{field} must be a valid ISO-8601 datetime") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must include a timezone")
    return parsed


def _relation(value: object, *, field: str) -> SnapshotRelation:
    data = _object(value, field=field)
    _fields(data, allowed=_RELATION_FIELDS, required=_RELATION_FIELDS, field=field)
    return SnapshotRelation(
        catalog=cast(str, data["catalog"]),
        schema=cast(str, data["schema"]),
        name=cast(str, data["name"]),
    )


def _table(value: object) -> ProfileTable:
    data = _object(value, field="table")
    _fields(
        data,
        allowed=_TABLE_FIELDS,
        required=_TABLE_FIELDS - {"schema", "catalog"},
        field="table",
    )
    raw_columns = data["columns"]
    if not isinstance(raw_columns, list):
        raise TypeError("table.columns must be a list")
    columns: list[ProfileColumn] = []
    for index, value in enumerate(raw_columns):
        field = f"table.columns[{index}]"
        column = _object(value, field=field)
        _fields(
            column,
            allowed=_COLUMN_FIELDS,
            required=_COLUMN_FIELDS - {"is_partition"},
            field=field,
        )
        columns.append(
            ProfileColumn(
                name=cast(str, column["name"]),
                data_type=cast(str, column["data_type"]),
                is_partition=cast(bool, column.get("is_partition", False)),
            )
        )
    return ProfileTable(
        source_id=cast(str, data["source_id"]),
        name=cast(str, data["name"]),
        columns=tuple(columns),
        schema=cast(str | None, data.get("schema")),
        catalog=cast(str | None, data.get("catalog")),
    )


def _snapshot(value: object) -> SourceSnapshot:
    data = _object(value, field="snapshot")
    _fields(
        data,
        allowed=_SNAPSHOT_FIELDS,
        required=_SNAPSHOT_FIELDS - {"hive_binding"},
        field="snapshot",
    )
    raw_binding = data.get("hive_binding")
    binding: HiveSnapshotBinding | None = None
    if raw_binding is not None:
        values = _object(raw_binding, field="snapshot.hive_binding")
        _fields(
            values,
            allowed=_BINDING_FIELDS,
            required=_BINDING_FIELDS
            - {"version_value", "lease_id", "lease_expires_at"},
            field="snapshot.hive_binding",
        )
        raw_expiry = values.get("lease_expires_at")
        binding = HiveSnapshotBinding(
            kind=cast(str, values["kind"]),
            binding_id=cast(str, values["binding_id"]),
            source_relation=_relation(
                values["source_relation"],
                field="snapshot.hive_binding.source_relation",
            ),
            query_relation=_relation(
                values["query_relation"],
                field="snapshot.hive_binding.query_relation",
            ),
            source_revision=cast(str, values["source_revision"]),
            scope_digest=cast(str, values["scope_digest"]),
            verified_at=_datetime(
                values["verified_at"],
                field="snapshot.hive_binding.verified_at",
            ),
            version_value=cast(str | int | None, values.get("version_value")),
            lease_id=cast(str | None, values.get("lease_id")),
            lease_expires_at=None
            if raw_expiry is None
            else _datetime(
                raw_expiry,
                field="snapshot.hive_binding.lease_expires_at",
            ),
        )
    return SourceSnapshot(
        kind=cast(str, data["kind"]),
        snapshot_id=cast(str, data["snapshot_id"]),
        scope_digest=cast(str, data["scope_digest"]),
        hive_binding=binding,
    )
