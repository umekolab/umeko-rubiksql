"""Package-installed CLI for exact Oracle or Trino-Hive profile batches."""

from __future__ import annotations

__all__ = ["main"]

import argparse
from collections.abc import Sequence
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

from .enterprise import assert_resolved_runtime_identity_readiness
from .profile_adapter import DeterministicProfileAdapter
from .profile_batch import ProfileBatch, ProfileBatchError, ProfileBatchRequest
from .profile_runtime import (
    HeavenBaseProfileVectorSink,
    close_profile_repository,
    profile_repository,
)
from .profile_sources import ExactProfilePlan
from .redaction import isolated_process_output, public_error_envelope
from .source import SourceRegistry
from .workspace import (
    BACKENDS_FILE_ENV,
    PROFILE_ENTITIES,
    load_backend_config,
    open_workspace,
    workspace_id,
)


_SOURCE_REGISTRY_ENV = "RUBIKSQL_SOURCE_REGISTRY"
_DATA_DIR_ENV = "RUBIKSQL_DATA_DIR"
_WORKSPACE_ID_ENV = "RUBIKSQL_WORKSPACE_ID"
_KNOWLEDGE_REVISION_ENV = "RUBIKSQL_KB_REVISION"
_POSTGRES_SCHEMA_ENV = "RUBIKSQL_PG_SCHEMA"
_EMBEDDING_CREDENTIAL_ENV = "DASHSCOPE_API_KEY"
_PUBLIC_BATCH_ENVELOPE = re.compile(
    r"^PROFILE_BATCH_FAILED at [A-Z][A-Z0-9_]{0,63} "
    r"\([A-Za-z][A-Za-z0-9_]{0,63}\)$"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate and render or explicitly execute a single-relation "
            "Oracle/Hive profile plan. Live execution opens the configured "
            "HeavenBase main/vec backends and remains read-only at the source."
        )
    )
    parser.add_argument("--manifest", required=True, help="Versioned profile batch JSON path.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Render SQL without resolving credential environments or opening storage.",
    )
    mode.add_argument(
        "--execute",
        action="store_true",
        help="Explicitly execute aggregates and publish the version to logical main/vec.",
    )
    parser.add_argument(
        "--workspace-dir",
        help="Absolute workspace identity directory. Required with --execute.",
    )
    parser.add_argument(
        "--retain-previous-hours",
        type=float,
        default=168.0,
        help="Positive rollback retention window in hours for --execute (default: 168).",
    )
    return parser


def _view(request: ProfileBatchRequest, plan: ExactProfilePlan) -> dict[str, object]:
    return {
        "mode": "dry-run",
        "version_id": plan.version_id,
        "source_id": request.source.source_id,
        "provider": plan.provider,
        "credential_env": request.source.credential_env,
        "relation": request.relation,
        "snapshot_id": plan.snapshot.snapshot_id,
        "scope_digest": plan.snapshot.scope_digest,
        "plan_digest": plan.plan_digest,
        "queries": [
            {
                "query_id": query.query_id,
                "kind": query.kind,
                "sql": query.sql,
                "binds": query.parameters(),
                "columns": list(query.columns),
                "result_fields": list(query.result_fields),
                "snapshot_enforcement": query.metadata.snapshot_enforcement,
                "returns_raw_rows": query.metadata.returns_raw_rows,
            }
            for query in plan.queries
        ],
    }


def _execution_view(result: Any) -> dict[str, object]:
    publication = result.publication
    return {
        "mode": "execute",
        "version_id": result.run.version_id,
        "source_id": result.run.manifest.source_id,
        "snapshot_id": result.run.snapshot.snapshot_id,
        "state": result.run.state.value,
        "plan_digest": result.plan_digest,
        "publication": {
            "event_id": publication.event_id,
            "from_version_id": publication.from_version_id,
            "to_version_id": publication.to_version_id,
            "retain_previous_until": (
                None
                if publication.retain_previous_until is None
                else publication.retain_previous_until.isoformat()
            ),
        },
    }


def _required_environment_text(name: str) -> str:
    value = os.environ.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be explicitly configured and non-empty")
    normalized = value.strip()
    if any(character in normalized for character in ("\x00", "\r", "\n")):
        raise ValueError(f"{name} must be a single-line value")
    return normalized


def _required_absolute_environment_path(name: str) -> Path:
    path = Path(_required_environment_text(name))
    if not path.is_absolute():
        raise ValueError(f"{name} must be an absolute path")
    return path


def _normalized_path(value: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(value)))


def _validate_knowledge_revision() -> None:
    revision = _required_environment_text(_KNOWLEDGE_REVISION_ENV)
    if len(revision) > 128:
        raise ValueError(
            f"{_KNOWLEDGE_REVISION_ENV} must contain at most 128 characters"
        )


def _assert_registered_source(
    request: ProfileBatchRequest,
    registry_path: Path,
) -> None:
    registry = SourceRegistry.load(registry_path)
    registered = registry.get(request.source.source_id)
    if registered is None:
        raise ValueError(
            f"profile source {request.source.source_id!r} is not registered"
        )
    if registered != request.source:
        raise ValueError(
            f"profile source {request.source.source_id!r} does not exactly match "
            "the registered source specification"
        )


def _execution_error_envelope(error: Exception, *, stage: str) -> str:
    """Preserve a validated batch stage without rendering provider text."""
    if isinstance(error, ProfileBatchError):
        envelope = error.public_envelope
        if isinstance(envelope, str) and _PUBLIC_BATCH_ENVELOPE.fullmatch(envelope):
            return envelope
    return public_error_envelope(
        error,
        code="PROFILE_EXECUTION_FAILED",
        stage=stage,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Render a dry run or explicitly publish one exact profile version.

    Dry runs need only the credential-free manifest. Execution additionally
    requires absolute backend and source-registry paths plus the same explicit
    workspace identity and knowledge revision used by the serving process.
    Runtime execution never creates its control-plane schema; the enterprise
    bootstrap command must provision it first.

    Args:
        argv (Sequence[str] | None): Optional argument sequence. `None` reads
            process arguments.

    Returns:
        int: `0` after a valid plan/publication or `2` for a bounded error.
    """
    args = _parser().parse_args(argv)
    if not args.dry_run and not args.execute:
        print(
            "profile_source.py requires an explicit --dry-run or --execute mode; "
            "live execution is never implied",
            file=sys.stderr,
        )
        return 2
    if args.execute and not args.workspace_dir:
        print("--workspace-dir is required with --execute", file=sys.stderr)
        return 2
    if not math.isfinite(args.retain_previous_hours) or args.retain_previous_hours <= 0:
        print("--retain-previous-hours must be positive", file=sys.stderr)
        return 2

    request: ProfileBatchRequest | None = None
    workspace = None
    database = None
    stage = "MANIFEST_LOAD"
    try:
        payload = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        request = ProfileBatchRequest.from_dict(payload)
        batch = ProfileBatch()
        if args.dry_run:
            stage = "DRY_RUN_PLAN"
            plan = batch.plan(request)
            print(
                json.dumps(
                    _view(request, plan),
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0

        stage = "RUNTIME_CONFIG"
        backend_path = _required_absolute_environment_path(BACKENDS_FILE_ENV)
        source_registry_path = _required_absolute_environment_path(
            _SOURCE_REGISTRY_ENV
        )
        configured_data_dir = _required_absolute_environment_path(_DATA_DIR_ENV)
        workspace_dir = Path(args.workspace_dir).expanduser()
        if not workspace_dir.is_absolute():
            raise ValueError("--workspace-dir must be an absolute path")
        if _normalized_path(workspace_dir) != _normalized_path(configured_data_dir):
            raise ValueError(
                "--workspace-dir must match the configured RUBIKSQL_DATA_DIR"
            )
        workspace_id_value = workspace_id(
            workspace_dir,
            _required_environment_text(_WORKSPACE_ID_ENV),
        )
        _validate_knowledge_revision()
        postgres_schema = os.environ.get(_POSTGRES_SCHEMA_ENV)
        _required_environment_text(_EMBEDDING_CREDENTIAL_ENV)

        with isolated_process_output():
            try:
                stage = "BACKEND_CONFIG"
                backends = load_backend_config(backend_path)
                stage = "RUNTIME_IDENTITY"
                assert_resolved_runtime_identity_readiness(
                    backends=backends,
                    data_dir=workspace_dir,
                    workspace_id_value=workspace_id_value,
                    postgres_schema=postgres_schema,
                )
                stage = "SOURCE_REGISTRY"
                _assert_registered_source(request, source_registry_path)
                stage = "BACKEND_OPEN"
                workspace = open_workspace(
                    workspace_dir,
                    entities=PROFILE_ENTITIES,
                    backends=backends,
                    workspace_id_value=workspace_id_value,
                )
                stage = "PROFILE_REPOSITORY"
                store = profile_repository(workspace)
                vectors = HeavenBaseProfileVectorSink(workspace)
                stage = "SOURCE_OPEN"
                database = request.source.database()
                adapter = DeterministicProfileAdapter(
                    database,
                    store=store,
                    vectors=vectors,
                )
                stage = "PROFILE_BATCH"
                result = batch.execute(
                    request,
                    store=store,
                    vectors=vectors,
                    adapter=adapter,
                    retain_previous_for=timedelta(hours=args.retain_previous_hours),
                )
            finally:
                if database is not None:
                    try:
                        database.dispose()
                    except Exception:
                        pass
                    database = None
                if workspace is not None:
                    try:
                        close_profile_repository(workspace)
                    except Exception:
                        pass
                    try:
                        workspace.release()
                    except Exception:
                        pass
                    workspace = None
    except Exception as exc:
        envelope = (
            _execution_error_envelope(exc, stage=stage)
            if args.execute
            else public_error_envelope(
                exc,
                code="PROFILE_DRY_RUN_FAILED",
                stage=stage,
            )
        )
        print(
            "profile "
            + ("execution" if args.execute else "dry run")
            + " failed: "
            + envelope,
            file=sys.stderr,
        )
        return 2
    print(
        json.dumps(
            _execution_view(result),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
