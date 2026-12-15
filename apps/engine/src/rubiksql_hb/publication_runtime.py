"""Build isolated knowledge, publish immediately, and reclaim only unreferenced data."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

from .publication import Busy, NoActiveRelease, NoCleanupAvailable, Publication, Release
from .publication_config import CONFIG_ENV, IMMUTABLE_ENV, PublicationConfig
from .publication_retry import RetryBudget, UpdateBudgetExceeded
from .publication_status import OperationLog, utcnow


def _workspace(config: PublicationConfig, release: Release, stack: ExitStack) -> Any:
    import heavenbase as hb
    from .enterprise import _load_config, assert_resolved_runtime_identity_readiness
    from .profile_runtime import close_profile_repository
    from .workspace import PROFILE_ENTITIES, open_workspace

    runtime = _load_config(config.environment(release))
    context = hb.Context.load()
    stack.callback(context.close)
    assert_resolved_runtime_identity_readiness(
        backends=runtime.backends, data_dir=runtime.data_dir,
        workspace_id_value=runtime.workspace_id, postgres_schema=runtime.postgres_schema,
        context=context,
    )
    workspace = open_workspace(
        runtime.data_dir, entities=PROFILE_ENTITIES, backends=runtime.backends,
        workspace_id_value=runtime.workspace_id, retrieval_version=release.version, context=context,
    )
    stack.callback(workspace.release)
    stack.callback(close_profile_repository, workspace)
    return workspace


async def _probe_reader(
    environment: Mapping[str, str], timeout: float, *, config_path: Path, release: Release,
    candidate: bool = True,
) -> dict[str, Any]:
    """Exercise the installed stdio reader's initialization and data/tool contract."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from .source import SourceRegistry

    parameters = StdioServerParameters(command=sys.executable, args=[
        "-m", "rubiksql_hb.knowledge_gateway", "worker", *(["--candidate"] if candidate else []), "--config", str(config_path),
        "--slot", release.slot, "--version", release.version,
    ], env=dict(environment))
    # MCP captures sys.stderr at import time; the CLI may have replaced it with
    # StringIO. Own a real descriptor without exposing raw child diagnostics.
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as errlog:
        async with asyncio.timeout(timeout):
            async with stdio_client(parameters, errlog=errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    catalog = await session.list_tools()
                    tools = {tool.name: tool.model_dump(mode="json", exclude_none=True) for tool in catalog.tools}
                    if not {"get_db_info", "query_knowledge", "submit_final_sql"} <= tools.keys():
                        raise RuntimeError("candidate reader is missing required business tools")
                    if catalog.next_cursor is not None:
                        raise RuntimeError("candidate tool catalog unexpectedly requires pagination")
                    for source in SourceRegistry.load(environment["RUBIKSQL_SOURCE_REGISTRY"]):
                        result = await session.call_tool("get_db_info", {"db_id": source})
                        if result.is_error or (result.structured_content and "error" in result.structured_content):
                            raise RuntimeError("candidate schema query failed")
                    return tools


class PublicationOutcomeUnknown(RuntimeError):
    """Neither acknowledgement nor authoritative readback can establish commit."""


def _activate(publication: Publication, candidate: Release, *, reject_previous: Release | None = None) -> Release:
    """Never replay an uncertain activation before checking the actual route."""
    try:
        if publication.read() == candidate:
            return publication.activate(candidate, reject_previous=reject_previous)
    except NoActiveRelease:
        pass
    try:
        return publication.activate(candidate, reject_previous=reject_previous)
    except Exception as error:
        try:
            if publication.read() == candidate:
                # Finalize the owning context's residual candidate EX lock after
                # a post-rename error. This controller branch is idempotent and
                # does not publish again or increment/reorder history.
                return publication.activate(candidate, reject_previous=reject_previous)
        except NoActiveRelease:
            pass
        except Exception as read_error:
            raise PublicationOutcomeUnknown("activation outcome is unknown; inspect/recover the authoritative marker") from read_error
        raise error


def cleanup_retired(config: PublicationConfig, *, batch_size: int = 256) -> dict[str, Any]:
    """Delete eligible inactive rows under the controller's exclusive victim lease.

    Args:
        config (PublicationConfig): Fixed deployment routes and retention policy.
        batch_size (int): Bounded storage scan/copy page size.

    Returns:
        dict[str, Any]: Deleted release identities, blocked leases or a sanitized
            cleanup error. Failure never changes the active route.

    Notes:
        Called after publication, question teardown and periodic gateway checks.
        A durable cleaning record remains retryable after partial deletion/crash.
        Initial prebuilt adoption data is never erased when no active release exists.
    """
    from .publication_storage import assert_workspace_isolation, clear_workspace

    publication = config.publication()
    deleted = []
    try:
        publication.read()
    except NoActiveRelease:
        return {"status": "idle", "deleted": deleted}
    while True:
        try:
            with publication.cleaning() as victim:
                with ExitStack() as stack:
                    active = stack.enter_context(publication.pin())
                    protected = _workspace(config, active, stack)
                    target = _workspace(config, victim, stack)
                    # Verify every retained namespace too, not just the active one.
                    for record in publication.status()["history"]:
                        historical = Release(**record)
                        if historical != victim:
                            other = _workspace(config, historical, stack)
                            assert_workspace_isolation(other, target)
                    clear_workspace(target, protected_workspace=protected, batch_size=batch_size)
                publication.cleanup_complete(victim)
                deleted.append({"slot": victim.slot, "version": victim.version})
        except NoCleanupAvailable:
            result = {"status": "complete" if deleted else "idle", "deleted": deleted}
            break
        except Busy:
            result = {"status": "blocked", "deleted": deleted}
            break
        except Exception as error:
            result = {"status": "failed", "deleted": deleted, "error_type": type(error).__name__}
            break
    if deleted or result["status"] == "failed":
        try:
            OperationLog(config.state_file).write(section="cleanup", **result)
        except Exception as error:
            result.update(status="failed", evidence_error_type=type(error).__name__)
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=os.environ.get(CONFIG_ENV))
    operation = parser.add_mutually_exclusive_group(required=True)
    for name in ("adopt", "refresh", "activate", "rollback", "status", "cleanup", "recover"):
        operation.add_argument(f"--{name}", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--source", action="append")
    parser.add_argument("--metadata", action="append", type=Path)
    parser.add_argument("--describe")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--probe-timeout", type=float)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Adopt, refresh, publish, recover and reclaim fixed isolated knowledge slots.

    Args:
        argv (Sequence[str] | None): CLI arguments; omission reads process arguments.

    Returns:
        int: Zero on success, four on overlapping work/capacity pressure, two on error.

    Notes:
        Slots must be separately provisioned. Only the inactive application's rows
        are cleared. No customer job schedule or infrastructure is installed.
    """
    from .redaction import isolated_process_output, public_error_envelope

    args = _parser().parse_args(argv)
    try:
        if not args.config:
            raise ValueError("--config or RUBIKSQL_PUBLICATION_CONFIG is required")
        if not args.status and not (args.execute or args.dry_run):
            raise ValueError("choose --execute or --dry-run")
        if args.batch_size < 1 or (args.probe_timeout is not None and (not math.isfinite(args.probe_timeout) or args.probe_timeout <= 0)):
            raise ValueError("invalid publication batch size or timeout")
        if not args.refresh and (args.source or args.metadata or args.describe):
            raise ValueError("source/metadata/describe options require --refresh")
        if args.metadata and (not args.source or len(args.source) != 1):
            raise ValueError("metadata overlay requires exactly one --source")
        config = PublicationConfig.load(args.config)
        if args.probe_timeout is None:
            args.probe_timeout = config.lifecycle.probe_timeout_seconds
        publication = config.publication()
        if args.status:
            result = publication.status()
            result["operations"] = OperationLog(config.state_file).read()
            last = result["operations"]["last_success_at"]
            result["knowledge_stale"] = last is None or (
                datetime.now(timezone.utc) - datetime.fromisoformat(last)
            ).total_seconds() >= config.lifecycle.stale_knowledge_seconds
        elif args.dry_run:
            # Do not open providers, resolve credentials, pin sessions or publish state.
            result = {"mode": "dry-run", "slots": [slot.name for slot in config.slots],
                      "retention": config.retention.mode, "max_generations": config.retention.max_versions}
        else:
            with isolated_process_output():
                result = _execute(config, args)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 2 if result.get("status") in {"failed", "rolled-back", "health-failed"} else 0
    except Busy:
        print(json.dumps({"status": "busy", "reason": "writer or protected version capacity is occupied"}))
        return 4
    except Exception as error:
        print(public_error_envelope(error, code="KNOWLEDGE_PUBLICATION_FAILED", stage="PUBLICATION"), file=sys.stderr)
        return 2


def _execute(config: PublicationConfig, args: argparse.Namespace) -> dict[str, Any]:
    from .annotations import merge_metadata
    from .publication_storage import assert_workspace_isolation, clone_workspace, verify_workspace
    from .setup import _description_route, _model_selector, _read_json, prepare_source_knowledge_refresh
    from .source import SourceRegistry
    from .llm_runtime import single_model_attempt
    from .publication_schedule import window_end

    publication = config.publication()
    if config.path is None:
        raise ValueError("reader preflight requires a loaded deployment configuration")
    if args.cleanup:
        return cleanup_retired(config, batch_size=args.batch_size)
    if args.recover:
        return _recover(config, args)
    log = OperationLog(config.state_file)
    now = datetime.now(timezone.utc)
    allowed = config.retry.total_budget_seconds
    plans = []
    route = None
    if args.refresh:
        end = window_end(now, config.schedule)
        if end is None:
            raise ValueError("manual and scheduled refresh must start inside the configured business window")
        allowed = min(allowed, (end - now).total_seconds())
        registry = SourceRegistry.load(os.environ["RUBIKSQL_SOURCE_REGISTRY"])
        sources = list(registry) if args.source is None else args.source
        if not sources or len(sources) != len(set(sources)):
            raise ValueError("refresh requires nonempty, distinct sources")
        route = _description_route(args.describe)
        for source_id in sources:
            spec = registry[source_id]
            metadata = None if not args.metadata else merge_metadata(
                [_read_json(path) for path in args.metadata], source_id=source_id, relations=spec.relation_refs,
            )
            plans.append((source_id, spec, metadata))
    budget = RetryBudget(config.retry, allowed, event=lambda stage, retries, state:
                         log.write(stage=stage, retries=retries, status=state))
    if args.refresh:
        publication.read()  # An unadopted deployment must not erase a prebuilt slot.
        if publication.status()["health_pending"] is not None:
            recovered = maintain_publication(config)
            if recovered["status"] == "blocked":
                raise Busy("another process is recovering publication health")
            if recovered["status"] != "recovered":
                return recovered  # Never immediately rebuild/re-publish after automatic rollback.
        cleanup_retired(config, batch_size=args.batch_size)
    operation = (publication.adopting if args.adopt else publication.rolling_back if args.rollback
                 else publication.activating if args.activate else publication.rebuilding)
    candidate = None
    previous = None
    health_error = None
    counts: dict[str, int] = {}
    # A short-lived recovery reference protects the prior active copy through
    # post-publication health and a possible single rollback, including mode A.
    with ExitStack() as recovery:
        try:
            with operation() as candidate, single_model_attempt():
                log.write(version=candidate.version, slot=candidate.slot, started_at=utcnow(),
                          status="building", retries=0, error_type=None, rollback=None)
                try:
                    previous = recovery.enter_context(publication.pin())
                except NoActiveRelease:
                    if not args.adopt:
                        raise
                with ExitStack() as stack:
                    target = _workspace(config, candidate, stack)
                    if args.refresh:
                        source = _workspace(config, previous, stack)
                        budget.run("clone", lambda: clone_workspace(source, target, batch_size=args.batch_size))
                        for source_id, spec, metadata in plans:
                            def prepare():
                                database = spec.database()
                                try:
                                    return prepare_source_knowledge_refresh(
                                        source_id, database, target, relations=spec.relation_refs, schemas=spec.schemas,
                                        metadata=metadata, describe=None if route is None else _model_selector(route),
                                    )
                                finally:
                                    database.dispose()
                            prepared = budget.run(f"prepare:{source_id}", prepare)
                            budget.run(f"embed:{source_id}", prepared.embed)
                            budget.run(f"apply:{source_id}", lambda: prepared.apply(target))
                    elif args.adopt:
                        # Every pair is checked: spare B and C must not alias each other.
                        workspaces = [target]
                        for slot in config.slots:
                            if slot.name == candidate.slot:
                                continue
                            spare = _workspace(config, Release(slot.name, candidate.version), stack)
                            for known in workspaces:
                                assert_workspace_isolation(known, spare)
                            workspaces.append(spare)
                            if any(verify_workspace(spare, batch_size=args.batch_size).values()):
                                raise ValueError("adoption requires empty pre-provisioned spare slots")
                    counts = budget.run("verify", lambda: verify_workspace(target, batch_size=args.batch_size))
                with publication.probing(candidate):
                    budget.run("warmup", lambda: _probe(config, candidate, args.probe_timeout, candidate=True))
                if not (args.activate or args.rollback):
                    publication.ready(candidate)
                budget.check()
                log.write(stage="publish", status="publishing")
                # This irreversible step performs its own authoritative readback.
                # Never turn a lost acknowledgement into a blind repeated flip.
                _activate(publication, candidate)
                log.write(stage="post-publish-health", status="checking")
                try:
                    _probe(config, candidate, args.probe_timeout, candidate=False)
                except Exception as error:
                    health_error = error
                else:
                    publication.confirm_healthy(candidate)
                    log.write(success=True, success_at=publication.status()["records"][candidate.slot]["ready_at"],
                              status="active", stage="complete", finished_at=utcnow())
        except Busy:
            raise
        except Exception as error:
            # The marker, not an exception or operation log, determines whether
            # publication happened. Do not auto-delete or replay unknown outcomes.
            observed = None
            try:
                observed = publication.read()
            except NoActiveRelease:
                pass
            except Exception:
                log.write(status="outcome-unknown", error_type=type(error).__name__)
                raise PublicationOutcomeUnknown("cannot establish the current publication; run --recover") from error
            if candidate is not None and observed == candidate:
                log.write(status="health-pending", error_type=type(error).__name__)
            else:
                log.write(status="failed", error_type=type(error).__name__, finished_at=utcnow())
                cleanup_retired(config, batch_size=args.batch_size)
            raise
        if health_error is not None:
            evidence_errors: list[str] = []
            restored = _automatic_rollback(config, previous, candidate, args, evidence_errors=evidence_errors)
            try:
                log.write(status="rolled-back" if restored else "health-failed", stage="post-publish-health",
                          error_type=type(health_error).__name__, rollback=restored, finished_at=utcnow())
            except Exception as error:
                evidence_errors.append(type(error).__name__)
            result = {"status": "rolled-back" if restored else "health-failed", "version": candidate.version,
                      "rollback_version": previous.version if restored else None}
            if evidence_errors:
                result["evidence_error_type"] = evidence_errors[0]
        else:
            result = {"status": "active", "slot": candidate.slot, "version": candidate.version, "counts": counts}
    result["cleanup"] = cleanup_retired(config, batch_size=args.batch_size)
    result["max_generations"] = config.retention.max_versions
    return result


def _probe(config: PublicationConfig, release: Release, timeout: float, *, candidate: bool) -> dict[str, Any]:
    return asyncio.run(_probe_reader(config.environment(release), timeout,
                                    config_path=config.path, release=release, candidate=candidate))


def _automatic_rollback(config: PublicationConfig, previous: Release | None, failed: Release,
                        args: argparse.Namespace, *, evidence_errors: list[str] | None = None) -> bool:
    """Attempt one validated rollback; collect sanitized secondary evidence errors.

    Without an evidence collector, a secondary logging failure is explicitly
    raised after routing is settled. Logging never controls rollback eligibility.
    """
    from .publication_storage import verify_workspace

    if previous is None:
        return False
    publication = config.publication()
    restored = False
    try:
        with publication.rolling_back(expected=previous) as selected:
            if publication.read() != failed:
                return False  # A later updater owns ACTIVE; never undo its healthy publication.
            with ExitStack() as stack:
                verify_workspace(_workspace(config, selected, stack), batch_size=args.batch_size)
            with publication.probing(selected):
                _probe(config, selected, args.probe_timeout, candidate=True)
            _activate(publication, selected, reject_previous=failed)
            restored = True
            publication.confirm_healthy(selected)
        return True
    except Exception as error:
        try:
            log = OperationLog(config.state_file)
            existing = log.read().get("update")
            if existing is not None and not isinstance(existing, dict):
                raise ValueError("invalid publication update evidence")
            log.write(version=failed.version, slot=failed.slot,
                      rollback=restored, rollback_error_type=type(error).__name__)
        except Exception as evidence_error:
            error_type = type(evidence_error).__name__
            if evidence_errors is None:
                # Callers without a result collector still receive a sanitized
                # error after routing is settled; never silently discard it.
                raise RuntimeError(f"rollback outcome={restored}; evidence_error_type={error_type}") from None
            evidence_errors.append(error_type)
        # A confirmation/evidence failure cannot undo an acknowledged routing
        # commit. Failed history was rejected in that same atomic commit.
        return restored


def _recover(config: PublicationConfig, args: argparse.Namespace, *, pending_only: bool = False) -> dict[str, Any]:
    """Recover from writer-owned state even when secondary evidence is unavailable."""
    publication = config.publication()
    snapshot = publication.status()
    pending = snapshot["candidate"]
    if not pending_only and snapshot["health_pending"] is None and pending is not None and snapshot["records"][pending["slot"]]["status"] == "ready":
        resumed = argparse.Namespace(**{**vars(args), "recover": False, "activate": True})
        return _execute(config, resumed)
    active = publication.read()
    log = OperationLog(config.state_file)
    evidence_errors: list[str] = []
    evidence_available = True
    health_error = None
    with publication.activating(expected=active):
        # This is the authoritative recovery snapshot. Before writer acquisition,
        # another process may have confirmed health and published a new release.
        snapshot = publication.status()
        health_pending = snapshot["health_pending"]
        # A maintenance hint read before acquiring the writer can be stale.
        # Only explicit recovery rechecks an already-confirmed active release.
        if not pending_only or health_pending is not None:
            try:
                evidence = log.read().get("update")
                if evidence is not None and not isinstance(evidence, dict):
                    raise ValueError("invalid publication update evidence")
                evidence = evidence or {}
            except Exception as error:
                evidence_errors.append(type(error).__name__)
                evidence_available = False
                evidence = {}
            try:
                _probe(config, active, args.probe_timeout, candidate=False)
            except Exception as error:
                health_error = error
            else:
                publication.confirm_healthy(active)
                if evidence_available and (health_pending is not None or (evidence.get("version") == active.version and evidence.get("status") in {"publishing", "checking", "health-pending", "outcome-unknown"})):
                    try:
                        log.write(version=active.version, slot=active.slot,
                                  success=True, success_at=snapshot["records"][active.slot]["ready_at"],
                                  status="active", stage="recovered", finished_at=utcnow())
                    except Exception as error:
                        evidence_errors.append(type(error).__name__)
    if health_error is not None:
        history = snapshot["history"]
        retained = health_pending["previous"] if health_pending is not None else (history[0] if history else None)
        previous = Release(**retained) if retained is not None else None
        # Eligibility is durable history state. An atomically rejected release
        # cannot be selected again, regardless of a stale operational log flag.
        restored = _automatic_rollback(config, previous, active, args, evidence_errors=evidence_errors)
        if evidence_available:
            try:
                log.write(version=active.version, slot=active.slot,
                          status="rolled-back" if restored else "health-failed", stage="recovery-health",
                          error_type=type(health_error).__name__, rollback=restored, finished_at=utcnow())
            except Exception as error:
                evidence_errors.append(type(error).__name__)
        result = {"status": "rolled-back" if restored else "health-failed", "error_type": type(health_error).__name__}
    else:
        result = {"status": "recovered", "active": {"slot": active.slot, "version": active.version}}
    result["cleanup"] = cleanup_retired(config, batch_size=args.batch_size)
    if evidence_errors:
        result["evidence_error_type"] = evidence_errors[0]
    return result


def maintain_publication(config: PublicationConfig) -> dict[str, Any]:
    """Recover pending health after restart, then retry safe retired-data cleanup.

    Args:
        config (PublicationConfig): Fixed local deployment and lifecycle policy.

    Returns:
        dict[str, Any]: Maintenance result; overlapping owners are skipped, not queued.

    Notes:
        This performs no source refresh or embedding. Gateway startup, question
        drain and periodic checks call it off the query event loop. Recovery uses
        the same writer exclusion and exact failed-release rollback condition.
    """
    try:
        if config.publication().status()["health_pending"] is not None:
            args = _parser().parse_args(["--config", str(config.path), "--recover", "--execute"])
            args.probe_timeout = config.lifecycle.probe_timeout_seconds
            return _recover(config, args, pending_only=True)
        return cleanup_retired(config)
    except Busy:
        return {"status": "blocked", "deleted": []}


if __name__ == "__main__":
    raise SystemExit(main())
