"""Immediate publication, retained releases and lease-safe local POSIX cleanup.

New questions pin ACTIVE; their children may pin the same retained release after
a switch. Activation never waits for old questions. Only physical cleanup needs
their drain. All participants must share these stable, trusted control files.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import errno
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import threading
from typing import Literal, TypedDict, cast
from uuid import UUID, uuid4

try:
    import fcntl
except ImportError:
    fcntl = None

from filelock import FileLock, Timeout


class PublicationError(RuntimeError):
    """Publication could not satisfy its state or lease contract."""


class Busy(PublicationError):
    """A writer, protected release, or live lease prevents this operation."""


class NoActiveRelease(PublicationError):
    """No release has been activated yet."""


class NoCleanupAvailable(PublicationError):
    """No failed or excess historical release is eligible for cleanup."""


class StaleRelease(PublicationError):
    """The supplied release is no longer retained or eligible."""


class InvalidPublicationState(PublicationError):
    """The marker is malformed, ambiguous, or differs from configuration."""


_SLOT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_MAX_STATE_BYTES = 65536


@dataclass(frozen=True)
class SlotSpec:
    """Identify one preprovisioned, independently resettable physical namespace.

    Args:
        name (str): Unique filename-safe name, 1–64 letters/digits/underscore/
            hyphen, beginning with a letter or digit.
        data_dir (str): Absolute local directory, disjoint from every peer.
        workspace_id (str): Unique HB workspace identity.
        backends_file (str): Absolute backend configuration path.
        postgres_schema (str | None): SQL schema where applicable.
        backends_digest (str | None): Lowercase SHA-256 of backend file bytes.
            Deployment loaders supply this; it does not fingerprint environment.
    """

    name: str
    data_dir: str
    workspace_id: str
    backends_file: str
    postgres_schema: str | None = None
    backends_digest: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _SLOT_NAME.fullmatch(self.name):
            raise ValueError("slot name must be a filename-safe identifier of 1–64 characters")
        for field in ("data_dir", "backends_file"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip() or not Path(value).is_absolute():
                raise ValueError(f"slot {field} must be an absolute local path")
            object.__setattr__(self, field, str(Path(value).resolve()))
        if not isinstance(self.workspace_id, str) or not self.workspace_id.strip():
            raise ValueError("slot workspace_id must not be empty")
        if self.postgres_schema is not None and (not isinstance(self.postgres_schema, str) or not self.postgres_schema.strip()):
            raise ValueError("slot postgres_schema must be nonempty or None")
        if self.backends_digest is not None and (
            not isinstance(self.backends_digest, str) or len(self.backends_digest) != 64
            or any(char not in "0123456789abcdef" for char in self.backends_digest)
        ):
            raise ValueError("slot backends_digest must be a lowercase SHA-256 digest or None")


@dataclass(frozen=True)
class Release:
    """Identify one immutable build independently of its reusable physical slot.

    Args:
        slot (str): Filename-safe configured slot name.
        version (str): Canonical hyphenated UUID, freshly generated per build.
    """

    slot: str
    version: str

    def __post_init__(self) -> None:
        if not isinstance(self.slot, str) or not _SLOT_NAME.fullmatch(self.slot):
            raise ValueError("release slot must be a filename-safe identifier")
        if not isinstance(self.version, str) or str(UUID(self.version)) != self.version:
            raise ValueError("release version must be a canonical UUID")


class ReleaseRecord(TypedDict):
    """JSON representation of one release identity."""

    slot: str
    version: str


class VersionRecord(TypedDict):
    """Lifecycle facts for the release occupying one physical slot."""

    version: str
    origin: Literal["built", "adopted"]
    status: Literal["building", "ready", "published", "failed", "cleaning"]
    created_at: str
    ready_at: str | None
    activated_at: str | None
    retired_at: str | None
    failed_at: str | None
    rejected_at: str | None
    cleanup_started_at: str | None
    cleanup_failed_at: str | None


class PendingHealthRecord(TypedDict):
    """Routing commit whose prior release remains protected until health passes."""

    active: ReleaseRecord
    previous: ReleaseRecord | None


class PublicationState(TypedDict):
    """Durable version-two format; lease observations are not persisted."""

    format: Literal[2]
    policy: dict[str, int]
    slots: dict[str, dict[str, str | None]]
    active: ReleaseRecord | None
    candidate: ReleaseRecord | None
    history: list[ReleaseRecord]
    records: dict[str, VersionRecord]
    probe: ReleaseRecord | None
    health_pending: PendingHealthRecord | None


class PublicationStatus(PublicationState):
    """Detached state plus transient lease observations, not reader counts."""

    leases: dict[str, Literal["leased", "drained"]]


@dataclass
class _Operation:
    release: Release
    mode: Literal["build", "adopt", "activate", "rollback", "clean"]
    pid: int
    thread: int
    lease: int
    exclusive: bool
    probing: bool = False
    probe_failed: bool = False


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise InvalidPublicationState(f"duplicate publication state field: {key}")
        result[key] = value
    return result


class Publication:
    """Route immediately and retain old releases until explicit safe cleanup.

    Args:
        path (str | os.PathLike[str]): Local POSIX marker with an existing parent
            outside every slot directory. Never remove its stable lock files.
        slots (Sequence[SlotSpec]): At least two fixed isolated routes. The storage
            owner separately verifies live database/vector namespace isolation.
        history_count (int): Protected successful historical releases, excluding
            ACTIVE. Default 1 is history mode; 0 is unused mode.
        capacity (int | None): Maximum occupied routes including candidates,
            failures and draining history; defaults to configured slot count.
            Must satisfy history_count + 2 <= capacity <= slot count.

    Notes:
        Default history mode needs three routes: ACTIVE, history, candidate.
        Constructors do not create files or connect to backends. Trusted local
        POSIX filesystem only; NFS/FUSE and fork-with-live-context are unsupported.
        Spawn/exec children and have each acquire its own lease.
    """

    def __init__(self, path: str | os.PathLike[str], slots: Sequence[SlotSpec], *, history_count: int = 1, capacity: int | None = None) -> None:
        if fcntl is None or os.name != "posix":
            raise PublicationError("publication requires a local POSIX filesystem and fcntl leases")
        if not os.fspath(path).strip():
            raise ValueError("publication marker path must not be empty")
        if len(slots) < 2 or any(not isinstance(slot, SlotSpec) for slot in slots) or len({slot.name for slot in slots}) != len(slots):
            raise ValueError("publication requires at least two uniquely named fixed slots")
        capacity = len(slots) if capacity is None else capacity
        if type(history_count) is not int or history_count < 0 or type(capacity) is not int or not history_count + 2 <= capacity <= len(slots):
            raise ValueError("capacity must satisfy history_count + 2 <= capacity <= configured slot count")
        self.path = Path(path).resolve()
        self.history_count, self.capacity = history_count, capacity
        self._slots = {slot.name: slot for slot in sorted(slots, key=lambda item: item.name)}
        for field in ("workspace_id", "backends_file"):
            if len({getattr(slot, field) for slot in slots}) != len(slots):
                raise ValueError(f"slots must have distinct {field}")
        for index, left in enumerate(slots):
            for right in slots[index + 1:]:
                if Path(left.data_dir).is_relative_to(right.data_dir) or Path(right.data_dir).is_relative_to(left.data_dir):
                    raise ValueError("slot data directories must be disjoint, not equal or nested")
        controls = [self.path, Path(str(self.path) + ".state.lock"), Path(str(self.path) + ".writer.lock"),
                    *(Path(str(self.path) + f".slot-{name}.lock") for name in self._slots)]
        if any(path.is_relative_to(slot.data_dir) for slot in slots for path in controls):
            raise ValueError("publication marker and locks must be outside all slot data directories")
        if any(path.resolve() == Path(slot.backends_file) for slot in slots for path in controls):
            raise ValueError("publication marker and locks must not alias backend configuration files")
        for path in controls:
            if path.is_symlink():
                raise ValueError("publication control files must not have symlink aliases")
            try:
                if path.stat().st_nlink > 1:
                    raise ValueError("publication control files must not have hardlink aliases")
            except FileNotFoundError:
                pass
        self._operation: _Operation | None = None

    def slot(self, name: str) -> SlotSpec:
        """Look up a configured immutable route.

        Args:
            name (str): Configured slot name.
        Returns:
            SlotSpec: Physical namespace specification.
        Raises:
            ValueError: The name is not configured.
        """
        if name not in self._slots:
            raise ValueError(f"unknown publication slot: {name!r}")
        return self._slots[name]

    def status(self) -> PublicationStatus:
        """Inspect routing, timestamps and point-in-time lease occupancy.

        Args:
            None.
        Returns:
            PublicationStatus: Detached JSON data. Lease observations do not
                authorize deletion; only the cleaning context can do that.
        Raises:
            InvalidPublicationState: State, namespace or policy is inconsistent.
        """
        with self._lock("state"):
            record = self._read()
            leases: dict[str, Literal["leased", "drained"]] = {}
            for name in record["records"]:
                try:
                    with self._lease(name, exclusive=True):
                        leases[name] = "drained"
                except Busy:
                    leases[name] = "leased"
            return {**record, "leases": leases}

    def read(self) -> Release:
        """Read ACTIVE without acquiring a request lease.

        Args:
            None.
        Returns:
            Release: Routing identity; pin it before serving.
        Raises:
            NoActiveRelease: Nothing has been activated.
        """
        with self._lock("state"):
            active = self._read()["active"]
            if active is None:
                raise NoActiveRelease("no knowledge release has been activated")
            return Release(**active)

    @contextmanager
    def pin(self, expected: Release | None = None) -> Iterator[Release]:
        """Lease ACTIVE for a new question or retained history for its child.

        Args:
            expected (Release | None): Existing question identity, still valid
                after cutover while published and retained. Omit for new questions.
        Yields:
            Release: Identity protected through provider teardown, not against
                an ACTIVE switch. Only cleanup waits for this lease.
        Raises:
            NoActiveRelease: ACTIVE has not been initialized.
            StaleRelease: The expected release is gone, cleaning or unpublished.
        """
        with ExitStack() as leases:
            with self._lock("state"):
                record = self._read()
                if expected is None:
                    if record["active"] is None:
                        raise NoActiveRelease("no knowledge release has been activated")
                    release = Release(**record["active"])
                else:
                    release = expected
                version = self._version(record, release)
                if version["status"] != "published" and not (version["status"] == "failed" and version["rejected_at"] is not None):
                    raise StaleRelease("requested release is not retained for serving")
                leases.enter_context(self._lease(release.slot, exclusive=False))
            yield release

    @contextmanager
    def pin_candidate(self, expected: Release) -> Iterator[Release]:
        """Protect an authorized child probe before importing providers.

        Args:
            expected (Release): Identity authorized by probing.
        Yields:
            Release: Child-owned protection that survives builder death.
        Raises:
            StaleRelease: Authorization is absent or stale.
        """
        with ExitStack() as leases:
            with self._lock("state"):
                if self._read()["probe"] != asdict(expected):
                    raise StaleRelease("candidate probe authorization is absent or stale")
                leases.enter_context(self._lease(expected.slot, exclusive=False))
            yield expected

    @contextmanager
    def probing(self, candidate: Release) -> Iterator[Release]:
        """Authorize read-only probes while retaining writer ownership.

        Args:
            candidate (Release): Owned build/activation/rollback target. All
                storage writes must end before entering this context.
        Yields:
            Release: Identity available to child-held pin_candidate leases.
        Raises:
            Busy: An unpublished probe child prevents restoring exclusive ownership.
            PublicationError: The caller lacks a valid publication operation.
        Notes:
            Historical rollback targets use shared ownership; their existing
            readers continue. Probe failure never deletes successful history.
        """
        operation = self._owned(candidate)
        if operation.mode == "clean" or operation.probing or operation.probe_failed:
            raise PublicationError("probing requires a nonfailed publication operation")
        restore_exclusive = operation.exclusive
        with self._lock("state"):
            record = self._read()
            if self._version(record, candidate)["status"] not in ("building", "ready", "published") or record["probe"] is not None:
                raise StaleRelease("release is not eligible for probe authorization")
            record["probe"] = asdict(candidate)
            self._write(record)
            if restore_exclusive:
                fcntl.flock(operation.lease, fcntl.LOCK_SH)
                operation.exclusive = False
            operation.probing = True
        failed = False
        try:
            yield candidate
        except BaseException:
            failed = True
            raise
        finally:
            operation.probe_failed = True
            operation.probing = False
            with self._lock("state"):
                record = self._read()
                if record["probe"] != asdict(candidate):
                    raise StaleRelease("probe authorization changed unexpectedly")
                record["probe"] = None
                version = self._version(record, candidate)
                if failed and version["status"] in ("building", "ready"):
                    version.update(status="failed", failed_at=_now())
                self._write(record)
                if restore_exclusive:
                    try:
                        fcntl.flock(operation.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except OSError as error:
                        version.update(status="failed", failed_at=_now())
                        self._write(record)
                        if error.errno in (errno.EACCES, errno.EAGAIN):
                            raise Busy("candidate probe still has a live child lease") from error
                        raise
                    operation.exclusive = True
                operation.probe_failed = failed

    @contextmanager
    def rebuilding(self) -> Iterator[Release]:
        """Reserve empty capacity without evicting successful history for a build.

        Args:
            None.
        Yields:
            Release: New candidate durably recorded before caller storage writes.
        Raises:
            Busy: No empty capacity, a writer, an existing ready candidate, or
                unconfirmed post-publication health.
        Notes:
            Exit never activates. Unready exit marks failed; crashes leave an
            abandoned build. Neither is overwritten before cleanup commits.
        """
        with self._begin("build") as release:
            yield release

    @contextmanager
    def adopting(self, slot: str | None = None) -> Iterator[Release]:
        """Validate initial prebuilt knowledge without authorizing its deletion.

        Args:
            slot (str | None): Exact prebuilt slot; defaults to the first
                configured name. Failed/abandoned adoption retries this same slot.
        Yields:
            Release: Exclusive candidate ownership for read-only validation.
                Never reset prebuilt storage in this context.
        Raises:
            StaleRelease: ACTIVE exists or another initial slot was recorded.
            Busy: The prebuilt slot still has a child probe lease.
        Notes:
            An adopted record cannot be cleaned before initial activation. A
            failed adoption can be retried without deleting the existing data.
        """
        name = next(iter(self._slots)) if slot is None else self.slot(slot).name
        with self._begin("adopt", slot_name=name) as release:
            yield release

    @contextmanager
    def activating(self, expected: Release | None = None) -> Iterator[Release]:
        """Resume readiness or resolve an uncertain already-active publication.

        Args:
            expected (Release | None): Exact candidate; already-ACTIVE is also
                accepted for idempotent verification. Omit to select ready candidate.
        Yields:
            Release: Ready or already-active identity, without repeating a build.
        Raises:
            StaleRelease: No matching ready/already-active release exists.
        """
        with self._begin("activate", expected) as release:
            yield release

    @contextmanager
    def rolling_back(self, expected: Release | None = None) -> Iterator[Release]:
        """Reserve successful history for validation and immediate atomic rollback.

        Args:
            expected (Release | None): Retained target; default newest history.
        Yields:
            Release: Shared-leased immutable target. Externally validate, then
                activate without draining its readers or current ACTIVE readers.
        Raises:
            StaleRelease: The target is absent or cleanup has started.
        """
        with self._begin("rollback", expected) as release:
            yield release

    def ready(self, candidate: Release) -> None:
        """Idempotently record external validation after all build writes end.

        Args:
            candidate (Release): Identity owned by this caller's build context.
        Returns:
            None: Durable readiness; no routing switch.
        Raises:
            PublicationError: The build is not exclusively owned and validated.
        """
        with self._lock("state"):
            record = self._read()
            if record["active"] == asdict(candidate):
                return
            operation = self._owned(candidate)
            version = self._version(record, candidate)
            if operation.mode not in ("build", "adopt") or not operation.exclusive or operation.probing or operation.probe_failed or record["probe"] is not None:
                raise PublicationError("ready requires exclusive ownership after successful validation")
            if record["candidate"] != asdict(candidate) or version["status"] not in ("building", "ready"):
                raise StaleRelease("candidate is no longer eligible for readiness")
            if version["status"] != "ready":
                version.update(status="ready", ready_at=_now())
                self._write(record)

    def activate(self, candidate: Release, *, reject_previous: Release | None = None) -> Release:
        """Atomically route new questions without waiting for historical readers.

        Args:
            candidate (Release): Owned ready candidate or validated rollback
                target. Already-ACTIVE is an idempotent read even outside context.
            reject_previous (Release | None): Exact current ACTIVE to atomically
                reject during an automatic rollback. Only rollback ownership
                permits this; failed data stays leased and is cleaned separately.
        Returns:
            Release: ACTIVE identity; older questions keep their release leases.
        Raises:
            PublicationError: The target is not ready or context-owned.
            StaleRelease: The target is no longer retained.
            Busy: A different current release still needs health confirmation.
        Notes:
            The switch durably protects its prior release for crash recovery.
            Call confirm_healthy after external post-publication checks succeed;
            until then rebuilding and cleanup of that recovery copy are blocked.
        """
        with self._lock("state"):
            record = self._read()
            if record["active"] == asdict(candidate):
                operation = self._operation
                if (operation is not None and operation.release == candidate and operation.pid == os.getpid()
                        and operation.thread == threading.get_ident() and operation.exclusive):
                    fcntl.flock(operation.lease, fcntl.LOCK_UN)
                    operation.exclusive = False
                return candidate
            operation = self._owned(candidate)
            if operation.mode == "clean" or operation.probing or operation.probe_failed or record["probe"] is not None:
                raise PublicationError("activation requires completed validation and probe teardown")
            version = self._version(record, candidate)
            target = asdict(candidate)
            if record["health_pending"] is not None and operation.mode != "rollback":
                raise Busy("the current release requires health confirmation or validated rollback before another activation")
            if operation.mode == "rollback":
                if target not in record["history"] or version["status"] != "published":
                    raise StaleRelease("rollback target is no longer retained")
            elif not operation.exclusive or record["candidate"] != target or version["status"] != "ready":
                raise PublicationError("candidate must be explicitly ready before activation")
            if reject_previous is not None:
                if operation.mode != "rollback":
                    raise PublicationError("atomic rejection requires owning a validated rollback")
                if record["active"] != asdict(reject_previous):
                    raise StaleRelease("automatic rollback no longer replaces the expected failed ACTIVE")
            now = _now()
            history = [item for item in record["history"] if item != target]
            if record["active"] is not None:
                old = record["active"]
                retired = record["records"][old["slot"]]
                retired["retired_at"] = now
                if reject_previous is None:
                    history.insert(0, old)
                else:
                    retired.update(status="failed", rejected_at=now, failed_at=now)
            record["health_pending"] = {"active": target, "previous": record["active"]}
            record["active"], record["history"] = target, history
            if record["candidate"] == target:
                record["candidate"] = None
            version.update(status="published", activated_at=now, retired_at=None)
            self._write(record)
            if operation.exclusive:
                fcntl.flock(operation.lease, fcntl.LOCK_UN)
                operation.exclusive = False
            return candidate

    def confirm_healthy(self, release: Release) -> None:
        """Record successful post-publication health and release recovery protection.

        Args:
            release (Release): Exact ACTIVE identity whose external health check
                completed, or a revalidated rollback that was just activated.
        Returns:
            None: Idempotent durable confirmation; this never changes routing.
        Raises:
            Busy: Another writer is operating.
            StaleRelease: ACTIVE changed since external validation.
            PublicationError: An owned probe is unfinished or failed.
        Notes:
            Reuses this caller's owning publication writer when called immediately
            after activate; standalone recovery acquires the writer itself.
        """
        operation = self._operation
        owned = operation is not None and operation.pid == os.getpid() and operation.thread == threading.get_ident()
        if owned:
            operation = self._owned(release)
            if operation.mode == "clean" or operation.probing or operation.probe_failed:
                raise PublicationError("health confirmation requires completed successful validation")
        with (nullcontext() if owned else self._lock("writer", nonblocking=True)), self._lock("state"):
            record = self._read()
            if record["active"] != asdict(release):
                raise StaleRelease("health confirmation no longer matches ACTIVE")
            if record["health_pending"] is not None:
                record["health_pending"] = None
                self._write(record)

    def reject_history(self, release: Release) -> None:
        """Remove a failed post-publication release from successful retention.

        Args:
            release (Release): Previously published history, never ACTIVE or a
                pending candidate. Typically called after validated rollback.
        Returns:
            None: Rejection is durable and idempotent; cleanup remains explicit.
        Raises:
            Busy: Another writer owns publication.
            StaleRelease: The release is not eligible retained history.
        Notes:
            Existing questions and their children retain their expected-release
            leases. Rejection never waits for or terminates those requests.
        """
        with self._lock("writer", nonblocking=True), self._lock("state"):
            record = self._read()
            target = asdict(release)
            version = self._version(record, release)
            if target in (record["active"], record["candidate"]):
                raise StaleRelease("cannot reject ACTIVE or a pending candidate as historical knowledge")
            if version["status"] == "failed" and version["rejected_at"] is not None:
                return
            if target not in record["history"] or version["status"] != "published":
                raise StaleRelease("only retained published history can be rejected")
            record["history"] = [item for item in record["history"] if item != target]
            now = _now()
            version.update(status="failed", rejected_at=now, failed_at=now)
            if record["probe"] == target:
                record["probe"] = None
            self._write(record)

    @contextmanager
    def cleaning(self, expected: Release | None = None) -> Iterator[Release]:
        """Reserve an eligible drained release for physical deletion and commit.

        Args:
            expected (Release | None): Exact victim; omit to choose failed,
                abandoned, interrupted-cleanup or excess historical data.
        Yields:
            Release: Writer plus exclusive victim lease through physical deletion
                and cleanup_complete. ACTIVE, ready candidates and history quota
                stay protected. Pending health protects all successful history
                plus its recovery copy, even when that copy was rejected.
        Raises:
            NoCleanupAvailable: Nothing is eligible under retention policy.
            Busy: Eligible victims are leased or another writer is operating.
            StaleRelease: Explicit victim is absent or protected.
        Notes:
            Cleaning is persisted before yield. Uncommitted exit/crash retains
            occupied capacity for retry; there is no automatic success commit.
        """
        with self._lock("writer", nonblocking=True), ExitStack() as leases:
            with self._lock("state"):
                record = self._read()
                candidates = self._cleanup_candidates(record)
                if expected is not None:
                    if expected not in candidates:
                        raise StaleRelease("requested cleanup victim is absent or protected")
                    candidates = [expected]
                if not candidates:
                    raise NoCleanupAvailable("no failed or excess historical release is eligible for cleanup")
                for victim in candidates:
                    try:
                        lease = leases.enter_context(self._lease(victim.slot, exclusive=True))
                        break
                    except Busy:
                        continue
                else:
                    raise Busy("eligible cleanup releases still have live leases")
                version = self._version(record, victim)
                version.update(status="cleaning", cleanup_started_at=version["cleanup_started_at"] or _now(), cleanup_failed_at=None)
                if record["probe"] == asdict(victim):
                    record["probe"] = None
                self._write(record)
                self._operation = _Operation(victim, "clean", os.getpid(), threading.get_ident(), lease, True)
            try:
                yield victim
            finally:
                try:
                    with self._lock("state"):
                        record = self._read()
                        version = record["records"].get(victim.slot)
                        if version is not None and version["version"] == victim.version:
                            version["cleanup_failed_at"] = _now()
                            self._write(record)
                finally:
                    self._operation = None

    def cleanup_complete(self, victim: Release) -> None:
        """Commit removal only after the caller's physical deletion succeeds.

        Args:
            victim (Release): Exact identity from this caller's cleaning context.
        Returns:
            None: Slot becomes reusable; repeated commit is idempotent.
        Raises:
            PublicationError: No owning exclusive cleanup context exists.
            StaleRelease: The victim no longer matches cleanup state.
        """
        operation = self._owned(victim)
        if operation.mode != "clean" or not operation.exclusive:
            raise PublicationError("cleanup commit requires the owning exclusive cleaning context")
        with self._lock("state"):
            record = self._read()
            if victim.slot not in record["records"]:
                return
            if self._version(record, victim)["status"] != "cleaning":
                raise StaleRelease("release is not in cleanup")
            del record["records"][victim.slot]
            record["history"] = [item for item in record["history"] if item != asdict(victim)]
            if record["candidate"] == asdict(victim):
                record["candidate"] = None
            self._write(record)

    def _cleanup_candidates(self, record: PublicationState) -> list[Release]:
        failed = [Release(slot, version["version"]) for slot, version in record["records"].items()
                  if version["status"] in ("building", "failed", "cleaning")
                  and (version["activated_at"] is None or version["rejected_at"] is not None)
                  and not (version["origin"] == "adopted" and record["active"] is None)]
        historical = [] if record["health_pending"] is not None else [
            Release(**item) for item in reversed(record["history"][self.history_count:])
        ]
        recovery = None if record["health_pending"] is None else record["health_pending"]["previous"]
        return [release for release in failed + historical if asdict(release) != recovery]

    def _owned(self, candidate: Release) -> _Operation:
        operation = self._operation
        if operation is None or operation.pid != os.getpid() or operation.thread != threading.get_ident():
            raise PublicationError("release mutation requires this caller's live publication context")
        if operation.release != candidate:
            raise StaleRelease("release does not belong to this publication context")
        return operation

    @staticmethod
    def _version(record: PublicationState, release: Release) -> VersionRecord:
        version = record["records"].get(release.slot)
        if version is None or version["version"] != release.version:
            raise StaleRelease("release is no longer retained in its physical slot")
        return version

    @contextmanager
    def _begin(self, mode: Literal["build", "adopt", "activate", "rollback"], expected: Release | None = None, *, slot_name: str | None = None) -> Iterator[Release]:
        with self._lock("writer", nonblocking=True), ExitStack() as leases:
            with self._lock("state"):
                record = self._read()
                pending = record["candidate"]
                if mode == "build":
                    if record["health_pending"] is not None:
                        raise Busy("the current release requires health confirmation or validated rollback before rebuilding")
                    if record["active"] is None and any(item["origin"] == "adopted" for item in record["records"].values()):
                        raise Busy("initial prebuilt knowledge requires retrying adoption, not resetting another slot")
                    if pending is not None and self._version(record, Release(**pending))["status"] == "ready":
                        raise Busy("a validated candidate is waiting; activate it before rebuilding")
                    free = [name for name in self._slots if name not in record["records"]]
                    if not free or len(record["records"]) >= self.capacity:
                        raise Busy("publication capacity is occupied; clean eligible drained releases before rebuilding")
                    candidate = Release(free[0], str(uuid4()))
                elif mode == "adopt":
                    if record["active"] is not None or set(record["records"]) - {slot_name}:
                        raise StaleRelease("adoption requires unactivated prebuilt knowledge in this exact slot")
                    previous = record["records"].get(slot_name)
                    if previous is not None and (previous["origin"] != "adopted" or previous["status"] not in ("building", "ready", "failed")):
                        raise StaleRelease("slot was not recorded as retryable initial prebuilt knowledge")
                    candidate = Release(cast(str, slot_name), previous["version"] if previous is not None and previous["status"] == "ready" else str(uuid4()))
                elif mode == "activate":
                    if expected is not None and record["active"] == asdict(expected):
                        candidate = expected
                    else:
                        if pending is None or (expected is not None and pending != asdict(expected)):
                            raise StaleRelease("no matching validated candidate is waiting for activation")
                        candidate = Release(**pending)
                        if self._version(record, candidate)["status"] != "ready":
                            raise StaleRelease("candidate has not passed validation")
                else:
                    target = record["history"][0] if expected is None and record["history"] else (asdict(expected) if expected is not None else None)
                    if target is None or target not in record["history"]:
                        raise StaleRelease("no matching successful history is retained for rollback")
                    candidate = Release(**target)
                    if self._version(record, candidate)["status"] != "published":
                        raise StaleRelease("rollback target is already being cleaned")
                exclusive = mode in ("build", "adopt") or self._version(record, candidate)["status"] != "published"
                lease = leases.enter_context(self._lease(candidate.slot, exclusive=exclusive))
                if mode in ("build", "adopt"):
                    if pending is not None:
                        abandoned = self._version(record, Release(**pending))
                        if abandoned["status"] == "building":
                            abandoned.update(status="failed", failed_at=_now())
                    if mode != "adopt" or previous is None or previous["status"] != "ready":
                        record["records"][candidate.slot] = {
                            "version": candidate.version, "origin": "adopted" if mode == "adopt" else "built",
                            "status": "building", "created_at": _now(), "ready_at": None,
                            "activated_at": None, "retired_at": None, "failed_at": None, "rejected_at": None,
                            "cleanup_started_at": None, "cleanup_failed_at": None,
                        }
                    record["candidate"] = asdict(candidate)
                    record["probe"] = None
                    self._write(record)
                elif record["probe"] is not None:
                    record["probe"] = None
                    self._write(record)
                self._operation = _Operation(candidate, mode, os.getpid(), threading.get_ident(), lease, exclusive)
            try:
                yield candidate
            finally:
                try:
                    if mode in ("build", "adopt"):
                        with self._lock("state"):
                            record = self._read()
                            version = record["records"].get(candidate.slot)
                            if version is not None and version["version"] == candidate.version:
                                if version["status"] == "building" or record["probe"] == asdict(candidate):
                                    if version["status"] in ("building", "ready"):
                                        version.update(status="failed", failed_at=_now())
                                    record["probe"] = None
                                    self._write(record)
                finally:
                    self._operation = None

    @contextmanager
    def _lock(self, kind: str, *, nonblocking: bool = False) -> Iterator[None]:
        if not self.path.parent.is_dir():
            raise FileNotFoundError(f"publication parent directory does not exist: {self.path.parent}")
        path = Path(str(self.path) + f".{kind}.lock")
        if path.is_symlink():
            raise InvalidPublicationState("publication lock file has a symlink alias")
        try:
            if path.stat().st_nlink > 1:
                raise InvalidPublicationState("publication lock file has hardlink aliases")
        except FileNotFoundError:
            pass
        lock = FileLock(path, timeout=0 if nonblocking else -1)
        try:
            lock.acquire()
        except Timeout as error:
            raise Busy(f"publication {kind} is owned by another operation") from error
        try:
            yield
        finally:
            lock.release()

    @contextmanager
    def _lease(self, slot: str, *, exclusive: bool) -> Iterator[int]:
        path = Path(str(self.path) + f".slot-{slot}.lock")
        if path.is_symlink():
            raise InvalidPublicationState("publication slot lease file has a symlink alias")
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            if os.fstat(descriptor).st_nlink > 1:
                raise InvalidPublicationState("publication slot lease file has hardlink aliases")
            try:
                fcntl.flock(descriptor, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
            except OSError as error:
                if error.errno in (errno.EACCES, errno.EAGAIN):
                    raise Busy(f"knowledge slot {slot} still has a live lease") from error
                raise
            yield descriptor
        finally:
            os.close(descriptor)

    def _read(self) -> PublicationState:
        slots = {name: asdict(spec) for name, spec in self._slots.items()}
        policy = {"history_count": self.history_count, "capacity": self.capacity}
        if self.path.is_symlink():
            raise InvalidPublicationState("publication marker has a symlink alias")
        try:
            with self.path.open("rb") as stream:
                if os.fstat(stream.fileno()).st_nlink > 1:
                    raise InvalidPublicationState("publication marker has hardlink aliases")
                raw = stream.read(_MAX_STATE_BYTES + 1)
        except FileNotFoundError:
            return {"format": 2, "policy": policy, "slots": slots, "active": None, "candidate": None, "history": [], "records": {}, "probe": None, "health_pending": None}
        if len(raw) > _MAX_STATE_BYTES:
            raise InvalidPublicationState("publication marker exceeds 64 KiB")
        try:
            record = json.loads(raw, object_pairs_hook=_unique_object)
        except (ValueError, UnicodeDecodeError) as error:
            raise InvalidPublicationState("publication marker is not valid JSON") from error
        if isinstance(record, dict) and record.get("format") == 1:
            raise InvalidPublicationState("legacy format-1 publication requires explicit migration; no existing data was discarded")
        if (not isinstance(record, dict) or set(record) != {"format", "policy", "slots", "active", "candidate", "history", "records", "probe", "health_pending"}
                or type(record["format"]) is not int or record["format"] != 2 or record["slots"] != slots or record["policy"] != policy
                or not isinstance(record["policy"], dict) or any(type(value) is not int for value in record["policy"].values())):
            raise InvalidPublicationState("publication schema or configured namespaces/retention policy differ")
        if (not isinstance(record["records"], dict) or len(record["records"]) > self.capacity
                or not record["records"].keys() <= slots.keys() or not isinstance(record["history"], list)
                or any(item is None for item in record["history"]) or (record["history"] and record["active"] is None)):
            raise InvalidPublicationState("publication occupancy exceeds configured routes/capacity")
        timestamps = {"created_at", "ready_at", "activated_at", "retired_at", "failed_at", "rejected_at", "cleanup_started_at", "cleanup_failed_at"}
        versions = set()
        for name, version in record["records"].items():
            if not isinstance(version, dict) or set(version) != {"version", "origin", "status", *timestamps}:
                raise InvalidPublicationState("invalid publication lifecycle record")
            try:
                Release(name, version["version"])
                for key in timestamps:
                    value = version[key]
                    if value is not None and (not isinstance(value, str) or datetime.fromisoformat(value).utcoffset() != timezone.utc.utcoffset(None)):
                        raise ValueError("timestamps must be UTC")
            except (ValueError, TypeError, AttributeError) as error:
                raise InvalidPublicationState("invalid publication lifecycle identity/timestamp") from error
            if (version["version"] in versions or version["created_at"] is None or version["origin"] not in ("built", "adopted")
                    or version["status"] not in ("building", "ready", "published", "failed", "cleaning")):
                raise InvalidPublicationState("ambiguous publication lifecycle record")
            versions.add(version["version"])
            if version["status"] in ("ready", "published") and version["ready_at"] is None:
                raise InvalidPublicationState("ready/published release lacks validation timestamp")
            if version["status"] == "published" and version["activated_at"] is None:
                raise InvalidPublicationState("published release lacks activation timestamp")
            if version["status"] == "cleaning" and version["cleanup_started_at"] is None:
                raise InvalidPublicationState("cleanup release lacks start timestamp")
            if version["status"] == "failed" and version["failed_at"] is None:
                raise InvalidPublicationState("failed release lacks failure timestamp")
            if version["rejected_at"] is not None and (version["status"] not in ("failed", "cleaning") or version["activated_at"] is None or version["retired_at"] is None):
                raise InvalidPublicationState("rejected release is not retired published knowledge")
        pointers = [record["active"], record["candidate"], record["probe"], *record["history"]]
        for item in pointers:
            if item is None:
                continue
            if not isinstance(item, dict) or set(item) != {"slot", "version"}:
                raise InvalidPublicationState("invalid publication release pointer")
            try:
                Release(**item)
            except (ValueError, TypeError, AttributeError) as error:
                raise InvalidPublicationState("invalid publication release identity") from error
            if item["slot"] not in record["records"] or record["records"][item["slot"]]["version"] != item["version"]:
                raise InvalidPublicationState("publication pointer identifies an absent or stale slot")
        identities = [item for item in [record["active"], record["candidate"], *record["history"]] if item is not None]
        if len({item["slot"] for item in identities}) != len(identities):
            raise InvalidPublicationState("active, candidate and history identities overlap")
        active, candidate = record["active"], record["candidate"]
        if active is not None and (record["records"][active["slot"]]["status"] != "published" or record["records"][active["slot"]]["retired_at"] is not None):
            raise InvalidPublicationState("ACTIVE is not a current published release")
        if candidate is not None and record["records"][candidate["slot"]]["status"] not in ("building", "ready", "failed", "cleaning"):
            raise InvalidPublicationState("candidate is not an unpublished release")
        for item in record["history"]:
            version = record["records"][item["slot"]]
            if version["status"] not in ("published", "cleaning") or version["activated_at"] is None or version["retired_at"] is None:
                raise InvalidPublicationState("history is not previously published and retired")
        for item in record["history"][:self.history_count]:
            if record["records"][item["slot"]]["status"] == "cleaning":
                raise InvalidPublicationState("cleanup targets protected successful history")
        for name, version in record["records"].items():
            identity = {"slot": name, "version": version["version"]}
            if version["activated_at"] is not None and version["rejected_at"] is None and identity not in [active, *record["history"]]:
                raise InvalidPublicationState("published release lacks routing/history ownership")
            if version["status"] in ("building", "ready", "failed") and version["activated_at"] is not None and version["rejected_at"] is None:
                raise InvalidPublicationState("unpublished release has an activation timestamp")
            if version["status"] in ("building", "ready") and identity != candidate:
                raise InvalidPublicationState("unpublished live candidate lacks ownership")
        if record["probe"] is not None and record["records"][record["probe"]["slot"]]["status"] not in ("building", "ready", "published"):
            raise InvalidPublicationState("probe authorization is stale")
        health = record["health_pending"]
        if health is not None:
            if not isinstance(health, dict) or set(health) != {"active", "previous"} or active is None or health["active"] != active:
                raise InvalidPublicationState("health confirmation does not identify ACTIVE")
            previous = health["previous"]
            if previous is not None:
                if not isinstance(previous, dict) or set(previous) != {"slot", "version"}:
                    raise InvalidPublicationState("invalid health recovery release pointer")
                try:
                    version = self._version(record, Release(**previous))
                except (ValueError, TypeError, AttributeError, StaleRelease) as error:
                    raise InvalidPublicationState("health recovery release is stale or malformed") from error
                if previous == active or version["activated_at"] is None or version["status"] == "cleaning":
                    raise InvalidPublicationState("health recovery release is not protected retired knowledge")
        return cast(PublicationState, record)

    def _write(self, record: PublicationState) -> None:
        payload = json.dumps(record, sort_keys=True, allow_nan=False).encode("utf-8")
        if len(payload) > _MAX_STATE_BYTES:
            raise InvalidPublicationState("publication marker exceeds 64 KiB")
        try:
            mode = stat.S_IMODE(self.path.stat().st_mode)
        except FileNotFoundError:
            mode = 0o600
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(mode="wb", dir=self.path.parent, delete=False) as stream:
                temporary = stream.name
                stream.write(payload)
                stream.flush()
                os.chmod(temporary, mode)
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            descriptor = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        finally:
            if temporary is not None:
                Path(temporary).unlink(missing_ok=True)
