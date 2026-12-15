"""Immutable deployment configuration for publication, retention and update jobs."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from .publication import Publication, Release, SlotSpec

CONFIG_ENV = "RUBIKSQL_PUBLICATION_CONFIG"
IMMUTABLE_ENV = "RUBIKSQL_IMMUTABLE_KNOWLEDGE"


def _number(value: float, name: str, *, minimum: float = 0, integer: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and at least {minimum}")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")


@dataclass(frozen=True)
class RetentionConfig:
    """Mode B keeps successful history; mode A deletes unused historical data.

    Args:
        mode (str): ``history`` (B, default) or ``unused`` (A).
        keep_history (int): Successful rollback copies in mode B; default one.
        max_versions (int): Hard capacity including candidate and draining copies.
    """

    mode: str = "history"
    keep_history: int = 1
    max_versions: int = 3

    def __post_init__(self) -> None:
        if self.mode not in {"history", "unused"}:
            raise ValueError("retention.mode must be history or unused")
        _number(self.keep_history, "retention.keep_history", integer=True)
        _number(self.max_versions, "retention.max_versions", minimum=2, integer=True)
        if self.max_versions < self.history_count + 2:
            raise ValueError("max_versions must fit active, retained history and one candidate")

    @property
    def history_count(self) -> int:
        """Return the number of successful history copies protected from cleanup."""
        return self.keep_history if self.mode == "history" else 0


@dataclass(frozen=True)
class LifecycleConfig:
    """Question-level cancellation and drain observability deadlines, in seconds."""

    question_timeout_seconds: float = 900
    drain_warning_seconds: float = 300
    cleanup_interval_seconds: float = 30
    cancel_grace_seconds: float = 10
    stale_knowledge_seconds: float = 86400
    probe_timeout_seconds: float = 180

    def __post_init__(self) -> None:
        for item in fields(self):
            _number(getattr(self, item.name), f"lifecycle.{item.name}", minimum=0.001)


@dataclass(frozen=True)
class RetryConfig:
    """One update's shared retry budget; SDK retries are disabled for its models."""

    max_retries: int = 5
    initial_delay_seconds: float = 2
    max_delay_seconds: float = 60
    jitter_fraction: float = 0.2
    total_budget_seconds: float = 3600

    def __post_init__(self) -> None:
        _number(self.max_retries, "retry.max_retries", integer=True)
        for name in ("initial_delay_seconds", "max_delay_seconds", "total_budget_seconds"):
            _number(getattr(self, name), f"retry.{name}", minimum=0.001)
        _number(self.jitter_fraction, "retry.jitter_fraction")
        if self.jitter_fraction > 1 or self.max_delay_seconds < self.initial_delay_seconds:
            raise ValueError("invalid retry delay or jitter bounds")


@dataclass(frozen=True)
class ScheduleConfig:
    """Daily local-time starts and a permitted business window; no job is installed.

    Args:
        enabled (bool): Enable the optional foreground scheduler, default true.
        timezone (str): IANA zone, default UTC; deployments should set it explicitly.
        at (str): Local HH:MM start, default 02:00.
        interval_days (int): Positive local-calendar day frequency, default one.
        window_start (str): Inclusive permitted start, default 00:00.
        window_end (str): Exclusive window end, default 06:00; equal endpoints mean all day.
    """

    enabled: bool = True
    timezone: str = "UTC"
    at: str = "02:00"
    interval_days: int = 1
    window_start: str = "00:00"
    window_end: str = "06:00"

    def __post_init__(self) -> None:
        from .publication_schedule import validate_schedule

        validate_schedule(self)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"publication configuration repeats key {key!r}")
        result[key] = value
    return result


def _options(kind: type, value: Any) -> Any:
    if not isinstance(value, dict) or value.keys() - {item.name for item in fields(kind)}:
        raise ValueError(f"invalid {kind.__name__} fields")
    return kind(**value)


@dataclass(frozen=True)
class PublicationConfig:
    """Own fixed isolated storage routes and immutable local publication policy.

    Args:
        state_file (Path): Absolute control marker outside every slot directory.
        slots (tuple[SlotSpec, ...]): Pre-provisioned routes, exactly the capacity.
        path (Path | None): Loaded config path used by child processes.
        retention (RetentionConfig): Successful history and hard capacity.
        lifecycle (LifecycleConfig): Question, drain and cleanup deadlines.
        schedule (ScheduleConfig): Optional scheduler and allowed update window.
        retry (RetryConfig): Shared bounded stage retry budget.
    """

    state_file: Path
    slots: tuple[SlotSpec, ...]
    path: Path | None = None
    retention: RetentionConfig = field(default_factory=RetentionConfig)
    lifecycle: LifecycleConfig = field(default_factory=LifecycleConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)

    @classmethod
    def load(cls, path: str | Path) -> PublicationConfig:
        """Load strict format-2 JSON without opening providers or resolving secrets.

        Args:
            path (str | Path): Absolute path to a credential-free config file.

        Returns:
            PublicationConfig: Validated deployment with backend byte fingerprints.

        Raises:
            ValueError: Configuration is malformed, legacy, or aliases control files.
            OSError: A referenced file cannot be read.
        """
        config_path = Path(path)
        if not config_path.is_absolute():
            raise ValueError("publication configuration path must be absolute")
        raw = json.loads(config_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
        required = {"format", "state_file", "slots"}
        optional = {"retention", "lifecycle", "schedule", "retry"}
        if not isinstance(raw, dict) or not required <= raw.keys() or raw.keys() - required - optional:
            raise ValueError("publication configuration requires format, state_file and slots")
        if type(raw["format"]) is not int or raw["format"] != 2:
            raise ValueError("publication format=2 required; coordinate legacy deployment migration")
        if not isinstance(raw["state_file"], str) or not Path(raw["state_file"]).is_absolute():
            raise ValueError("publication state_file must be an absolute path")
        retention = _options(RetentionConfig, raw.get("retention", {}))
        if not isinstance(raw["slots"], list) or len(raw["slots"]) != retention.max_versions:
            raise ValueError("configure exactly retention.max_versions isolated slots")
        marker = Path(raw["state_file"]).resolve()
        controls = {marker, *(Path(str(marker) + suffix) for suffix in (".state.lock", ".writer.lock", ".schedule.json", ".schedule.lock", ".operations.json", ".operations.lock"))}
        slots = []
        slot_required = {"name", "data_dir", "workspace_id", "backends_file"}
        for item in raw["slots"]:
            if not isinstance(item, dict) or not slot_required <= item.keys() or item.keys() - slot_required - {"postgres_schema"}:
                raise ValueError("invalid publication slot fields")
            if not all(isinstance(item[key], str) and item[key].strip() for key in slot_required):
                raise ValueError("publication slot fields must be nonempty strings")
            backend = Path(item["backends_file"])
            if not backend.is_absolute():
                raise ValueError("slot backends_file must be absolute")
            controls.add(Path(str(marker) + f".slot-{item['name']}.lock"))
            slots.append(SlotSpec(**item, backends_digest=hashlib.sha256(backend.read_bytes()).hexdigest()))
        if config_path.resolve() in controls or any(Path(slot.backends_file).resolve() in controls for slot in slots):
            raise ValueError("publication configuration/backend files must not alias control files")
        result = cls(marker, tuple(slots), config_path.resolve(), retention,
                     _options(LifecycleConfig, raw.get("lifecycle", {})),
                     _options(ScheduleConfig, raw.get("schedule", {})),
                     _options(RetryConfig, raw.get("retry", {})))
        result.publication()
        return result

    def publication(self) -> Publication:
        """Return the controller without mutating deployment state or opening stores."""
        return Publication(self.state_file, self.slots, history_count=self.retention.history_count,
                           capacity=self.retention.max_versions)

    def environment(self, release: Release) -> dict[str, str]:
        """Return one child's detached static route, rejecting backend file edits.

        Args:
            release (Release): Controller-issued version and slot identity.

        Returns:
            dict[str, str]: Environment with immutable knowledge and no recursive gateway.

        Raises:
            ValueError: Backend file changed; resolved environment must also remain frozen.
        """
        slot = self.publication().slot(release.slot)
        if hashlib.sha256(Path(slot.backends_file).read_bytes()).hexdigest() != slot.backends_digest:
            raise ValueError("publication backend configuration changed; coordinated redeployment required")
        environment = dict(os.environ)
        for name in (CONFIG_ENV, "RUBIKSQL_RETRIEVAL_VERSION_FILE", "RUBIKSQL_READER_GENERATION", "RUBIKSQL_PG_SCHEMA"):
            environment.pop(name, None)
        environment.update({"RUBIKSQL_DATA_DIR": slot.data_dir, "RUBIKSQL_WORKSPACE_ID": slot.workspace_id,
                            "RUBIKSQL_BACKENDS_FILE": slot.backends_file, "RUBIKSQL_RETRIEVAL_VERSION": release.version,
                            IMMUTABLE_ENV: "1"})
        if slot.postgres_schema is not None:
            environment["RUBIKSQL_PG_SCHEMA"] = slot.postgres_schema
        return environment
