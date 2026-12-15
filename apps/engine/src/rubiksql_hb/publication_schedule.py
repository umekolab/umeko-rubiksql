"""Run configured knowledge refreshes without overlapping jobs or a task queue."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, time as wall_time, timedelta
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Any, Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from filelock import FileLock, Timeout

if TYPE_CHECKING:
    from .publication_config import PublicationConfig


class Schedule(Protocol):
    """The scheduling fields owned by PublicationConfig, without provider imports."""

    enabled: bool
    timezone: str
    at: str
    interval_days: int
    window_start: str
    window_end: str


def _time(value: str) -> wall_time:
    if not isinstance(value, str) or re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value) is None:
        raise ValueError("schedule times must use HH:MM in the range 00:00–23:59")
    return wall_time.fromisoformat(value)


def validate_schedule(schedule: Schedule) -> None:
    """Validate the publication owner's daily scheduling policy.

    Args:
        schedule (Schedule): Enabled flag, IANA timezone, local trigger/window times
            and a positive whole-day interval. Equal window endpoints mean all day.

    Raises:
        ValueError: A value is invalid or the trigger falls outside its window.
    """
    if type(schedule.enabled) is not bool or type(schedule.interval_days) is not int or schedule.interval_days < 1:
        raise ValueError("schedule requires a boolean enabled and positive integer interval_days")
    if not isinstance(schedule.timezone, str) or not schedule.timezone:
        raise ValueError("schedule timezone must be an IANA timezone name")
    try:
        ZoneInfo(schedule.timezone)
    except (ValueError, ZoneInfoNotFoundError) as error:
        raise ValueError("schedule timezone must be an available IANA timezone name") from error
    at, start, end = (_time(value) for value in (schedule.at, schedule.window_start, schedule.window_end))
    allowed = start == end or (start <= at < end if start < end else at >= start or at < end)
    if not allowed:
        raise ValueError("schedule at must fall within the business window")


def _utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("schedule clock must return a timezone-aware datetime")
    return value.astimezone(UTC)


def _local_instant(day: date, at: wall_time, zone: ZoneInfo) -> datetime:
    local = datetime.combine(day, at)
    # Round-tripping detects gaps; selecting the earlier UTC value consumes a fold
    # only once. The two-day bound also covers zones that skipped an entire date.
    for minute in range(2 * 24 * 60 + 1):
        candidate = local + timedelta(minutes=minute)
        instants = [candidate.replace(tzinfo=zone, fold=fold).astimezone(UTC) for fold in (0, 1)]
        valid = [value for value in instants if value.astimezone(zone).replace(tzinfo=None) == candidate]
        if valid:
            return min(valid)
    raise ValueError("schedule local time cannot be resolved within two days")


def _bounds(day: date, schedule: Schedule, zone: ZoneInfo) -> tuple[datetime, datetime]:
    start, end = _time(schedule.window_start), _time(schedule.window_end)
    end_day = day if start < end else day + timedelta(days=1)
    return _local_instant(day, start, zone), _local_instant(end_day, end, zone)


def window_end(now: datetime, schedule: Schedule) -> datetime | None:
    """Return the containing business window's exclusive UTC deadline, if any.

    Args:
        now (datetime): A timezone-aware clock value, including for manual refresh.
        schedule (Schedule): Valid daily policy; enabled affects automatic triggers
            only and does not disable the business-window boundary.

    Returns:
        datetime | None: Exclusive UTC end, or None outside the window. Overnight
            windows are supported. DST gaps advance to the first valid local minute;
            ambiguous boundaries use their first occurrence.

    Raises:
        ValueError: The clock or schedule is invalid.
    """
    validate_schedule(schedule)
    instant = _utc(now)
    zone = ZoneInfo(schedule.timezone)
    today = instant.astimezone(zone).date()
    for day in (today, today - timedelta(days=1)):
        start, end = _bounds(day, schedule, zone)
        if start <= instant < end:
            return end
    return None


def due_at(now: datetime, schedule: Schedule, *, anchor_date: date | None = None) -> datetime | None:
    """Find the latest eligible occurrence in the current business window.

    Args:
        now (datetime): A timezone-aware clock value.
        schedule (Schedule): Daily trigger policy. Disabled schedules have no due time.
        anchor_date (date | None): First cadence day. The scheduler persists its first
            enabled check's local date; omission treats today as the first cadence day.

    Returns:
        datetime | None: The due UTC instant, or None. Missed windows are not replayed.
            A DST gap moves a trigger to the first valid minute; a fold triggers once.

    Raises:
        ValueError: The clock, cadence anchor or schedule is invalid.
    """
    validate_schedule(schedule)
    instant = _utc(now)
    zone = ZoneInfo(schedule.timezone)
    today = instant.astimezone(zone).date()
    anchor = today if anchor_date is None else anchor_date
    if type(anchor) is not date:
        raise ValueError("schedule anchor_date must be a date")
    if not schedule.enabled:
        return None
    at, start = _time(schedule.at), _time(schedule.window_start)
    for day in (today, today - timedelta(days=1)):
        elapsed = (day - anchor).days
        if elapsed < 0 or elapsed % schedule.interval_days:
            continue
        due = _local_instant(day, at, zone)
        window_day = day if at >= start else day - timedelta(days=1)
        opening, closing = _bounds(window_day, schedule, zone)
        if opening <= due <= instant < closing:
            return due
    return None


def _policy(schedule: Schedule) -> dict[str, Any]:
    return {name: getattr(schedule, name) for name in ("timezone", "at", "interval_days", "window_start", "window_end")}


def _paths(config: PublicationConfig) -> tuple[Path, Path]:
    marker = Path(config.state_file)
    ledger, lock = (Path(str(marker) + suffix) for suffix in (".schedule.json", ".schedule.lock"))
    protected = [marker, Path(config.path), *(Path(slot.backends_file) for slot in config.slots)]
    for path in (ledger, lock):
        if path.is_symlink():
            raise ValueError("schedule control files must not be symlinks")
        if path.exists() and (not stat.S_ISREG(path.stat().st_mode) or path.stat().st_nlink != 1):
            raise ValueError("schedule control files must be regular files without hardlink aliases")
        if any(path.resolve() == other.resolve() or (path.exists() and other.exists() and path.samefile(other)) for other in protected):
            raise ValueError("schedule control files overlap publication configuration or state")
        if any(path.resolve().is_relative_to(Path(slot.data_dir).resolve()) for slot in config.slots):
            raise ValueError("schedule control files must be outside knowledge slot directories")
    return ledger, lock


def _read_ledger(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("rb") as stream:
        data = stream.read(65537)
    if len(data) > 65536:
        raise ValueError("schedule ledger exceeds its size limit")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("schedule ledger repeats a key")
            result[key] = value
        return result

    try:
        ledger = json.loads(data, object_pairs_hook=unique_object)
        required = {"format", "policy", "anchor_date", "last_due", "started_at", "finished_at", "status", "exit_code"}
        if not isinstance(ledger, dict) or set(ledger) != required or type(ledger["format"]) is not int or ledger["format"] != 1:
            raise ValueError("invalid ledger shape")
        date.fromisoformat(ledger["anchor_date"])
        if not isinstance(ledger["policy"], dict):
            raise ValueError("invalid ledger policy")
        for name in ("last_due", "started_at", "finished_at"):
            if ledger[name] is not None:
                _utc(datetime.fromisoformat(ledger[name]))
        if ledger["status"] not in (None, "started", "completed", "skipped-busy", "failed"):
            raise ValueError("invalid ledger status")
        if ledger["exit_code"] is not None and type(ledger["exit_code"]) is not int:
            raise ValueError("invalid ledger exit code")
        if (ledger["last_due"] is None) != (ledger["started_at"] is None) or (ledger["last_due"] is None) != (ledger["status"] is None):
            raise ValueError("inconsistent ledger timestamps")
        if ledger["status"] in (None, "started"):
            if ledger["finished_at"] is not None or ledger["exit_code"] is not None:
                raise ValueError("unfinished ledger has a completion result")
        elif ledger["finished_at"] is None:
            raise ValueError("finished ledger has no completion timestamp")
        if ledger["status"] == "completed" and ledger["exit_code"] != 0 or ledger["status"] == "skipped-busy" and ledger["exit_code"] != 4:
            raise ValueError("ledger status conflicts with process exit code")
    except (ValueError, TypeError, UnicodeError) as error:
        raise ValueError("schedule ledger is invalid; inspect it before restarting the scheduler") from error
    return ledger


def _write_ledger(path: Path, ledger: dict[str, Any]) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(ledger, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _refresh(command: Sequence[str]) -> int:
    # A new trigger or scheduler interruption must not kill an already-running
    # writer. Its own publication lock/deadline controls its lifecycle.
    process = subprocess.Popen(command, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return process.wait()


def run_due(
    config: PublicationConfig, *, clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    runner: Callable[[Sequence[str]], int] = _refresh,
) -> dict[str, Any]:
    """Consume at most one due occurrence and run the ordinary refresh command.

    Args:
        config (PublicationConfig): Loaded deployment configuration with a file path.
        clock (Callable[[], datetime]): Injectable aware clock, sampled before and after
            a refresh. Defaults to the current UTC time.
        runner (Callable[[Sequence[str]], int]): Synchronous child runner. Exit 4 means
            the publication writer is busy; other nonzero exits are failures.

    Returns:
        dict[str, Any]: A credential-free status and, when triggered, due time/exit code.
            Schedule and manual writer contention are skipped, never queued. A durable
            reservation prevents duplicate starts after a scheduler crash. Occurrences
            reached during a previous job are coalesced, not replayed after it finishes.

    Raises:
        ValueError: Configuration, clock or the persisted schedule ledger is invalid.
        OSError: Control files cannot be read/written or a child cannot be started.
    """
    validate_schedule(config.schedule)
    now = _utc(clock())
    if not config.schedule.enabled:
        return {"status": "disabled"}
    if config.path is None or not Path(config.path).is_absolute():
        raise ValueError("scheduled refresh requires a loaded absolute configuration path")
    ledger_path, lock_path = _paths(config)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(lock_path, timeout=0, mode=0o600)
    try:
        lock.acquire()
    except Timeout:
        return {"status": "skipped-busy", "reason": "scheduler-running"}
    try:
        _paths(config)
        ledger = _read_ledger(ledger_path)
        today = now.astimezone(ZoneInfo(config.schedule.timezone)).date()
        policy = _policy(config.schedule)
        if ledger is None:
            ledger = {"format": 1, "policy": policy, "anchor_date": today.isoformat(), "last_due": None,
                      "started_at": None, "finished_at": None, "status": None, "exit_code": None}
            _write_ledger(ledger_path, ledger)
        elif ledger["policy"] != policy:
            # A deliberate policy change starts a new day cadence, while preserving
            # the last job's timestamps so a just-completed occurrence is not replayed.
            ledger.update(policy=policy, anchor_date=today.isoformat())
            _write_ledger(ledger_path, ledger)
        due = due_at(now, config.schedule, anchor_date=date.fromisoformat(ledger["anchor_date"]))
        if due is None:
            return {"status": "not-due"}
        consumed = [datetime.fromisoformat(ledger[key]) for key in ("last_due", "finished_at") if ledger[key] is not None]
        if any(due <= _utc(value) for value in consumed):
            return {"status": "not-due", "reason": "already-consumed", "due_at": due.isoformat()}
        ledger.update(last_due=due.isoformat(), started_at=now.isoformat(), finished_at=None, status="started", exit_code=None)
        _write_ledger(ledger_path, ledger)
        command = [sys.executable, "-m", "rubiksql_hb.publication_runtime", "--config", str(config.path), "--refresh", "--execute"]
        try:
            code = runner(command)
            if type(code) is not int:
                raise ValueError("schedule runner must return an integer process exit code")
        except Exception:
            ledger.update(status="failed", finished_at=max(now, _utc(clock())).isoformat())
            _write_ledger(ledger_path, ledger)
            raise
        status = "completed" if code == 0 else "skipped-busy" if code == 4 else "failed"
        ledger.update(status=status, exit_code=code, finished_at=max(now, _utc(clock())).isoformat())
        _write_ledger(ledger_path, ledger)
        return {"status": status, "due_at": due.isoformat(), "exit_code": code}
    finally:
        lock.release()


def main(argv: Sequence[str] | None = None) -> int:
    """Run one due check or stay in the foreground until stopped.

    Args:
        argv (Sequence[str] | None): CLI arguments; defaults to process arguments.

    Returns:
        int: Zero for a successful/skipped check or a clean foreground stop, two for
            a configuration/operational error or failed one-shot refresh.

    Notes:
        No customer service, cron entry or infrastructure is installed. Foreground
        mode reloads the publication file each check, and does not replay missed jobs.
    """
    from .publication_config import CONFIG_ENV, PublicationConfig
    from .redaction import public_error_envelope

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=os.environ.get(CONFIG_ENV))
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=30)
    args = parser.parse_args(argv)
    try:
        if not args.config:
            raise ValueError("--config or RUBIKSQL_PUBLICATION_CONFIG is required")
        if not math.isfinite(args.poll_seconds) or args.poll_seconds <= 0:
            raise ValueError("--poll-seconds must be positive and finite")
        while True:
            result = run_due(PublicationConfig.load(args.config))
            if args.once or result["status"] not in ("disabled", "not-due"):
                print(json.dumps(result, sort_keys=True), flush=True)
            if args.once:
                return 2 if result["status"] == "failed" else 0
            time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        return 0
    except Exception as error:
        print(public_error_envelope(error, code="KNOWLEDGE_SCHEDULE_FAILED", stage="SCHEDULE"), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
