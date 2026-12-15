"""Controlled knowledge rebuild publication; candidate data remains owned by HB.

One small shared file coordinates a deployment's static knowledge generation.
It is not a database snapshot or a distributed lease: all writers must use the
same maintenance boundary and all readers must see atomic file replacements.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from functools import wraps
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import TYPE_CHECKING, Concatenate, ParamSpec, TypeVar
from uuid import uuid4

from filelock import FileLock

if TYPE_CHECKING:
    import heavenbase as hb

_P = ParamSpec("_P")
_T = TypeVar("_T")

VERSION_FILE_ENV = "RUBIKSQL_RETRIEVAL_VERSION_FILE"
VERSION_ENV = "RUBIKSQL_RETRIEVAL_VERSION"
READER_ENV = "RUBIKSQL_READER_GENERATION"


class KnowledgeGeneration:
    """Own the publication boundary for one deployment's in-place rebuilds.

    Readers never wait for a rebuild or silently reuse its previous generation.
    The writer lock is process-safe on a local filesystem. A shared filesystem
    needs independently verified lock/rename semantics before multi-host use.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        """Select an existing parent directory without creating or publishing data.

        Args:
            path: Shared marker path outside directories replaced by the builder.

        Raises:
            ValueError: The marker path is empty.
        """
        if not os.fspath(path).strip():
            raise ValueError("knowledge generation file path must not be empty")
        self.path = Path(path).resolve()
        self._refresh_lock = threading.RLock()
        self._reader_version: str | None = None

    def bind_reader(self) -> str:
        """Pin a supervised reader to the generation selected before its process started.

        Args:
            None.

        Returns:
            str: The worker's immutable generation token.

        Raises:
            RuntimeError: The caller is not a matching supervised worker or the
                published generation changed. Restart the process, not just HB.
        """
        with self._refresh_lock:
            version = self.read()
            marker = os.environ.get(VERSION_FILE_ENV)
            expected = self._reader_version or os.environ.get(READER_ENV)
            if marker is None or Path(marker).resolve() != self.path or expected != version:
                raise RuntimeError("managed reader generation changed or is not supervised; start a fresh process with rubiksql-hb-watch")
            self._reader_version = version
            return version

    def read(self) -> str:
        """Read the current ready token; missing, failed and rebuilding fail closed.

        Returns:
            str: Unique token from the last successful managed rebuild.

        Raises:
            OSError: The marker cannot be read.
            ValueError: The marker is malformed or exceeds the 4 KiB limit.
            RuntimeError: Knowledge is rebuilding or its last rebuild failed.
        """
        with self.path.open("rb") as stream:
            raw = stream.read(4097)
        if len(raw) > 4096:
            raise ValueError("knowledge generation marker exceeds 4 KiB")
        record = json.loads(raw)
        if (
            not isinstance(record, dict)
            or set(record) != {"format", "state", "version"}
            or type(record["format"]) is not int
            or record["format"] != 1
            or record["state"] not in ("ready", "building", "failed")
            or not isinstance(record["version"], str)
            or len(record["version"]) != 32
            or any(char not in "0123456789abcdef" for char in record["version"])
        ):
            raise ValueError("invalid knowledge generation marker")
        if record["state"] != "ready":
            raise RuntimeError(f"knowledge generation is {record['state']}; retry after a successful rebuild")
        return record["version"]

    @contextmanager
    def reading(self, workspace: hb.HeavenBase | None = None) -> Iterator[str]:
        """Guard one read against a rebuild starting or finishing during execution.

        Args:
            workspace: Optional supervised reader. It cannot adopt a new
                generation inside the old process, even after HB.refresh().

        Yields:
            str: Ready token to pass directly to HB's ``cache_version``.

        Raises:
            RuntimeError: A rebuild overlaps the read; its result must be discarded.
            OSError: Publication state cannot be observed.
            ValueError: Publication state is invalid.
        """
        with self._refresh_lock:
            version = self.read() if workspace is None else self.bind_reader()
            if workspace is not None and getattr(workspace, "_rubiksql_generation_seen", None) != version:
                workspace.refresh()
                workspace._rubiksql_generation_seen = version
        yield version
        if self.read() != version:
            raise RuntimeError("knowledge generation changed during retrieval; retry the query")

    @contextmanager
    def rebuilding(self) -> Iterator[str]:
        """Gate readers, run a complete rebuild/validation, then publish on success.

        All data writes and validation must finish inside this boundary. Exceptions
        publish ``failed``, never restore ``ready`` over partially modified data.
        A killed writer leaves ``building``. Once the writer is confirmed stopped,
        rerunning a *complete* rebuild recovers either state without a force flag.

        Yields:
            str: Unique token that will become ready only on normal completion.

        Raises:
            filelock.Timeout: Another rebuild owns the publication lock.
            OSError: The marker cannot be published.
        """
        with FileLock(str(self.path) + ".lock", timeout=0):
            version = uuid4().hex
            self._publish("building", version)
            try:
                yield version
            except BaseException:
                self._publish("failed", version)
                raise
            else:
                self._publish("ready", version)

    def _publish(self, state: str, version: str) -> None:
        """Replace a complete, flushed marker on the same filesystem."""
        record = {"format": 1, "state": state, "version": version}
        try:
            mode = stat.S_IMODE(self.path.stat().st_mode)
        except FileNotFoundError:
            mode = 0o600
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as stream:
                temporary = stream.name
                json.dump(record, stream, sort_keys=True)
                stream.flush()
                os.chmod(temporary, mode)
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            if os.name == "posix":
                directory_fd = os.open(self.path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        finally:
            if temporary is not None:
                Path(temporary).unlink(missing_ok=True)


def retrieval_options() -> dict[str, str]:
    """Resolve the server's explicit cache mode from its environment.

    Returns:
        dict[str, str]: Arguments for ``open_workspace``; empty means live reads.

    Raises:
        ValueError: Static and managed modes conflict or a value is empty.
    """
    supplied = {key: os.environ[key] for key in (VERSION_ENV, VERSION_FILE_ENV) if key in os.environ}
    if len(supplied) > 1:
        raise ValueError(f"choose only one of {VERSION_ENV} and {VERSION_FILE_ENV}")
    if any(not value.strip() for value in supplied.values()):
        raise ValueError("retrieval version configuration must not be empty")
    return {("retrieval_version_file" if key == VERSION_FILE_ENV else "retrieval_version"): value for key, value in supplied.items()}


def knowledge_read(function: Callable[Concatenate[hb.HeavenBase, _P], _T]) -> Callable[Concatenate[hb.HeavenBase, _P], _T]:
    """Guard a complete knowledge tool, including multi-query business fusion.

    Args:
        function: Read-only tool whose first argument is its workspace.

    Returns:
        Callable: The same tool contract, discarding results across publication.
    """

    @wraps(function)
    def guarded(ws: hb.HeavenBase, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        generation = getattr(ws, "_rubiksql_knowledge_generation", None)
        with generation.reading(ws) if generation is not None else nullcontext():
            result = function(ws, *args, **kwargs)
        return result

    return guarded


def _stop_child(process: subprocess.Popen, timeout: float = 5) -> None:
    """Reap the owned foreground process group before launching another worker."""
    if process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
        process.wait()


def watch(argv: Sequence[str] | None = None) -> int:
    """Run a foreground query worker only while its published generation is ready.

    All backend choices use the same process lifecycle. Changing generation
    replaces the worker, including HB candidate caches and provider clients.
    Missing, building or failed publication stops serving until recovery.
    This is a maintenance-window supervisor, not a session-preserving proxy.

    Args:
        argv: Optional CLI arguments; defaults to process arguments.

    Returns:
        int: The worker's exit code if it exits without a generation change.

    Raises:
        OSError: The worker cannot be launched.
        ValueError: Publication or configuration is malformed.
    """
    parser = argparse.ArgumentParser(description=watch.__doc__)
    parser.add_argument("--version-file", required=True)
    parser.add_argument("--poll-seconds", type=float, default=0.25)
    parser.add_argument("--stdio", action="store_true", help="Exit 75 on generation change so an MCP client can reconnect and initialize a fresh session")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not 0.02 <= args.poll_seconds <= 60:
        parser.error("supply a foreground command and poll-seconds between 0.02 and 60")
    if VERSION_ENV in os.environ or READER_ENV in os.environ:
        parser.error("watch cannot nest or combine with a static retrieval version")
    generation = KnowledgeGeneration(args.version_file)
    child: subprocess.Popen | None = None
    current: str | None = None

    def terminate(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        while True:
            try:
                ready = generation.read()
            except (FileNotFoundError, RuntimeError):
                ready = None
            if ready != current:
                if child is not None:
                    _stop_child(child)
                    child = None
                    if args.stdio:
                        return 75
                current = ready
            if current is not None:
                if child is None:
                    environment = {**os.environ, VERSION_FILE_ENV: str(generation.path), READER_ENV: current}
                    child = subprocess.Popen(command, env=environment, start_new_session=os.name == "posix")
                elif child.poll() is not None:
                    return child.returncode if child.returncode >= 0 else 1
            time.sleep(args.poll_seconds)
    finally:
        if child is not None:
            _stop_child(child)
        signal.signal(signal.SIGTERM, previous)


def main(argv: Sequence[str] | None = None) -> int:
    """Run a foreground rebuild command and publish only when it exits successfully.

    Args:
        argv: Optional CLI arguments; defaults to the process arguments.

    Returns:
        int: Zero after publication; nonzero on command failure.

    Raises:
        OSError: The command or publication file cannot be opened.
        filelock.Timeout: Another rebuild is already active.
    """
    supplied = list(sys.argv[1:] if argv is None else argv)
    if any(item == "--publication-config" or item.startswith("--publication-config=") for item in supplied):
        from .publication_runtime import main as publish

        return publish([item.replace("--publication-config", "--config", 1)
                        if item == "--publication-config" or item.startswith("--publication-config=") else item
                        for item in supplied])
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "For online isolated publication use --publication-config PATH --help. "
        "The --version-file mode below rebuilds in place during maintenance."
    ))
    parser.add_argument("--version-file", required=True, help="Shared marker outside the rebuilt data directory")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- COMMAND [ARGS]; must include validation and never detach")
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a foreground rebuild command is required after --")

    # Keep normal shutdown inside the publication boundary. SIGKILL cannot be
    # handled: it leaves `building`, and recovery requires confirming the entire
    # old command tree is stopped, not merely the wrapper process.
    def terminate(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    handles_signals = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGTERM, terminate) if handles_signals else None
    try:
        with KnowledgeGeneration(args.version_file).rebuilding():
            process = subprocess.Popen(command, start_new_session=os.name == "posix")
            try:
                returncode = process.wait()
                if returncode:
                    raise subprocess.CalledProcessError(returncode, command)
            except BaseException:
                _stop_child(process)
                raise
    except subprocess.CalledProcessError as error:
        return error.returncode if error.returncode > 0 else 1
    finally:
        if handles_signals:
            signal.signal(signal.SIGTERM, previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(watch(sys.argv[2:]) if sys.argv[1:2] == ["watch"] else main())
