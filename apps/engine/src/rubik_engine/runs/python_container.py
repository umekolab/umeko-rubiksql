"""Stream ordinary files through an engine-only Unix socket to the second UID.

The numerical supervisor gets a preopened listener, not directory permissions.
Its untrusted children get no transport descriptors or engine credentials.
"""
from __future__ import annotations

import array
from contextlib import ExitStack
import json
import os
from pathlib import Path
import select
import socket
import stat
import time


def _root(config):
    return Path((config or {}).get("jobs_root") or os.environ.get("RUBIK_PYTHON_JOBS_ROOT", "/python-jobs"))


def availability(config=None) -> str | None:
    try:
        root = _root(config)
        ready = json.loads((root / "ready.json").read_text(encoding="utf-8"))
        if (ready.get("protocol") != 3 or not ready.get("permission_isolation")
                or not ready.get("seccomp") or not ready.get("serial")):
            return "Python sandbox service has not established required OS isolation"
        if abs(time.time() - ready["updated"]) > 10:
            return "Python sandbox service heartbeat expired"
        if not stat.S_ISSOCK((root / "service.sock").stat().st_mode):
            return "Python sandbox service socket is unavailable"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return "Python sandbox service is unavailable: " + str(exc)
    return None


def _send_json(stream, value):
    _write(stream, json.dumps(value).encode() + b"\n")
    stream.flush()


def _write(stream, block):
    data = memoryview(block)
    while data:
        written = stream.write(data)
        if not written:
            raise EOFError("sandbox transfer closed early")
        data = data[written:]


def _receive_json(stream):
    line = stream.readline(1024 * 1024 + 1)
    if not line.endswith(b"\n") or len(line) > 1024 * 1024:
        raise ValueError("invalid sandbox message")
    return json.loads(line)


def _receive_file(stream, path, size):
    if not isinstance(size, int) or size < 0:
        raise ValueError("invalid sandbox file size")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as destination:
        while size:
            block = stream.read(min(size, 64 * 1024))
            if not block:
                raise EOFError("sandbox transfer closed early")
            destination.write(block)
            size -= len(block)


def run(workdir: Path, command: list[str], memory_bytes: int, cpu_seconds: float,
        wall_seconds: float, *, config=None) -> dict:
    cfg = config or {}
    unavailable = availability(cfg)
    if unavailable:
        raise RuntimeError(unavailable)
    if not command or command[0] not in ("python", "python3", "/usr/bin/python3", "/usr/local/bin/python", __import__("sys").executable):
        raise ValueError("sandbox command must invoke Python")
    workdir = Path(workdir)
    files = [{"name": p.name, "size": p.lstat().st_size} for p in workdir.iterdir()
             if stat.S_ISREG(p.lstat().st_mode)]
    readonly = cfg.get("readonly_inputs", {})
    references = [{"name": name, "size": Path(path).stat().st_size} for name, path in readonly.items()]
    if any(Path(item["name"]).name != item["name"] or item["name"] in (".", "..") for item in references):
        raise ValueError("invalid readonly input name")
    request = {"command": command[1:], "files": files, "input_bytes": sum(p["size"] for p in files),
               "readonly_inputs": references,
               "landlock": cfg.get("landlock", os.environ.get("RUBIK_PYTHON_LANDLOCK", "auto")),
               "limits": {"memory_bytes": memory_bytes, "cpu_seconds": cpu_seconds,
                          "wall_seconds": wall_seconds, "max_output_bytes": int(cfg.get("max_output_bytes", 32 * 1024**2))}}
    for key in ("startup_marker", "startup_seconds", "startup_cpu_seconds"):
        if key in cfg:
            request["limits"][key] = cfg[key]
    startup_seconds = float(cfg.get("startup_seconds", 300)) if cfg.get("startup_marker") else 0
    deadline = time.monotonic() + startup_seconds + wall_seconds + float(cfg.get("service_timeout_seconds", 5)) + 10
    with ExitStack() as stack, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(startup_seconds + wall_seconds + 15)
        connection.connect(str(_root(cfg) / "service.sock"))
        with connection.makefile("rwb", buffering=0) as stream:
            _send_json(stream, request)
            if references:
                descriptors = []
                for item in references:
                    source = stack.enter_context(open(readonly[item["name"]], "rb"))
                    if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                        raise ValueError("readonly input must be a regular file")
                    descriptors.append(source.fileno())
                connection.sendmsg([b"F"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", descriptors))])
            for item in files:
                fd = os.open(workdir / item["name"], os.O_RDONLY | os.O_NOFOLLOW)
                with os.fdopen(fd, "rb") as source:
                    remaining = item["size"]
                    while remaining:
                        block = source.read(min(remaining, 64 * 1024))
                        if not block:
                            raise EOFError("input changed during transfer")
                        _write(stream, block)
                        remaining -= len(block)
            cancelled = False
            while not select.select([connection], [], [], 0.02)[0]:
                event = cfg.get("cancel_event")
                if event is not None and event.is_set() and not cancelled:
                    _send_json(stream, {"cancel": True})
                    cancelled = True
                if time.monotonic() >= deadline:
                    _send_json(stream, {"cancel": True})
                    raise RuntimeError("Python sandbox response deadline exceeded")
            response = _receive_json(stream)
            for item in response.get("files", []):
                name = item["name"]
                if not isinstance(name, str) or Path(name).name != name or name in (".", ".."):
                    raise ValueError("invalid sandbox file name")
                _receive_file(stream, workdir / name, item["size"])
            _send_json(stream, {"collected": True})
            if _receive_json(stream) != {"cleaned": True}:
                raise RuntimeError("Python sandbox cleanup was not acknowledged")
            return response["result"]
