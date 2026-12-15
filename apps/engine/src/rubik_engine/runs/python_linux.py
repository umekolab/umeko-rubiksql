"""Linux-only Python execution with bubblewrap, seccomp, and delegated cgroup v2.

The operator must provision a private writable cgroup with cpu, memory and pids
controllers (for systemd deployments, Delegate=cpu memory pids) and run the
engine in a supervisor leaf inside that delegated subtree. This module
does not grant permissions or change host configuration. Only /work is writable;
the runtime libraries and interpreter are explicit read-only mounts.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import errno
import math
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import uuid


def _config(config=None):
    cfg = dict(config or {})
    cfg["cgroup_root"] = cfg.get("cgroup_root") or os.environ.get("RUBIK_PYTHON_CGROUP_ROOT") or "/sys/fs/cgroup/rubik-python-workspace"
    cfg["interpreter"] = cfg.get("runtime_python") or cfg.get("interpreter") or "/usr/bin/python3"
    cfg.setdefault("runtime_ro", [str(p) for p in (Path("/usr/lib"), Path("/lib"), Path("/lib64"), Path("/usr/share/zoneinfo"), Path("/etc/alternatives"), Path("/etc/ld.so.cache")) if p.exists()])
    return cfg


def availability(config=None) -> str | None:
    """Return a concrete missing prerequisite, or None; never weaken isolation."""
    if sys.platform != "linux":
        return "Linux Python sandbox requires a native Linux host"
    cfg = _config(config)
    if not shutil.which("bwrap"):
        return "bubblewrap (bwrap) is not installed"
    if not ctypes.util.find_library("seccomp"):
        return "libseccomp is not installed"
    if not Path(cfg["interpreter"]).is_file():
        return "configured sandbox Python interpreter is missing"
    root = Path(cfg["cgroup_root"])
    try:
        enabled = (root / "cgroup.subtree_control").read_text().split()
    except OSError as exc:
        return f"dedicated cgroup v2 delegation unavailable: {exc}"
    if not {"cpu", "memory", "pids"}.issubset(enabled):
        return "dedicated cgroup must delegate cpu, memory and pids controllers"
    if not os.access(root, os.W_OK) or not os.access(root / "cgroup.procs", os.W_OK):
        return "dedicated cgroup is not writable by the engine user"
    try:
        membership = next(line.split(":", 2)[2] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::"))
        delegated = "/" + str(root.relative_to("/sys/fs/cgroup"))
        if not membership.startswith(delegated.rstrip("/") + "/"):
            return "engine must run in a supervisor leaf inside its delegated cgroup subtree"
    except (OSError, ValueError, StopIteration) as exc:
        return f"cannot establish delegated cgroup membership: {exc}"
    for path in cfg["runtime_ro"]:
        if not Path(path).is_absolute() or not Path(path).exists():
            return f"read-only runtime path is unavailable: {path}"
    return None


def _seccomp_file(path: Path) -> None:
    lib = ctypes.CDLL(ctypes.util.find_library("seccomp"), use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_export_bpf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    context = lib.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not context:
        raise OSError("seccomp_init failed")
    try:
        deny = 0x00050000 | errno.EPERM  # SCMP_ACT_ERRNO(EPERM)
        for name in ("clone", "clone3", "fork", "vfork", "unshare", "setns", "socket", "socketpair", "ptrace", "process_vm_readv", "process_vm_writev", "mount", "umount2", "pivot_root", "move_mount", "open_tree", "fsopen", "fsconfig", "fsmount", "mount_setattr", "bpf", "perf_event_open", "keyctl", "add_key", "request_key", "open_by_handle_at", "userfaultfd", "io_uring_setup"):
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and lib.seccomp_rule_add(context, deny, number, 0) != 0:
                raise OSError(f"cannot install seccomp rule for {name}")
        with path.open("wb") as stream:
            if lib.seccomp_export_bpf(context, stream.fileno()) != 0:
                raise OSError("cannot export seccomp filter")
    finally:
        lib.seccomp_release(context)


_LAUNCH = """
import os, resource, sys
cg, cpu, file_limit, bwrap = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
with open(cg + '/cgroup.procs', 'w') as f: f.write(str(os.getpid()))
os.setsid()
resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, file_limit))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
os.execv(bwrap[0], bwrap)
"""


def _numbers(path: Path) -> dict[str, int]:
    return {key: int(value) for key, value in (line.split() for line in path.read_text().splitlines())}


def _file_sizes(workdir: Path) -> dict[str, int]:
    sizes = {}
    for path in workdir.rglob("*"):
        try:
            info = path.lstat()
            if stat.S_ISREG(info.st_mode):
                sizes[str(path.relative_to(workdir))] = info.st_size
        except FileNotFoundError:
            pass
    return sizes


def run(workdir: Path, command: list[str], memory_bytes: int, cpu_seconds: float,
        wall_seconds: float, *, config=None) -> dict:
    """Execute a single process; all failure paths terminate the private cgroup.

    ``command[0]`` is the Python alias or the configured interpreter. Its remaining
    arguments are passed unchanged, normally ``['-I', '/work/runner.py']``.
    """
    if sys.platform != "linux":
        raise RuntimeError("Linux sandbox cannot run on this platform")
    if memory_bytes <= 0 or cpu_seconds <= 0 or wall_seconds <= 0:
        raise ValueError("sandbox limits must be positive")
    cfg = _config(config)
    if not command or command[0] not in ("python", "python3", str(cfg["interpreter"])):
        raise ValueError("sandbox command must use the configured Python interpreter")
    workdir = Path(workdir).resolve(strict=True)
    if not workdir.is_dir():
        raise ValueError("sandbox workdir must be a directory")
    baseline = _file_sizes(workdir)
    max_output_bytes = int(cfg.get("max_output_bytes", 32 * 1024 * 1024))
    cancel_event = cfg.get("cancel_event")
    cgroup = Path(cfg["cgroup_root"]) / ("run-" + uuid.uuid4().hex)
    cgroup.mkdir()
    started = time.monotonic()
    process = None
    reason = None
    peak = 0
    returncode = -1
    try:
        (cgroup / "memory.max").write_text(str(memory_bytes))
        (cgroup / "memory.swap.max").write_text("0")
        (cgroup / "memory.oom.group").write_text("1")
        (cgroup / "pids.max").write_text("16")
        # One CPU of aggregate bandwidth; cpu.stat enforces the total time budget.
        (cgroup / "cpu.max").write_text("100000 100000")
        (workdir / ".tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="rubik-python-control-") as control:
            control = Path(control)
            _seccomp_file(control / "seccomp.bpf")
            env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "HOME": "/nonexistent", "TMPDIR": "/work/.tmp", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
            # Open before untrusted code and reject symlinks. Later payload path
            # replacements cannot redirect these engine-owned file descriptors.
            stdout_fd = os.open(workdir / "stdout.txt", os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            try:
                stderr_fd = os.open(workdir / "stderr.txt", os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            except BaseException:
                os.close(stdout_fd)
                raise
            with (control / "seccomp.bpf").open("rb") as seccomp, os.fdopen(stdout_fd, "wb") as stdout, os.fdopen(stderr_fd, "wb") as stderr:
                bwrap = [shutil.which("bwrap") or "/usr/bin/bwrap", "--die-with-parent", "--new-session", "--unshare-all", "--unshare-user", "--disable-userns", "--cap-drop", "ALL", "--clearenv"]
                for key, value in env.items():
                    bwrap += ["--setenv", key, value]
                for mount in cfg["runtime_ro"]:
                    bwrap += ["--ro-bind", str(mount), str(mount)]
                bwrap += ["--ro-bind", str(Path(cfg["interpreter"]).resolve()), "/usr/bin/python3", "--proc", "/proc", "--remount-ro", "/proc", "--dev", "/dev", "--remount-ro", "/dev", "--dir", "/tmp", "--bind", str(workdir), "/work", "--chdir", "/work", "--remount-ro", "/", "--seccomp", str(seccomp.fileno()), "/usr/bin/python3", *command[1:]]
                process = subprocess.Popen([sys.executable, "-I", "-c", _LAUNCH, str(cgroup), str(max(1, math.ceil(cpu_seconds))), str(max_output_bytes + 65536), *bwrap], stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, env=env, pass_fds=(seccomp.fileno(),), close_fds=True)
                while process.poll() is None:
                    if cancel_event is not None and cancel_event.is_set():
                        reason = "cancelled"
                        break
                    if time.monotonic() - started >= wall_seconds:
                        reason = "wall_time_limit"
                        break
                    if _numbers(cgroup / "cpu.stat").get("usage_usec", 0) >= cpu_seconds * 1_000_000:
                        reason = "cpu_time_limit"
                        break
                    output_bytes = sum(max(0, size - baseline.get(name, 0)) for name, size in _file_sizes(workdir).items())
                    output_bytes = max(output_bytes, os.fstat(stdout.fileno()).st_size + os.fstat(stderr.fileno()).st_size)
                    if output_bytes > max_output_bytes:
                        reason = "output_limit"
                        break
                    time.sleep(0.02)
                if reason:
                    (cgroup / "cgroup.kill").write_text("1")
                returncode = process.wait(timeout=5)
            events = _numbers(cgroup / "memory.events")
            if events.get("oom_kill", 0) or events.get("oom_group_kill", 0):
                reason = "memory_limit"
            elif returncode in (-signal.SIGXCPU, -signal.SIGKILL) and reason is None:
                reason = "cpu_time_limit"
            elif returncode != 0 and reason is None:
                reason = "process_error"
            final_output = sum(max(0, size - baseline.get(name, 0)) for name, size in _file_sizes(workdir).items())
            if final_output > max_output_bytes and reason in (None, "process_error"):
                reason = "output_limit"
            peak = int((cgroup / "memory.peak").read_text())
    finally:
        # cgroup.kill covers namespace helpers too, including setup failures.
        try:
            (cgroup / "cgroup.kill").write_text("1")
        finally:
            if process is not None and process.poll() is None:
                process.wait(timeout=5)
            for attempt in range(50):
                try:
                    cgroup.rmdir()
                    break
                except OSError as exc:
                    if exc.errno != errno.EBUSY or attempt == 49:
                        raise
                    time.sleep(0.01)
    return {"returncode": returncode, "elapsed_ms": int((time.monotonic() - started) * 1000), "peak_memory_bytes": peak, "termination_reason": reason}
