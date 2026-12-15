"""Windows Python isolation using a fresh zero-capability AppContainer and Job.

The operator supplies a standalone private CPython runtime via runtime_python.
Only private cached runtime copies and fresh run/profile directories receive ACL
grants. The source runtime and host directories are never granted. Runtime copies
are read-only to each active package SID; each invocation keeps a fresh profile.
Windows system files readable
by ALL APPLICATION PACKAGES remain the explicit OS-loader exception.
"""
import ctypes as C
from ctypes import wintypes as W
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid

K = C.WinDLL("kernel32", use_last_error=True)
A = C.WinDLL("advapi32", use_last_error=True)
U = C.WinDLL("userenv", use_last_error=True)
P = C.WinDLL("psapi", use_last_error=True)
PTR = C.c_void_p
SIZE = C.c_size_t
DWORD = W.DWORD
HANDLE = W.HANDLE

def api(lib, name, ret, args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = ret, args
    return fn

def check(value, name):
    if not value:
        raise C.WinError(C.get_last_error(), name)
    return value

close = api(K, "CloseHandle", W.BOOL, [HANDLE])
localfree = api(K, "LocalFree", PTR, [PTR])
api(K, "GetCurrentProcess", HANDLE, [])
api(A, "OpenProcessToken", W.BOOL, [HANDLE, DWORD, C.POINTER(HANDLE)])
api(A, "GetTokenInformation", W.BOOL, [HANDLE, C.c_int, PTR, DWORD, C.POINTER(DWORD)])
api(A, "ConvertSidToStringSidW", W.BOOL, [PTR, C.POINTER(W.LPWSTR)])
api(A, "ConvertStringSecurityDescriptorToSecurityDescriptorW", W.BOOL, [W.LPCWSTR, DWORD, C.POINTER(PTR), PTR])
api(A, "GetSecurityDescriptorDacl", W.BOOL, [PTR, C.POINTER(W.BOOL), C.POINTER(PTR), C.POINTER(W.BOOL)])
api(A, "GetSecurityDescriptorSacl", W.BOOL, [PTR, C.POINTER(W.BOOL), C.POINTER(PTR), C.POINTER(W.BOOL)])
api(A, "SetNamedSecurityInfoW", DWORD, [W.LPWSTR, C.c_int, DWORD, PTR, PTR, PTR, PTR])
api(U, "DeriveAppContainerSidFromAppContainerName", C.c_long, [W.LPCWSTR, C.POINTER(PTR)])
api(U, "CreateAppContainerProfile", C.c_long, [W.LPCWSTR,W.LPCWSTR,W.LPCWSTR,PTR,DWORD,C.POINTER(PTR)])
api(U, "DeleteAppContainerProfile", C.c_long, [W.LPCWSTR])
api(U, "GetAppContainerFolderPath", C.c_long, [W.LPCWSTR,C.POINTER(W.LPWSTR)])
OLE=C.WinDLL("ole32")
api(OLE,"CoTaskMemFree",None,[PTR])
api(A, "FreeSid", PTR, [PTR])
KB=C.WinDLL("kernelbase",use_last_error=True)
api(KB,"DeriveCapabilitySidsFromName",W.BOOL,[W.LPCWSTR,C.POINTER(PTR),C.POINTER(DWORD),C.POINTER(PTR),C.POINTER(DWORD)])

class STARTUPINFO(C.Structure):
    _fields_ = [("cb",DWORD),("lpReserved",W.LPWSTR),("lpDesktop",W.LPWSTR),("lpTitle",W.LPWSTR),
                ("dwX",DWORD),("dwY",DWORD),("dwXSize",DWORD),("dwYSize",DWORD),
                ("dwXCountChars",DWORD),("dwYCountChars",DWORD),("dwFillAttribute",DWORD),("dwFlags",DWORD),
                ("wShowWindow",W.WORD),("cbReserved2",W.WORD),("lpReserved2",PTR),
                ("hStdInput",HANDLE),("hStdOutput",HANDLE),("hStdError",HANDLE)]
class STARTUPINFOEX(C.Structure):
    _fields_ = [("StartupInfo",STARTUPINFO),("lpAttributeList",PTR)]
class PROCESS_INFORMATION(C.Structure):
    _fields_ = [("hProcess",HANDLE),("hThread",HANDLE),("dwProcessId",DWORD),("dwThreadId",DWORD)]
class SECURITY_CAPABILITIES(C.Structure):
    _fields_ = [("AppContainerSid",PTR),("Capabilities",PTR),("CapabilityCount",DWORD),("Reserved",DWORD)]
class SID_AND_ATTRIBUTES(C.Structure):
    _fields_ = [("Sid",PTR),("Attributes",DWORD)]
class TOKEN_GROUPS_ONE(C.Structure):
    _fields_ = [("GroupCount",DWORD),("Groups",SID_AND_ATTRIBUTES*1)]
class BASIC_LIMIT(C.Structure):
    _fields_ = [("PerProcessUserTimeLimit",C.c_longlong),("PerJobUserTimeLimit",C.c_longlong),
                ("LimitFlags",DWORD),("MinimumWorkingSetSize",SIZE),("MaximumWorkingSetSize",SIZE),
                ("ActiveProcessLimit",DWORD),("Affinity",SIZE),("PriorityClass",DWORD),("SchedulingClass",DWORD)]
class IO_COUNTERS(C.Structure):
    _fields_ = [(n,C.c_ulonglong) for n in ["ReadOperationCount","WriteOperationCount","OtherOperationCount","ReadTransferCount","WriteTransferCount","OtherTransferCount"]]
class EXTENDED_LIMIT(C.Structure):
    _fields_ = [("BasicLimitInformation",BASIC_LIMIT),("IoInfo",IO_COUNTERS),("ProcessMemoryLimit",SIZE),
                ("JobMemoryLimit",SIZE),("PeakProcessMemoryUsed",SIZE),("PeakJobMemoryUsed",SIZE)]
class PERFORMANCE_INFORMATION(C.Structure):
    _fields_ = [("cb",DWORD)] + [(n,SIZE) for n in ["CommitTotal","CommitLimit","CommitPeak","PhysicalTotal","PhysicalAvailable","SystemCache","KernelTotal","KernelPaged","KernelNonpaged","PageSize"]] + [(n,DWORD) for n in ["HandleCount","ProcessCount","ThreadCount"]]

api(K,"InitializeProcThreadAttributeList",W.BOOL,[PTR,DWORD,DWORD,C.POINTER(SIZE)])
api(K,"UpdateProcThreadAttribute",W.BOOL,[PTR,DWORD,SIZE,PTR,SIZE,PTR,PTR])
api(K,"DeleteProcThreadAttributeList",None,[PTR])
api(K,"CreateProcessW",W.BOOL,[W.LPCWSTR,W.LPWSTR,PTR,PTR,W.BOOL,DWORD,PTR,W.LPCWSTR,PTR,C.POINTER(PROCESS_INFORMATION)])
api(K,"CreateJobObjectW",HANDLE,[PTR,W.LPCWSTR])
api(K,"SetInformationJobObject",W.BOOL,[HANDLE,C.c_int,PTR,DWORD])
api(K,"QueryInformationJobObject",W.BOOL,[HANDLE,C.c_int,PTR,DWORD,PTR])
api(K,"AssignProcessToJobObject",W.BOOL,[HANDLE,HANDLE])
api(K,"ResumeThread",DWORD,[HANDLE])
api(K,"WaitForSingleObject",DWORD,[HANDLE,DWORD])
api(K,"TerminateJobObject",W.BOOL,[HANDLE,W.UINT])
api(K,"TerminateProcess",W.BOOL,[HANDLE,W.UINT])
api(K,"GetExitCodeProcess",W.BOOL,[HANDLE,C.POINTER(DWORD)])
api(P,"GetPerformanceInfo",W.BOOL,[C.POINTER(PERFORMANCE_INFORMATION),DWORD])
N=C.WinDLL("ntdll")
api(N,"NtQueryInformationToken",C.c_long,[HANDLE,C.c_int,PTR,DWORD,C.POINTER(DWORD)])

def sid_text(sid):
    out = W.LPWSTR()
    check(A.ConvertSidToStringSidW(sid,C.byref(out)),"ConvertSidToStringSid")
    value=out.value
    localfree(out)
    return value

def owner_sid():
    token=HANDLE()
    check(A.OpenProcessToken(K.GetCurrentProcess(),8,C.byref(token)),"OpenProcessToken")
    try:
        size=DWORD()
        A.GetTokenInformation(token,1,None,0,C.byref(size))
        buf=C.create_string_buffer(size.value)
        check(A.GetTokenInformation(token,1,buf,size,C.byref(size)),"TokenUser")
        return sid_text(C.cast(buf,C.POINTER(PTR))[0])
    finally: close(token)

def grant(path, sid=None, writable=False):
    # Protected DACL: host owner/System full; this fresh package SID RX or Modify.
    rights="0x1301bf" if writable else "GRGX"
    descriptor=PTR()
    sddl=f"D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;{owner_sid()})"
    for package in ([sid] if isinstance(sid, str) else (sid or ())):
        sddl += f"(A;OICI;{rights};;;{package})"
    if writable: sddl += "S:(ML;OICI;NW;;;LW)"
    check(A.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl,1,C.byref(descriptor),None),"SDDL")
    try:
        present,defaulted=W.BOOL(),W.BOOL()
        dacl,sacl=PTR(),PTR()
        check(A.GetSecurityDescriptorDacl(descriptor,C.byref(present),C.byref(dacl),C.byref(defaulted)),"DACL")
        flags=0x80000004
        if writable:
            check(A.GetSecurityDescriptorSacl(descriptor,C.byref(present),C.byref(sacl),C.byref(defaulted)),"Label")
            flags |= 0x10
        err=A.SetNamedSecurityInfoW(str(path),1,flags,None,None,dacl,sacl)
        if err: raise C.WinError(err,"SetNamedSecurityInfo")
    finally: localfree(descriptor)


class COMPLETION_PORT(C.Structure):
    _fields_ = [("CompletionKey", PTR), ("CompletionPort", HANDLE)]


class ACCOUNTING(C.Structure):
    _fields_ = [(name, C.c_longlong) for name in ("TotalUserTime", "TotalKernelTime", "ThisPeriodTotalUserTime", "ThisPeriodTotalKernelTime")] + [
        (name, DWORD) for name in ("TotalPageFaultCount", "TotalProcesses", "ActiveProcesses", "TotalTerminatedProcesses")]


api(K, "CreateIoCompletionPort", HANDLE, [HANDLE, HANDLE, SIZE, DWORD])
api(K, "GetQueuedCompletionStatus", W.BOOL, [HANDLE, C.POINTER(DWORD), C.POINTER(SIZE), C.POINTER(PTR), DWORD])


_RUNTIME_LOCK = threading.RLock()
_RUNTIMES = {}


class _SetupCancelled(Exception):
    pass


def _check_cancel(cancel):
    if cancel.is_set():
        raise _SetupCancelled()


def _copy_runtime(source, destination, cancel):
    """Copy a private runtime once; cancellation covers each directory/chunk."""
    _check_cancel(cancel)
    destination.mkdir()
    for entry in source.iterdir():
        _check_cancel(cancel)
        if entry.name == "__pycache__" or entry.name.lower() == ".env" or entry.suffix.lower() in (".env", ".whl"):
            continue
        info = entry.lstat()
        if getattr(info, "st_file_attributes", 0) & 0x400 or entry.is_symlink():
            raise ValueError("private runtime must not contain reparse points")
        target = destination / entry.name
        if stat.S_ISDIR(info.st_mode):
            _copy_runtime(entry, target, cancel)
        elif stat.S_ISREG(info.st_mode):
            with entry.open("rb") as original, target.open("xb") as copied:
                while block := original.read(1024**2):
                    _check_cancel(cancel)
                    copied.write(block)
        else:
            raise ValueError("private runtime must contain ordinary files only")


def _acquire_runtime(runtime, package_sid, cancel, version=""):
    info = runtime.stat()
    key = (str(runtime), info.st_mtime_ns, info.st_size, version)
    with _RUNTIME_LOCK:
        _check_cancel(cancel)
        cached = _RUNTIMES.get(key)
        if cached is None:
            temporary = tempfile.TemporaryDirectory(prefix="rubik-python-runtime-")
            parent = Path(temporary.name)
            grant(parent)
            active = parent / "runtime"
            try:
                _copy_runtime(runtime.parent, active, cancel)
            except BaseException:
                temporary.cleanup()
                raise
            cached = {"temporary": temporary, "path": active, "packages": set()}
            _RUNTIMES[key] = cached
        _check_cancel(cancel)
        cached["packages"].add(package_sid)
        grant(cached["path"], sorted(cached["packages"]))
        return cached


def _release_runtime(cached, package_sid):
    with _RUNTIME_LOCK:
        cached["packages"].discard(package_sid)
        grant(cached["path"], sorted(cached["packages"]))


def availability(config: dict) -> str | None:
    """Describe a missing runtime/API prerequisite; execution never falls back."""
    if sys.platform != "win32":
        return "Windows AppContainer requires Windows"
    runtime = Path(config.get("runtime_python") or "")
    if not runtime.is_absolute() or not runtime.is_file():
        return "Configure runtime_python to a private standalone Python executable"
    if (runtime.parent / "pyvenv.cfg").exists() or (runtime.parent.parent / "pyvenv.cfg").exists():
        return "Windows sandbox requires a standalone runtime, not an engine virtualenv"
    if not (runtime.parent / "Lib" / "encodings").is_dir():
        return "Private Python runtime must contain its complete Lib directory"
    for library, name in ((U, "CreateAppContainerProfile"), (K, "CreateJobObjectW"), (K, "CreateIoCompletionPort")):
        if not getattr(library, name, None):
            return f"Required Windows isolation API unavailable: {name}"
    return None


def _admit(memory_bytes):
    state = PERFORMANCE_INFORMATION()
    state.cb = C.sizeof(state)
    check(P.GetPerformanceInfo(C.byref(state), C.sizeof(state)), "GetPerformanceInfo")
    headroom = (state.CommitLimit - state.CommitTotal) * state.PageSize
    if headroom < memory_bytes + 2 * 1024**3:
        raise RuntimeError(f"Insufficient commit headroom: {headroom}; require {memory_bytes + 2 * 1024**3}")


def _files(directory, *, exclude=None, ceiling=None):
    """Count without following reparse points; bound both bytes and entries."""
    output, total, entries = {}, 0, 0
    pending = [Path(directory)]
    while pending:
        current = pending.pop()
        with os.scandir(current) as scan:
            for item in scan:
                if exclude is not None and Path(item.path) == exclude:
                    continue
                entries += 1
                if entries > 4096:
                    raise ValueError("sandbox file count limit")
                try:
                    info = item.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if getattr(info, "st_file_attributes", 0) & 0x400:
                    raise ValueError("sandbox reparse point")
                if stat.S_ISDIR(info.st_mode):
                    pending.append(Path(item.path))
                elif stat.S_ISREG(info.st_mode):
                    output[Path(item.path)] = info.st_size
                    total += info.st_size
                    if ceiling is not None and total > ceiling:
                        raise ValueError("sandbox output byte limit")
                else:
                    raise ValueError("sandbox output is not a regular file")
    return output


_BOOTSTRAP = '''import os,runpy,sys
root=os.getcwd()
for number,name in ((1,"stdout.txt"),(2,"stderr.txt")):
 fd=os.open(os.path.join(root,name),os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
 os.dup2(fd,number)
 if fd!=number: os.close(fd)
sys.stdout=open(1,"w",encoding="utf-8",buffering=1,closefd=False)
sys.stderr=open(2,"w",encoding="utf-8",buffering=1,closefd=False)
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name="__main__")
'''


def run(workdir: Path, command: list[str], memory_bytes: int, cpu_seconds: float,
        wall_seconds: float, *, config: dict) -> dict:
    """Create, supervise, kill on a limit breach, collect, then delete one profile.

    Job completion notifications turn memory/process allocation failures into
    whole-run termination even when Python catches the originating exception.
    """
    missing = availability(config)
    if missing:
        raise RuntimeError(missing)
    if memory_bytes <= 0 or cpu_seconds <= 0 or wall_seconds <= 0:
        raise ValueError("sandbox resource limits must be positive")
    cancel = config.get("cancel_event")
    budget = int(config["max_output_bytes"])
    max_processes = int(config.get("max_processes", 8))
    if cancel is None or not callable(getattr(cancel, "is_set", None)) or budget <= 0:
        raise ValueError("cancel_event and a positive max_output_bytes are required")
    if max_processes < 1:
        raise ValueError("max_processes must be positive")
    startup_marker = config.get("startup_marker")
    startup_seconds = wall_seconds
    startup_cpu_seconds = cpu_seconds
    if startup_marker is not None:
        if not isinstance(startup_marker, str) or not startup_marker or Path(startup_marker).name != startup_marker:
            raise ValueError("startup_marker must be a filename in the run directory")
        startup_seconds = float(config["startup_seconds"])
        startup_cpu_seconds = float(config["startup_cpu_seconds"])
        if startup_seconds <= 0 or startup_cpu_seconds <= 0:
            raise ValueError("sandbox startup limits must be positive")
    if cancel.is_set():
        return {"returncode": -1, "elapsed_ms": 0, "peak_memory_bytes": 0, "termination_reason": "cancelled"}
    workdir = Path(workdir).resolve(strict=True)
    runtime = Path(config["runtime_python"]).resolve(strict=True)
    if not command or (str(command[0]) not in ("", "python", "python3") and Path(command[0]).resolve() != runtime):
        raise ValueError("sandbox command must use the configured private Python")
    args = list(command[1:])
    while args and args[0] in ("-I", "-B", "-u"):
        args.pop(0)
    if not args:
        raise ValueError("sandbox requires a script in its run directory")
    target = Path(args[0]).resolve(strict=True)
    if target.parent != workdir or not target.is_file():
        raise ValueError("sandbox script must be a file in the run directory")
    input_files = _files(workdir)
    if startup_marker is not None and (workdir / startup_marker).exists():
        raise ValueError("startup marker cannot be a staged input")
    if startup_marker is not None and (workdir / "runtime-start.json").exists():
        raise ValueError("startup acknowledgement cannot be a staged input")
    input_bytes = sum(input_files.values())
    identity = "rubik.python." + uuid.uuid4().hex
    sid = PTR()
    hr = U.CreateAppContainerProfile(identity, identity, "Disposable Rubik Python analysis", None, 0, C.byref(sid))
    if hr < 0:
        raise OSError(f"CreateAppContainerProfile HRESULT {hr & 0xffffffff:#x}")
    process = PROCESS_INFORMATION()
    job = port = attributes = None
    started = time.monotonic()
    ready_at = None
    finished = None
    code_cpu_baseline = 0
    reason, peak, returncode = None, 0, -1
    profile = None
    cached_runtime = None
    package_sid = None
    input_sources = []
    try:
        package = W.LPWSTR()
        hr = U.GetAppContainerFolderPath(sid_text(sid), C.byref(package))
        if hr < 0:
            raise OSError(f"GetAppContainerFolderPath HRESULT {hr & 0xffffffff:#x}")
        profile = Path(package.value).parent
        OLE.CoTaskMemFree(package)
        package_sid = sid_text(sid)
        grant(profile, package_sid, True)
        cached_runtime = _acquire_runtime(runtime, package_sid, cancel, config.get("runtime_version", ""))
        active_runtime = cached_runtime["path"]
        _check_cancel(cancel)
        run_dir = profile / "work"
        shutil.copytree(workdir, run_dir)
        readonly = config.get("readonly_inputs", {})
        handles = {}
        if readonly:
            import msvcrt
            for name, source_path in readonly.items():
                _check_cancel(cancel)
                if Path(name).name != name or name in (".", ".."):
                    raise ValueError("invalid readonly input name")
                source = open(source_path, "rb")
                input_sources.append(source)
                if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                    raise ValueError("readonly input must be a regular file")
                handle = msvcrt.get_osfhandle(source.fileno())
                os.set_handle_inheritable(handle, True)
                handles[name] = handle
            request_path = run_dir / "request.json"
            request = json.loads(request_path.read_text(encoding="utf-8"))
            for item in request["inputs"]:
                if item["file"] in handles:
                    item["handle"] = handles[item["file"]]
            request_path.write_text(json.dumps(request), encoding="utf-8")
        bootstrap = run_dir / "_isolation_bootstrap.py"
        bootstrap.write_text(_BOOTSTRAP, encoding="utf-8")
        baseline = sum(_files(profile, exclude=active_runtime).values())
        env = {"SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"), "TEMP": str(run_dir), "TMP": str(run_dir),
               "USERPROFILE": str(profile), "LOCALAPPDATA": str(profile / "AC"), "APPDATA": str(profile / "AC"),
               "PYTHON_DOTENV_DISABLED": "1",
               "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
        envbuf = C.create_unicode_buffer("\0".join(k + "=" + v for k, v in sorted(env.items())) + "\0\0")
        capabilities = SECURITY_CAPABILITIES(sid, None, 0, 0)
        size = SIZE()
        attribute_count = 2 if handles else 1
        K.InitializeProcThreadAttributeList(None, attribute_count, 0, C.byref(size))
        attributes = C.create_string_buffer(size.value)
        check(K.InitializeProcThreadAttributeList(attributes, attribute_count, 0, C.byref(size)), "InitializeProcThreadAttributeList")
        check(K.UpdateProcThreadAttribute(attributes, 0, 0x20009, C.byref(capabilities), C.sizeof(capabilities), None, None), "AppContainer capabilities")
        if handles:
            handle_list = (HANDLE * len(handles))(*handles.values())
            check(K.UpdateProcThreadAttribute(attributes, 0, 0x20002, handle_list, C.sizeof(handle_list), None, None), "Read-only input handle allowlist")
        startup = STARTUPINFOEX()
        startup.StartupInfo.cb = C.sizeof(startup)
        startup.lpAttributeList = C.cast(attributes, PTR)
        job = check(K.CreateJobObjectW(None, None), "CreateJobObject")
        port = check(K.CreateIoCompletionPort(HANDLE(-1), None, 0, 1), "CreateIoCompletionPort")
        association = COMPLETION_PORT(PTR(1), port)
        check(K.SetInformationJobObject(job, 7, C.byref(association), C.sizeof(association)), "Associate completion port")
        limits = EXTENDED_LIMIT()
        limits.BasicLimitInformation.LimitFlags = 0x2000 | 0x200 | 0x100 | 0x8 | 0x4
        limits.BasicLimitInformation.ActiveProcessLimit = max_processes
        limits.BasicLimitInformation.PerJobUserTimeLimit = int(startup_cpu_seconds * 10_000_000)
        limits.ProcessMemoryLimit = limits.JobMemoryLimit = memory_bytes
        check(K.SetInformationJobObject(job, 9, C.byref(limits), C.sizeof(limits)), "Job limits")
        exe = str(active_runtime / runtime.name)
        cmdline = C.create_unicode_buffer(subprocess.list2cmdline([exe, "-I", "-B", str(bootstrap), str(run_dir / target.name), *args[1:]]))
        _admit(memory_bytes)
        _check_cancel(cancel)
        check(K.CreateProcessW(exe, cmdline, None, None, bool(handles), 0x80000 | 0x400 | 0x4 | 0x8000000,
                              envbuf, str(run_dir), C.byref(startup), C.byref(process)), "Create AppContainer")
        check(K.AssignProcessToJobObject(job, process.hProcess), "Assign suspended process to Job")
        token = HANDLE()
        check(A.OpenProcessToken(process.hProcess, 8, C.byref(token)), "Open child token")
        try:
            isolated, length = DWORD(), DWORD()
            check(A.GetTokenInformation(token, 29, C.byref(isolated), 4, C.byref(length)), "TokenIsAppContainer")
            if isolated.value != 1:
                raise RuntimeError("Created process lacks AppContainer token")
        finally:
            close(token)
        started = time.monotonic()
        if K.ResumeThread(process.hThread) == 0xffffffff:
            raise C.WinError(C.get_last_error())
        while True:
            # Drain notifications before observing process exit: a payload may
            # catch a limit error and exit immediately after the rejected call.
            while True:
                message, key, overlap = DWORD(), SIZE(), PTR()
                if not K.GetQueuedCompletionStatus(port, C.byref(message), C.byref(key), C.byref(overlap), 0):
                    if C.get_last_error() != 258:
                        raise C.WinError(C.get_last_error())
                    break
                if message.value in (9, 10):
                    reason = "memory_limit"
                elif message.value == 3:
                    reason = "process_count_limit"
                elif message.value in (1, 2):
                    reason = "startup_cpu_time_limit" if startup_marker is not None and ready_at is None else "cpu_time_limit"
            if reason:
                check(K.TerminateJobObject(job, 0xdead), "Terminate breached Job")
                break
            accounting = ACCOUNTING()
            check(K.QueryInformationJobObject(job, 1, C.byref(accounting), C.sizeof(accounting), None), "Job accounting")
            now = time.monotonic()
            if startup_marker is not None and ready_at is None and now - started < startup_seconds and accounting.TotalUserTime + accounting.TotalKernelTime < startup_cpu_seconds * 10_000_000:
                marker = run_dir / startup_marker
                if marker.exists():
                    # The trusted worker atomically publishes this before any
                    # model code executes. Only the first publication counts.
                    try:
                        valid_marker = marker.stat().st_size <= 256 and json.loads(marker.read_text(encoding="utf-8")) == {"phase": "ready"}
                    except (OSError, ValueError):
                        valid_marker = False
                    if valid_marker:
                        ready_at = now
                        code_cpu_baseline = accounting.TotalUserTime + accounting.TotalKernelTime
                        # Windows adds the Job's current user time itself, so
                        # supplying only the additional code budget establishes
                        # the required cumulative deadline without double count.
                        limits.BasicLimitInformation.PerJobUserTimeLimit = int(cpu_seconds * 10_000_000)
                        check(K.SetInformationJobObject(job, 9, C.byref(limits), C.sizeof(limits)), "Code-phase Job CPU limit")
                        # The worker waits here before executing model code, so
                        # that code cannot delete ready before the host sees it.
                        acknowledgement = run_dir / "runtime-start.part"
                        acknowledgement.write_text('{"phase":"start"}', encoding="utf-8")
                        acknowledgement.replace(run_dir / "runtime-start.json")
            in_startup = startup_marker is not None and ready_at is None
            if cancel.is_set():
                reason = "cancelled"
            elif now - (started if in_startup or ready_at is None else ready_at) >= (startup_seconds if in_startup else wall_seconds):
                reason = "startup_wall_time_limit" if in_startup else "wall_time_limit"
            elif accounting.TotalUserTime + accounting.TotalKernelTime - code_cpu_baseline >= (startup_cpu_seconds if in_startup else cpu_seconds) * 10_000_000:
                reason = "startup_cpu_time_limit" if in_startup else "cpu_time_limit"
            else:
                try:
                    _files(profile, exclude=active_runtime, ceiling=baseline + budget)
                except ValueError:
                    reason = "output_limit"
            if reason:
                check(K.TerminateJobObject(job, 0xdead), "Terminate supervised Job")
                break
            if K.WaitForSingleObject(process.hProcess, 0) == 0:
                break
            K.WaitForSingleObject(process.hProcess, 10)
        if K.WaitForSingleObject(process.hProcess, 5000) != 0:
            raise RuntimeError("Terminated sandbox did not exit")
        finished = time.monotonic()
        code = DWORD()
        check(K.GetExitCodeProcess(process.hProcess, C.byref(code)), "GetExitCodeProcess")
        returncode = code.value
        # Payload completion also ends any helper it left in the Job. Wait for
        # the entire group before collecting files or deleting its profile.
        check(K.TerminateJobObject(job, 0xbeef), "End remaining Job helpers")
        deadline = time.monotonic() + 5
        while True:
            accounting = ACCOUNTING()
            check(K.QueryInformationJobObject(job, 1, C.byref(accounting), C.sizeof(accounting), None), "Final Job accounting")
            if accounting.ActiveProcesses == 0:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("Sandbox process group did not exit")
            time.sleep(.01)
        measured = EXTENDED_LIMIT()
        check(K.QueryInformationJobObject(job, 9, C.byref(measured), C.sizeof(measured), None), "Peak Job memory")
        peak = measured.PeakJobMemoryUsed
        if returncode and reason is None:
            reason = "process_error"
        try:
            output = _files(profile, exclude=active_runtime, ceiling=baseline + budget)
        except ValueError:
            reason = "output_limit"
            output = {}
        copied = 0
        for path, size in output.items():
            # Return only immediate regular run files; do not copy the runtime,
            # profile registry or nested payload-created objects to the engine.
            if path.parent != run_dir or path.name == bootstrap.name:
                continue
            if path.name in {p.name for p in input_files}:
                continue
            copied += size
            if copied > budget:
                reason = "output_limit"
                break
            destination = workdir / path.name
            if destination.exists():
                raise ValueError("sandbox output collides with a staged file")
            shutil.copyfile(path, destination)
        for name in ("stdout.txt", "stderr.txt"):
            if not (workdir / name).exists():
                (workdir / name).write_text("", encoding="utf-8")
    except _SetupCancelled:
        reason = "cancelled"
    finally:
        # A suspended setup failure is also killed; no untrusted process survives
        # an exception, cancellation, or the host closing the private Job.
        if process.hProcess:
            if job:
                K.TerminateJobObject(job, 0xbeef)
            K.TerminateProcess(process.hProcess, 0xbeef)
            K.WaitForSingleObject(process.hProcess, 5000)
        if process.hThread:
            close(process.hThread)
        if process.hProcess:
            close(process.hProcess)
        if job:
            close(job)
        if port:
            close(port)
        if attributes:
            K.DeleteProcThreadAttributeList(attributes)
        for source in input_sources:
            source.close()
        if cached_runtime is not None:
            _release_runtime(cached_runtime, package_sid)
        A.FreeSid(sid)
        hr = U.DeleteAppContainerProfile(identity)
        if hr < 0:
            raise OSError(f"DeleteAppContainerProfile HRESULT {hr & 0xffffffff:#x}")
    result = {"returncode": returncode, "elapsed_ms": int(((finished or time.monotonic()) - started) * 1000),
              "peak_memory_bytes": peak, "termination_reason": reason}
    if startup_marker is not None:
        result["startup_elapsed_ms"] = int(((ready_at or finished or time.monotonic()) - started) * 1000)
        result["code_elapsed_ms"] = int(((finished or time.monotonic()) - ready_at) * 1000) if ready_at is not None else 0
    return result

