"""Source statement admission shared by table workers and the p334 load gate.

Start at two statements, add one after three normal probe intervals and stable
own-statement latency, halve on probe busy, and leave critical waiting to p334.
Own latency gates growth when a live load probe exists. Without that probe it
also signals load: halve and wait one observed slow-window median duration. The
1.5 latency tolerance compares consecutive three-sample own-latency windows,
advancing the reference only after comparison so steady longer work can recover
while continuing increases still block growth. Probe recovery uses p334's
existing busy line. A three-observation window and 64MiB memory reservation are
local scheduling heuristics, not measured source capacity. No fixed source/CPU
cap is imposed: memory, MySQL free connections and an optional manual cap bound
admission. Decreasing a limit never cancels existing work.
"""
from __future__ import annotations

import os

from sqlalchemy.exc import TimeoutError as PoolTimeout

STATEMENT_MEMORY_BYTES = 64 * 1024 * 1024
STABLE_OBSERVATIONS = 3
LATENCY_TOLERANCE = 1.5


def memory_ceiling(available_bytes=None, *, per_statement_bytes=STATEMENT_MEMORY_BYTES):
    """Environmental ceiling, using available physical RAM (not CPU count)."""
    if per_statement_bytes < 1:
        raise ValueError("per_statement_bytes must be positive")
    if available_bytes is None:
        try:
            if os.name == "nt":
                import ctypes
                class MemoryStatus(ctypes.Structure):
                    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                        (name, ctypes.c_ulonglong) for name in
                        ("total_physical", "available_physical", "total_page", "available_page",
                         "total_virtual", "available_virtual", "extended")]
                status = MemoryStatus()
                status.length = ctypes.sizeof(status)
                if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                    raise OSError("available memory unavailable")
                available_bytes = status.available_physical
            else:
                available_bytes = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, OSError, ValueError):
            return 1
    return max(1, int(available_bytes) // per_statement_bytes)


def es_rejected(error):
    """Only explicit rejection is safe to retry; a timeout may still be running."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        status = getattr(error, "status", None) or getattr(error, "status_code", None)
        kinds = getattr(error, "kinds", None)
        nested_rejection = callable(kinds) and "es_rejected_execution_exception" in kinds()
        if status == 429 or nested_rejection or "es_rejected_execution_exception" in {
            str(getattr(error, "type", "")).lower(), str(getattr(error, "root_cause_type", "")).lower()
        } or "es_rejected_execution_exception" in str(error).lower():
            return True
        error = getattr(error, "orig", None) or error.__cause__ or error.__context__
    return False


def congested(error):
    """Recognize congestion without treating syntax/permission errors as load."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if es_rejected(error) or isinstance(error, (TimeoutError, PoolTimeout)):
            return True
        state = getattr(error, "sqlstate", None) or getattr(error, "pgcode", None)
        if state in {"53300", "53400", "57014", "55P03", "HYT00", "HYT01"}:
            return True
        args = getattr(error, "args", ())
        code = args[0] if args else None
        if isinstance(code, int) and code in {1040, 1203, 1205, 1226, 3024}:
            return True
        if getattr(code, "code", None) in {18, 20, 1013}:
            return True
        error = getattr(error, "orig", None) or error.__cause__ or error.__context__
    return False


def timed_out(error):
    """A statement that ran out of time: retrying the same scan would time out again.

    Unlike :func:`congested`, pool waits and connection limits do not count, and
    neither does a failed connection attempt (a source that is briefly down is
    not a table whose queries are too expensive).
    """
    chain = []
    while error is not None and all(error is not seen for seen in chain):
        chain.append(error)
        error = getattr(error, "orig", None) or error.__cause__ or error.__context__
    if any(type(error).__name__ in {"ConnectError", "StepFailure"} for error in chain):
        return False
    for error in chain:
        if isinstance(error, TimeoutError):
            return True
        state = getattr(error, "sqlstate", None) or getattr(error, "pgcode", None)
        if state in {"57014", "HYT00", "HYT01"}:
            return True
        args = getattr(error, "args", ())
        code = args[0] if args else None
        if (isinstance(code, int) and code == 3024) or getattr(code, "code", None) == 1013:
            return True
        text = str(error).casefold()
        if any(marker in text for marker in ("timed out", "timeout", "time limit", "超时")):
            return True
    return False



from .adaptive_source import DatabaseConcurrency  # noqa: E402
