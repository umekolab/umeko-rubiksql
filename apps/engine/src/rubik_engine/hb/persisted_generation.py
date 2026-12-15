"""Persist source-write epochs shared by facades and processes, without scanning data."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import threading
import uuid

from filelock import FileLock

if os.name == "nt":
    import ctypes
    from ctypes import wintypes
    import msvcrt

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _create_file = _kernel32.CreateFileW
    _create_file.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                            wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    _create_file.restype = wintypes.HANDLE
    _close_handle = _kernel32.CloseHandle
    _close_handle.argtypes = (wintypes.HANDLE,)
    _close_handle.restype = wintypes.BOOL
    _replace_file = _kernel32.ReplaceFileW
    _replace_file.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
                             wintypes.DWORD, wintypes.LPVOID, wintypes.LPVOID)
    _replace_file.restype = wintypes.BOOL

FILE = "engine_generations.json"
_writers = threading.local()
ALIASES = {name: key for key, names in {
    "tables": ("Table", "TableEntity", "table", "tables"),
    "columns": ("Column", "ColumnEntity", "column", "columns"),
    "enums": ("EnumValue", "EnumValueEntity", "enum_value", "enums"),
    "rules": ("Rule", "RuleEntity", "rule", "rules"),
    "examples": ("Example", "ExampleEntity", "example", "examples"),
    "synonyms": ("Synonym", "SynonymEntity", "synonym", "synonyms"),
    "column_profiles": ("ColumnProfileVector", "ColumnProfileVectorEntity", "column_profile_vector", "column_profiles"),
    "database": ("Database", "DatabaseEntity", "database"),
}.items() for name in names}
DEPENDENCIES = {"rules": ("rules",), "descriptions": ("rules", "tables", "columns"),
                "names": ("tables", "columns"), "catalog": ("tables", "columns", "database"),
                "enums": ("enums", "columns"), "values": ("tables", "columns", "enums")}


def _read_text(path):
    if os.name != "nt":
        return path.read_text(encoding="utf-8")
    # The reader owns an immutable snapshot of this replaced file. CRT text
    # opens omit FILE_SHARE_DELETE and can otherwise block a concurrent rename.
    handle = _create_file(str(path), 0x80000000, 0x1 | 0x2 | 0x4, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        _close_handle(handle)
        raise
    try:
        stream = os.fdopen(descriptor, "r", encoding="utf-8")
    except BaseException:
        os.close(descriptor)
        raise
    with stream as source:
        return source.read()


def entity_name(entity):
    return ALIASES.get(entity if isinstance(entity, str) else getattr(entity, "__name__", ""))


def _read(directory):
    try:
        value = json.loads(_read_text(Path(directory) / FILE))
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict):
        raise ValueError("invalid knowledge source generations")
    return value


def _write(directory, state):
    directory = Path(directory)
    temporary = directory / (".engine-generations-" + uuid.uuid4().hex + ".json")
    try:
        temporary.write_text(json.dumps(state, separators=(",", ":")), encoding="utf-8")
        target = directory / FILE
        if os.name == "nt" and target.exists():
            # ReplaceFile preserves existing readers' snapshots. Our Windows
            # reader-open regression rejects os.replace even with delete sharing.
            if not _replace_file(str(target), str(temporary), None, 0, None, None):
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def read_generations(directory):
    """Return a completed write snapshot; a concurrent writer finishes before reuse."""
    state = _read(directory)
    active = getattr(_writers, "active", {})
    if state.get("_writing") and str(Path(directory).resolve()) not in active:
        with FileLock(str(Path(directory) / ".engine-generations.lock")):
            state = _read(directory)
    return {key: value for key, value in state.items() if not key.startswith("_")}


def generation_token(directory, dependencies):
    state = read_generations(directory)
    return tuple(state.get(name) for name in dependencies)


@contextmanager
def writing_generation(directory, entity, *, observer=None):
    """Cover the native mutation; publish a new epoch even after a partial failure.

    Release this lock before invalidating resident managers. Readers may need
    those managers while holding their own metadata lock.
    """
    name = entity_name(entity)
    if name is None or directory is None:
        yield
        return
    directory = Path(directory)
    if not directory.is_dir():
        yield
        return
    active = getattr(_writers, "active", None)
    if active is None:
        active = _writers.active = {}
    key = str(directory.resolve())
    if key in active:
        state = active[key]
        state[name] = uuid.uuid4().hex
        _write(directory, state)
        try:
            yield
        finally:
            state[name] = uuid.uuid4().hex
            _write(directory, state)
            if observer is not None:
                observer.committed(state)
        return
    with FileLock(str(directory / ".engine-generations.lock")):
        state = _read(directory)
        if observer is not None:
            # The native locks already precede this lock. Refresh against the
            # last completed snapshot before mutating, closing the interval
            # between native_write's initial refresh and acquiring this lock.
            observer.before(state)
        state[name] = uuid.uuid4().hex
        state["_writing"] = True
        _write(directory, state)
        active[key] = state
        try:
            yield
        finally:
            state[name] = uuid.uuid4().hex
            state.pop("_writing", None)
            try:
                _write(directory, state)
                if observer is not None:
                    # Capture THIS commit while excluding foreign writers.
                    # Never substitute a later disk read after releasing it.
                    observer.committed(state)
            finally:
                active.pop(key, None)


def bump_generation(directory, entity):
    with writing_generation(directory, entity):
        pass
