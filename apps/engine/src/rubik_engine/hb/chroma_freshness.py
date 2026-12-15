"""Refresh shared native Chroma readers after another process commits a write.

Resident engine matrices remain independent. Only native collection operations
take the existing HB context lock and this directory's group lock. No refresh
acquires the workspace lifecycle lock, whose callers already precede context.
"""
from contextlib import contextmanager, nullcontext
from pathlib import Path
import threading
import weakref

from .persisted_generation import read_generations

_GROUPS = weakref.WeakValueDictionary()
_GROUPS_LOCK = threading.Lock()
_OPERATIONS = {"get", "query", "upsert", "add", "update", "delete", "modify", "count", "peek"}
_READ_OPERATIONS = {"get", "query", "count", "peek"}


def _missing_id_reader_failure(error):
    """Match only the observed typed Chroma reader failure, including HB wrapping."""
    from chromadb.errors import InternalError

    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if (isinstance(error, InternalError) and
                str(error) == "Error executing plan: Internal error: Error finding id"):
            return True
        error = error.__cause__ or error.__context__
    return False


def _token(directory):
    generations = read_generations(directory)
    return tuple(sorted(generations.items()))


class _Group:
    def __init__(self, directory):
        self.directory = directory
        self.lock = threading.RLock()
        self.facades = weakref.WeakSet()
        self.observed = None
        self.local = threading.local()

    def refresh(self, *, force=False):
        if getattr(self.local, "writing", 0):
            return
        token = _token(self.directory)
        self.refresh_token(token, force=force)

    def refresh_token(self, token, *, force=False):
        """Use a snapshot already protected by the generation writer lock."""
        if self.observed is None:
            self.observed = token
            if not force:
                return
        if force or token != self.observed:
            from .chroma_persist import reset_chroma_system

            reset_chroma_system(self.directory / "chroma_db")
            # All native operations in this directory are excluded. Rebind
            # every facade before allowing any retained collection proxy back.
            for facade in tuple(self.facades):
                backend = facade.vec_backend()
                backend._refresh_workspace()
                if getattr(backend, "client", None) is None:
                    raise RuntimeError("Chroma reconnect failed after a persisted knowledge write")
            self.observed = token


def _group(directory):
    directory = Path(directory).resolve()
    with _GROUPS_LOCK:
        group = _GROUPS.get(directory)
        if group is None:
            group = _Group(directory)
            _GROUPS[directory] = group
        return group


@contextmanager
def native_path(directory, context):
    group = _group(directory)
    with context._lock, group.lock:
        group.refresh()
        yield group


@contextmanager
def native_operation(workspace):
    group = getattr(workspace, "_native_chroma_group", None)
    context = getattr(getattr(workspace, "_ws", None), "context", None)
    lock = getattr(context, "_lock", None)
    with lock if lock is not None else nullcontext():
        if group is None:
            yield None
        else:
            with group.lock:
                group.refresh()
                yield group


@contextmanager
def native_write(workspace):
    # Acquire these before writing_generation. A pending local writer must
    # never hold the generation file lock while waiting for a native reader.
    with native_operation(workspace) as group:
        commit = _NativeCommit(group)
        if group is not None:
            group.local.writing = getattr(group.local, "writing", 0) + 1
        try:
            yield commit
        finally:
            if group is not None:
                group.local.writing -= 1
                if not group.local.writing and commit.token is not None:
                    group.observed = commit.token


class _NativeCommit:
    def __init__(self, group):
        self.group, self.token = group, None

    @staticmethod
    def snapshot(state):
        return tuple(sorted((key, value) for key, value in state.items() if not key.startswith("_")))

    def before(self, state):
        if self.group is not None and self.group.local.writing == 1:
            self.group.refresh_token(self.snapshot(state))

    def committed(self, state):
        self.token = self.snapshot(state)


class _Collection:
    def __init__(self, workspace, factory, entity_id):
        self.workspace, self.factory, self.entity_id = workspace, factory, entity_id
        self._client = None
        self._handle = None

    def _current(self):
        # Called under native_operation: refresh has rebound every facade's
        # client before we compare identities or use a native handle. Cache
        # only the guarded collection handle, never query results.
        client = self.workspace.vec_backend().client
        if self._handle is None or self._client is not client:
            handle = self.factory(self.entity_id)
            self._handle, self._client = handle, client
        return self._handle

    def __getattr__(self, name):
        def call(*args, **kwargs):
            with native_operation(self.workspace) as group:
                try:
                    return getattr(self._current(), name)(*args, **kwargs)
                except Exception as error:
                    if (name not in _READ_OPERATIONS or group is None or
                            getattr(group.local, "writing", 0) or not _missing_id_reader_failure(error)):
                        raise
                    # The failed native operation has returned. Context/group
                    # locks exclude other native calls while all same-directory
                    # clients renew; the original guarded factory then resolves
                    # the replacement handle. A second failure propagates.
                    group.refresh(force=True)
                    return getattr(self._current(), name)(*args, **kwargs)
        if name in _OPERATIONS:
            return call
        with native_operation(self.workspace):
            value = getattr(self._current(), name)
            return call if callable(value) else value


def bind_native_freshness(workspace):
    backend = workspace.vec_backend()
    if getattr(backend, "identifier", None) != "chroma":
        return
    with native_path(workspace.directory, workspace._ws.context) as group:
        factory = backend._collection
        backend._collection = lambda entity_id: _Collection(workspace, factory, entity_id)
        workspace._native_chroma_group = group
        group.facades.add(workspace)


def unbind_native_freshness(workspace):
    group = getattr(workspace, "_native_chroma_group", None)
    if group is not None:
        group.facades.discard(workspace)


def reconnect_native_freshness(workspace):
    with native_operation(workspace) as group:
        if group is not None:
            group.refresh(force=True)
