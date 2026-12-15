"""Process-safe sidecar pointer guards and disk-generation usage leases."""
from contextlib import contextmanager
import json
from pathlib import Path
import re
import shutil
import threading
import uuid
import weakref

from filelock import FileLock, Timeout

_LOCKS = weakref.WeakValueDictionary()
_LOCKS_LOCK = threading.Lock()


@contextmanager
def disk_guard(root, filename=".generations.lock"):
    root.mkdir(parents=True, exist_ok=True)
    key = str(root.resolve() / filename)
    with _LOCKS_LOCK:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = FileLock(root / filename)
            _LOCKS[key] = lock
    with lock:
        yield


def claim_generation(root, generation):
    """Call under disk_guard; retain the returned lock until all handles close."""
    # A builder may open the generation while another worker later closes it.
    lease = FileLock(root / (".lease-" + generation + "-" + uuid.uuid4().hex + ".lock"), thread_local=False)
    lease.acquire()
    return lease


def collect_generations(root):
    """Delete owned, unpublished directories only after all process leases end.

    Pointer opening/publication and claims use disk_guard. Exporters hold claims
    on both temporary and finalized directories until publication. Windows also
    refuses deletion if an external caller still holds an exported mmap handle;
    that directory is retried on the next lifecycle operation.
    """
    with disk_guard(root):
        try:
            pointer = json.loads((root / "ready.json").read_text(encoding="utf-8"))
            keep = {value for value in pointer.values() if isinstance(value, str)}
        except FileNotFoundError:
            keep = set()
        except (OSError, ValueError, TypeError, AttributeError):
            return
        # Release files for dead/crashed owners even when their generation is
        # still current, so repeated opens cannot accumulate marker files.
        for marker in root.glob(".lease-*.lock"):
            lock = FileLock(marker)
            try:
                lock.acquire(timeout=0)
            except Timeout:
                continue
            lock.release()
            marker.unlink(missing_ok=True)
        for directory in root.iterdir():
            if not directory.is_dir() or not re.fullmatch(r"(?:\.building-)?(?:rules|examples|generation)-[0-9a-f]{32}", directory.name) or directory.name in keep:
                continue
            claims = []
            try:
                for marker in root.glob(".lease-" + directory.name + "-*.lock"):
                    lock = FileLock(marker)
                    lock.acquire(timeout=0)
                    claims.append(lock)
                shutil.rmtree(directory)
            except (Timeout, OSError):
                pass
            finally:
                for lock in reversed(claims):
                    lock.release()
                    Path(lock.lock_file).unlink(missing_ok=True)
