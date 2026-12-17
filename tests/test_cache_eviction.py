"""Exercise cache locking with a deliberately slow workspace destructor."""
from pathlib import Path
import sys
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apps/engine/src"))
from rubik_engine.knowledge.versions import WorkspaceCache, _Entry


class SlowWorkspace:
    def __init__(self):
        self.entered = threading.Event()
        self.finish = threading.Event()

    def release(self):
        self.entered.set()
        self.finish.wait(5)


class CacheConcurrency(unittest.TestCase):
    def test_drop_and_eviction_allow_parallel_cache_access(self):
        for action in ("drop", "eviction"):
            with self.subTest(action=action):
                cache = WorkspaceCache(Path.cwd(), capacity=1, budget_bytes=1024)
                victim = SlowWorkspace()
                cache._items["a", 1] = _Entry(victim, None, time.monotonic(), 1)
                cache._items["b", 1] = _Entry(None, None, time.monotonic(), 1)

                def evict():
                    if action == "drop":
                        cache.drop("a")
                    else:
                        with cache.pin_source("b"):
                            pass

                worker = threading.Thread(target=evict)
                worker.start()
                try:
                    self.assertTrue(victim.entered.wait(2))
                    self.assertTrue(cache._lock.acquire(timeout=1))
                    try:
                        self.assertEqual(list(cache._items), [("b", 1)])
                    finally:
                        cache._lock.release()
                finally:
                    victim.finish.set()
                    worker.join(5)
                self.assertFalse(worker.is_alive())

    def test_retire_pinned_workspace(self):
        cache = WorkspaceCache(Path.cwd(), capacity=1, budget_bytes=1024)
        victim = SlowWorkspace()
        victim.finish.set()
        cache._items["a", 1] = _Entry(victim, None, time.monotonic(), 1)
        with cache.pin_source("a"):
            cache.drop("a")
            self.assertFalse(victim.entered.is_set())
        self.assertTrue(victim.entered.is_set())
        self.assertFalse(cache._items)
