"""Focused shared-session restart and deletion safety checks."""

from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rubik import Bridge, SessionState, bind_services


class _Db:
    def __init__(self):
        self.calls = []

    @contextmanager
    def tx(self):
        yield self

    def execute(self, sql, params=()):
        self.calls.append((sql, params))
        return 1


class _Models:
    def __init__(self):
        self.db = _Db()
        self.chat = [SimpleNamespace(id="relay", base_url="http://127.0.0.1:30123/relay/x")]

    def list_chat(self):
        return self.chat

    def list_embeddings(self):
        return []


class _Services:
    def __init__(self):
        self.models = _Models()
        self.jobs = SimpleNamespace(list=lambda limit=-1: [], pause=lambda job_id: None)


def _bare_bridge(root, sessions):
    bridge = Bridge.__new__(Bridge)
    bridge.root = Path(root)
    bridge.state = SessionState({"files": {}, "runs": {}, "retired": [],
                                 "sessions": sessions, "delete_retries": []})
    bridge.mutex = threading.RLock()
    bridge.session_locks = __import__("collections").defaultdict(threading.RLock)
    bridge.deleting_sessions = set()
    bridge.rebound = {}
    bridge.pins = {}
    bridge.failed = None
    bridge.closing = threading.Event()
    bridge.started = threading.Event()
    bridge.started.set()
    bridge.url = None
    bridge.http = None
    bridge.persist = lambda: None
    return bridge


class RecoveryTests(unittest.TestCase):
    def test_monitor_survives_delete_under_mutex_contention(self):
        from concurrent.futures import ThreadPoolExecutor
        from weakref import WeakValueDictionary
        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(1) as pool:
            sessions = {"a": {"project_id": "p", "files": {}},
                        "transition": {"deleting": True, "files": {}},
                        "b": {"files": {}}}
            bridge = _bare_bridge(folder, sessions)
            bridge.session_locks = WeakValueDictionary()
            bridge.strict_source_chat_model = True
            bridge.rebound.update(dict.fromkeys(sessions, "model"))
            deleting, release, ready = threading.Event(), threading.Event(), threading.Event()
            row = dict(job="fresh", ready=False, progress_pct=30, starter_done=True)

            def api(path, *args):
                if path.startswith("/projects/"):
                    deleting.set()
                    if not release.wait(6):
                        raise TimeoutError("test purge stalled")
                    return {}
                if path != "/jobs/fresh?tail=0":
                    raise AssertionError(path)
                return {"status": "done"}

            bridge.url = "test"
            bridge.api = api
            bridge.persist = lambda: ready.set() if row["ready"] else None
            bridge.worker = threading.Thread(target=bridge.monitor, daemon=True)
            with bridge.mutex:
                bridge.worker.start()
                deletion = pool.submit(bridge.delete_session, "a")
            try:
                self.assertTrue(deleting.wait(3))
                with bridge.mutex:
                    self.assertIn("a", bridge.deleting_sessions)
                    self.assertNotIn("a", bridge.rebound)
                    sessions["b"]["files"]["new.csv"] = row
                self.assertTrue(ready.wait(4))
                self.assertTrue(row["ready"])
                release.set()
                deletion.result(timeout=3)
                self.assertTrue(bridge.worker.is_alive())
                self.assertNotIn("a", bridge.session_locks)
            finally:
                release.set()
                bridge.closing.set()
                bridge.worker.join(3)


    def test_replacement_waits_for_own_rebind(self):
        row = dict(engine_id="s", replace_job="old")
        b = _bare_bridge(".", {"aa": {"files": {"k": row}}})
        b.strict_source_chat_model = True
        b.state["files"]["legacy"] = {}
        self.assertEqual(len(b._all_file_rows()), 2)
        b.api = lambda *args: []
        b.submit_build = lambda *args: {"job_id": "new"}
        b.replace_builds()
        self.assertIn("replace_job", row)
        b.rebind_session_chat("aa", "model")
        self.assertEqual(row["job"], "new")
        self.assertNotIn("replace_job", row)

    def test_shared_restart_pauses_builds_and_removes_relay_rows(self):
        services = _Services()
        with patch.dict(os.environ, {"RUBIK_SHARED_MODE": "1"}, clear=False):
            bind_services(services, None, {"model": "embed", "base_url": "new"})
        sql = [call[0] for call in services.models.db.calls]
        self.assertTrue(any("UPDATE jobs" in value and "source_build" in value for value in sql))
        self.assertTrue(any("DELETE FROM chat_models" in value for value in sql))

    def test_same_session_rebind_is_serialized(self):
        with tempfile.TemporaryDirectory() as folder:
            bridge = _bare_bridge(folder, {
                "a": {"files": {"one": {"engine_id": "source-a"}}, "runs": {},
                      "run_sources": {}, "retired": []},
            })
            active = 0
            maximum = 0
            lock = threading.Lock()

            def api(*args, **kwargs):
                nonlocal active, maximum
                with lock:
                    active += 1
                    maximum = max(maximum, active)
                time.sleep(.05)
                with lock:
                    active -= 1
                return {}

            bridge.api = api
            t1 = threading.Thread(target=bridge.rebind_session_chat, args=("a", "model-a"))
            t2 = threading.Thread(target=bridge.rebind_session_chat, args=("a", "model-a"))
            t1.start()
            t2.start()
            t1.join(3)
            t2.join(3)
            self.assertEqual(maximum, 1)

    def test_different_sessions_do_not_share_overlay(self):
        with tempfile.TemporaryDirectory() as folder:
            bridge = _bare_bridge(folder, {
                "a": {"files": {}, "runs": {}, "run_sources": {}, "retired": []},
                "b": {"files": {}, "runs": {}, "run_sources": {}, "retired": []},
            })
            entered = []
            gate = threading.Barrier(2)

            def worker(sid):
                with bridge.session_scope(sid):
                    bridge.state["files"][sid] = {"source": sid}
                    entered.append(sid)
                    gate.wait(3)

            threads = [threading.Thread(target=worker, args=(sid,)) for sid in ("a", "b")]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(3)
            self.assertCountEqual(entered, ["a", "b"])
            self.assertEqual(bridge.state["sessions"]["a"]["files"].keys(), {"a"})
            self.assertEqual(bridge.state["sessions"]["b"]["files"].keys(), {"b"})

    def test_delete_rejects_database_escape_before_removing_session(self):
        with tempfile.TemporaryDirectory() as folder:
            bridge = _bare_bridge(folder, {
                "a": {"project_id": None, "files": {
                    "bad": {"db": "../outside.sqlite"}
                }, "runs": {}, "retired": []},
            })
            with self.assertRaises(ValueError):
                bridge.delete_session("a")
            self.assertIn("a", bridge.state["sessions"])

    def test_locked_database_is_queued_for_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            db = root / "session.sqlite"
            db.touch()
            bridge = _bare_bridge(folder, {
                "a": {"project_id": None, "files": {
                    "file": {"db": db.name}
                }, "runs": {}, "retired": []},
            })
            with patch.object(Path, "unlink", side_effect=PermissionError):
                result = bridge.delete_session("a")
            self.assertTrue(result["deferred_deletes"])
            self.assertIn(str(db), bridge.state["delete_retries"])
            self.assertNotIn("a", bridge.state["sessions"])

    def test_port_change_does_not_resume_unrebound_source_build(self):
        with tempfile.TemporaryDirectory() as folder:
            bridge = _bare_bridge(folder, {})
            bridge.strict_source_chat_model = True
            bridge.relay = None
            calls = []
            entries = [[{"id": "embed", "model": "m", "base_url": "old",
                          "is_active": True}],
                       [{"id": "embed", "model": "m", "base_url": "new",
                          "is_active": True}]]

            def api(path, data=None, method=None):
                calls.append((path, data, method))
                if path == "/embeddings":
                    return entries.pop(0)
                if path == "/jobs?limit=-1":
                    return [{"id": "build", "kind": "source_build", "status": "paused",
                             "target_id": "source-a"}]
                if path == "/embeddings/embed":
                    return {}
                raise AssertionError(path)

            bridge.api = api
            bridge.activate("m", "new", 2)
            self.assertFalse(any(path == "/jobs/build/resume" for path, _, _ in calls))


if __name__ == "__main__":
    unittest.main()
