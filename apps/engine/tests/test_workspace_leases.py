"""Regression tests for bounded workspace eviction and lease release ordering."""

from __future__ import annotations

import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rubik_engine.knowledge.versions import WorkspaceCache, _Entry
from rubik_engine.knowledge.user_rules import UserRules
from rubik_engine.knowledge.meta import KnowledgeMeta
from rubik_engine.storage.db import Database
from rubik_engine.catalog.service import CatalogService


class _Workspace:
    def __init__(self, lock: threading.RLock) -> None:
        self._lock = lock
        self.released = False
        self.release_saw_unlocked = False

    def release(self) -> None:
        acquired = self._lock.acquire(blocking=False)
        self.release_saw_unlocked = acquired
        if acquired:
            self._lock.release()
        self.released = True


class WorkspaceLeaseTests(unittest.TestCase):
    def test_drop_releases_after_cache_lock(self) -> None:
        with TemporaryDirectory() as directory:
            cache = WorkspaceCache(Path(directory), capacity=1, budget_bytes=1)
            workspace = _Workspace(cache._lock)
            cache._items[('source', 1)] = _Entry(workspace, object(), 0.0, 10)
            cache.drop('source')
            self.assertTrue(workspace.released)
            self.assertTrue(workspace.release_saw_unlocked)

    def test_capacity_eviction_does_not_release_under_lock(self) -> None:
        with TemporaryDirectory() as directory:
            cache = WorkspaceCache(Path(directory), capacity=1, budget_bytes=100)
            first = _Workspace(cache._lock)
            second = _Workspace(cache._lock)
            cache._items[('first', 1)] = _Entry(first, object(), 0.0, 10)
            cache._items[('second', 1)] = _Entry(second, object(), 1.0, 10)
            with cache._lock:
                released = cache._evict_locked(protect=('second', 1))
            cache._release(released)
            self.assertTrue(first.released)
            self.assertTrue(first.release_saw_unlocked)
            self.assertFalse(second.released)

    def test_user_rules_active_scope_releases_lease_on_exception(self) -> None:
        class Workspace:
            def __init__(self) -> None:
                self.entities = object()

        class Workspaces:
            def __init__(self) -> None:
                self.calls = []
                self.releases = []
                self.workspace = Workspace()

            def open(self, source_id, version, *, expected_dimension, lease=False):
                self.calls.append((source_id, version, lease))
                return self.workspace, KnowledgeMeta("source", version, "now", "sqlite", "e", "model", 1, 0)

            def release(self, source_id, version):
                self.releases.append((source_id, version))

        class Catalog:
            settings = None

            @staticmethod
            def get_source(source_id):
                return {"id": source_id, "name": "S", "active_version": 3}

            @staticmethod
            def source_spec(source_id):
                return type("Spec", (), {"kind": "sqlite"})()

        workspaces = Workspaces()
        rules = UserRules(Catalog(), workspaces, object())
        with rules.lease_scope():
            rules._active("source")
        self.assertEqual(workspaces.calls, [("source", 3, True)])
        self.assertEqual(workspaces.releases, [("source", 3)])

    def test_project_purge_removes_source_run_job_and_diagnostics(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            db = Database(root / "engine.db")
            try:
                with db.tx() as cursor:
                    cursor.execute("INSERT INTO projects(id,name,created_at) VALUES('project','P','now')")
                    cursor.execute("INSERT INTO sources(id,project_id,name,kind,conn_enc,options_json,status,created_at,updated_at) VALUES('source','project','S','sqlite','x','{}','ready','now','now')")
                    cursor.execute("INSERT INTO runs(id,project_id,scope_json,chat_model_id,question,history_json,status,created_at) VALUES('run','project','{\"source_ids\":[\"source\"]}','model','q','[]','done','now')")
                    cursor.execute("INSERT INTO jobs(id,kind,target_id,status,created_at) VALUES('job','source_build','source','done','now')")
                    cursor.execute("INSERT INTO model_diagnostics(run_id,step,retry,created_at,record_json) VALUES('run',1,0,'now','{}')")
                    cursor.execute("INSERT INTO job_events(job_id,seq,at,level,phase,message) VALUES('job',1,'now','info','done','ok')")
                service = CatalogService.__new__(CatalogService)
                service.db = db
                service.settings = type("Settings", (), {"knowledge_dir": root / "knowledge", "data_dir": root})()
                service.workspaces = type("Workspaces", (), {"drop": lambda *_: None})()
                service.knowledge_state = type("Knowledge", (), {"forget": lambda *_: None})()
                result = service.purge_project("project")
                self.assertEqual(result["deleted_sources"], 1)
                self.assertEqual(db.one("SELECT count(*) AS n FROM projects")["n"], 0)
                self.assertEqual(db.one("SELECT count(*) AS n FROM sources")["n"], 0)
                self.assertEqual(db.one("SELECT count(*) AS n FROM runs")["n"], 0)
                self.assertEqual(db.one("SELECT count(*) AS n FROM jobs")["n"], 0)
                self.assertEqual(db.one("SELECT count(*) AS n FROM model_diagnostics")["n"], 0)
            finally:
                db.close()


if __name__ == '__main__':
    unittest.main()
