"""Regression tests for bounded workspace eviction and lease release ordering."""

from __future__ import annotations

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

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
    def _catalog_reader(self):
        class Spec:
            kind = "sqlite"

        class Workspace:
            entities = SimpleNamespace(Column=object())

        class Workspaces:
            def __init__(self):
                self.opened = []
                self.released = []
                self.workspace = Workspace()

            def open(self, source_id, version, *, expected_dimension, lease=False):
                self.opened.append((source_id, version, lease))
                return self.workspace, KnowledgeMeta(source_id, version, "now", "sqlite", "e", "model", 1, 1)

            def release(self, source_id, version):
                self.released.append((source_id, version))

        service = CatalogService.__new__(CatalogService)
        service.workspaces = Workspaces()
        service._test_tmp = TemporaryDirectory()
        knowledge_root = Path(service._test_tmp.name)
        (knowledge_root / "source" / "v1").mkdir(parents=True)
        (knowledge_root / "source" / "v1" / "meta.json").write_text("{}", encoding="utf-8")
        service.settings = SimpleNamespace(knowledge_dir=knowledge_root)
        service.db = SimpleNamespace(one=lambda *args, **kwargs: {"state": "ready"})
        service.get_source = lambda source_id: {"id": source_id, "active_version": 1, "kind": "sqlite"}
        service.source_spec = lambda source_id: Spec()
        service.source_instance_meta = lambda source_id, spec, meta: meta
        return service

    def test_source_tables_workspace_is_a_releasing_context_manager(self):
        service = self._catalog_reader()
        self.addCleanup(service._test_tmp.cleanup)
        with service._source_tables_workspace("source", 1) as (source, version, workspace, meta):
            self.assertEqual(source["id"], "source")
            self.assertEqual(version, 1)
            self.assertIsNotNone(workspace)
            self.assertEqual(meta.source_id, "source")
            self.assertEqual(service.workspaces.released, [])
        self.assertEqual(service.workspaces.opened, [("source", 1, True)])
        self.assertEqual(service.workspaces.released, [("source", 1)])

    def test_source_tables_workspace_releases_when_pre_open_fails(self):
        service = self._catalog_reader()
        self.addCleanup(service._test_tmp.cleanup)
        service.source_instance_meta = lambda *args: (_ for _ in ()).throw(RuntimeError("metadata"))
        with self.assertRaisesRegex(RuntimeError, "metadata"):
            with service._source_tables_workspace("source", 1):
                pass
        self.assertEqual(service.workspaces.released, [("source", 1)])

    def test_column_description_concurrent_reads_release_each_lease(self):
        service = self._catalog_reader()
        self.addCleanup(service._test_tmp.cleanup)

        def read_rows(*args, **kwargs):
            return [{"desc": "description"}]

        with patch("rubik_engine.hb.projected_rows.source_rows", side_effect=read_rows):
            with ThreadPoolExecutor(max_workers=2) as pool:
                values = list(pool.map(lambda _: service.column_description("source", 1, "table", "column"), range(2)))
        self.assertEqual([value["description"] for value in values], ["description", "description"])
        self.assertEqual(len(service.workspaces.opened), 2)
        self.assertEqual(service.workspaces.released, [("source", 1), ("source", 1)])

    def test_failed_open_does_not_release_concurrent_reader(self):
        service = self._catalog_reader()
        self.addCleanup(service._test_tmp.cleanup)
        with service._source_tables_workspace("source", 1):
            with patch.object(service.workspaces, "open", side_effect=RuntimeError("open failed")):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(service.column_description, "source", 1, "table", "column")
                    with self.assertRaisesRegex(RuntimeError, "open failed"):
                        future.result(timeout=5)
            self.assertEqual(service.workspaces.released, [])
        self.assertEqual(service.workspaces.released, [("source", 1)])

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
