"""Focused source-purge invariants that do not require a model or network."""

from __future__ import annotations

import asyncio
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock

from rubik_engine.catalog.service import CatalogService
from rubik_engine.errors import Conflict
from rubik_engine.runs.service import RunService
from rubik_engine.runs.exports import ExportService
from rubik_engine.storage.db import Database, dumps


class _Rows:
    def __init__(self, scope_by_run=None):
        self.scope_by_run = scope_by_run or {}

    def one(self, sql, args=()):
        if "scope_json" in sql:
            scope = self.scope_by_run.get(args[0])
            return {"scope_json": dumps({"source_ids": scope or []})} if scope is not None else None
        return {"status": "running"}


class SourceCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_auxiliary_hands_off_cursor_while_cancelled(self):
        from unittest.mock import Mock
        service = RunService.__new__(RunService)
        service._lock = threading.Lock()
        service._tasks = {}
        service._cancel = set()
        service._suspended = {}
        service._result_saves = {}
        service.exports = SimpleNamespace(active_source_ids=set)
        source = SimpleNamespace(id="target", cancel_sql=Mock())
        scope = SimpleNamespace(sources=[source])
        drained = asyncio.Event()

        async def save():
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                drained.set()

        async def wording():
            try:
                await asyncio.Event().wait()
            finally:
                service._result_saves["r"] = (None, scope, asyncio.create_task(save()))
                await asyncio.sleep(0)

        service._auxiliary = {"r": (None, scope, asyncio.create_task(wording()))}
        await asyncio.sleep(0)
        await service.cancel_source("target", timeout=2)
        self.assertTrue(drained.is_set())
        self.assertEqual(source.cancel_sql.call_count, 2)

    async def test_force_cancels_only_target_run_and_waits_export(self):
        target = asyncio.create_task(asyncio.sleep(60))
        sibling = asyncio.create_task(asyncio.sleep(60))
        self.addAsyncCleanup(self._cancel, target)
        self.addAsyncCleanup(self._cancel, sibling)
        service = RunService.__new__(RunService)
        service.db = _Rows({"target": ["source-a"], "sibling": ["source-b"]})
        service._tasks = {"target": target, "sibling": sibling}
        service._auxiliary = {}
        service._result_saves = {}
        service._suspended = {}
        service._cancel = set()
        service._active_scopes = {}
        service._lock = threading.Lock()
        service.exports = SimpleNamespace(
            active_source_ids=lambda: set(),
            cancel_run=lambda _rid: None,
            cancel_source=AsyncMock(return_value={"cancelled": 0}),
        )
        service.events = SimpleNamespace(append=lambda *args, **kwargs: None)

        result = await service.cancel_source("source-a", force=True)
        self.assertEqual(result["cancelled_runs"], 1)
        self.assertTrue(target.cancelled())
        self.assertFalse(sibling.cancelled())
        service.exports.cancel_source.assert_awaited_once()

    async def test_non_force_rejects_foreground_without_touching_it(self):
        target = asyncio.create_task(asyncio.sleep(60))
        self.addAsyncCleanup(self._cancel, target)
        service = RunService.__new__(RunService)
        service.db = _Rows({"target": ["source-a"]})
        service._tasks = {"target": target}
        service._auxiliary = {}
        service._result_saves = {}
        service._suspended = {}
        service._cancel = set()
        service._active_scopes = {}
        service._lock = threading.Lock()
        service.exports = SimpleNamespace(active_source_ids=lambda: set())
        with self.assertRaises(Conflict) as caught:
            await service.cancel_source("source-a")
        self.assertEqual(caught.exception.code, "source_in_use")
        self.assertFalse(target.cancelled())

    async def _cancel(self, task):
        if not task.done():
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task


class SourcePurgeHistoryTests(unittest.TestCase):
    def test_purge_does_not_delete_runs_or_export_history(self):
        with TemporaryDirectory() as directory:
            db = Database(Path(directory) / "engine.db")
            db.execute("INSERT INTO projects(id,name,created_at) VALUES ('p','P','now')")
            db.execute("INSERT INTO sources(id,project_id,name,kind,conn_enc,options_json,status,active_version,created_at,updated_at) VALUES ('source-a','p','A','sqlite','{}','{}','ready',1,'now','now')")
            db.execute("INSERT INTO runs(id,project_id,scope_json,chat_model_id,question,history_json,status,created_at) VALUES ('run-a','p',?, 'chat','q','[]','done','now')", (dumps({"source_ids": ["source-a"]}),))
            db.execute("INSERT INTO jobs(id,kind,target_id,status,phase,progress,message,created_at) VALUES ('job-a','source_build','source-a','done','done',100,'','now')")
            service = CatalogService.__new__(CatalogService)
            service.db = db
            service.settings = SimpleNamespace(knowledge_dir=Path(directory) / "knowledge")
            service.workspaces = SimpleNamespace(drop=lambda *args: None)
            service.knowledge_state = SimpleNamespace(forget=lambda *args: None)
            service.uploads = SimpleNamespace(discard=lambda *args: None)
            service._link = {}
            service._link_written_ok = {}
            service._link_lock = threading.Lock()
            service._source_upload_ids = lambda _sid: set()
            service.get_source = lambda _sid: {"id": "source-a", "kind": "sqlite", "active_version": 1, "last_job": None}
            service._row = lambda _sid: {"id": "source-a", "options_json": "{}", "conn_enc": "{}", "kind": "sqlite"}

            result = service.delete_source("source-a", in_use=False, purge=True, force=False)
            self.assertEqual(result["deleted_source_id"], "source-a")
            self.assertIsNotNone(db.one("SELECT id FROM runs WHERE id='run-a'"))
            self.assertIsNone(db.one("SELECT id FROM sources WHERE id='source-a'"))
            self.assertIsNone(db.one("SELECT id FROM jobs WHERE id='job-a'"))
            db.close()

    def test_embedding_rebuild_blocks_before_source_mutation(self):
        with TemporaryDirectory() as directory:
            db = Database(Path(directory) / "engine.db")
            db.execute("INSERT INTO projects(id,name,created_at) VALUES ('p','P','now')")
            db.execute("INSERT INTO sources(id,project_id,name,kind,conn_enc,options_json,status,active_version,created_at,updated_at) VALUES ('source-a','p','A','sqlite','{}','{}','ready',1,'now','now')")
            db.execute("INSERT INTO jobs(id,kind,target_id,status,phase,progress,message,created_at) VALUES ('job-e','embedding_rebuild','embed','running','rebuild',1,'','now')")
            service = CatalogService.__new__(CatalogService)
            service.db = db
            service.get_source = lambda _sid: {"id": "source-a", "kind": "sqlite", "active_version": 1, "last_job": None}
            with self.assertRaises(Conflict) as caught:
                service.delete_source("source-a", in_use=False, purge=True)
            self.assertEqual(caught.exception.code, "source_in_use")
            self.assertIsNotNone(db.one("SELECT id FROM sources WHERE id='source-a'"))
            db.close()


class ExportCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_source_waits_for_export_thread(self):
        with TemporaryDirectory() as directory:
            db = Database(Path(directory) / "engine.db")
            db.execute("INSERT INTO projects(id,name,created_at) VALUES ('p','P','now')")
            db.execute("INSERT INTO runs(id,project_id,scope_json,chat_model_id,question,history_json,status,created_at) VALUES ('run-a','p','{}','chat','q','[]','done','now')")
            db.execute("INSERT INTO result_exports(export_id,run_id,frame_id,source_id,status,created_at,updated_at,expires_at) VALUES ('export-a','run-a','frame-a','source-a','running','now','now','2099')")
            service = ExportService(db, Path(directory) / "exports")
            stopped = threading.Event()
            cancelled = threading.Event()

            def worker():
                cancelled.wait(5)
                stopped.set()

            thread = threading.Thread(target=worker)
            source = SimpleNamespace(id="source-a", cancel_sql=cancelled.set)
            service._jobs["export-a"] = (thread, cancelled, source)
            thread.start()
            await service.cancel_source("source-a", timeout=2)
            self.assertTrue(stopped.is_set())
            self.assertFalse(thread.is_alive())
            self.assertEqual(db.one("SELECT status FROM result_exports WHERE export_id='export-a'")["status"], "cancelled")
            db.close()


if __name__ == "__main__":
    unittest.main()
