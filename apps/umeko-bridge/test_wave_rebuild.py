"""P0-3 blue/green rebuild integration checks."""
from __future__ import annotations

import asyncio
import json
import os
import threading
import unittest
from unittest.mock import patch

from test_scopes_v3 import BridgeCase, FakeEngine


class RebuildEngine(FakeEngine):
    def __call__(self, path, body=None, method="POST"):
        if path.endswith("/user-descriptions") and method in ("PUT", "GET"):
            self.calls.append((path, body, method))
            return [] if method == "GET" else {"ok": True}
        if path.startswith("/user-descriptions?") and method == "DELETE":
            self.calls.append((path, body, method))
            return {"ok": True}
        return super().__call__(path, body, method)


class WaveRebuild(BridgeCase):
    def setUp(self):
        super().setUp()
        self.engine = RebuildEngine()
        self.bridge.api = self.engine
        self.scheduled = []
        self.bridge.schedule = lambda *args, **kwargs: self.scheduled.append((args, kwargs))
        self.session()

    def _csv(self, name="orders.csv", dropped=False):
        path = self.root / name
        path.write_text("name\na\n" if dropped else "name,amount\na,1\nb,2\n", encoding="utf8")
        return path

    def _add_ready(self, path):
        result = self.bridge.admin_source("global", "global", None, "add",
                                          {"path": str(path), "name": path.name}, None, False)
        sid = result["source_id"]
        file, row = self.scheduled.pop(0)[0][:2]
        self.bridge.import_file(file, row)
        self.bridge.monitor_admin_scopes()
        self.assertTrue(self.bridge.state["scopes"]["global"]["files"][sid]["ready"])
        return sid

    def _run_candidate(self):
        file, row = self.scheduled.pop(0)[0][:2]
        self.bridge.import_file(file, row)

    def test_revision_edits_catch_up_before_swap(self):
        from knowledge_store import create_description, delete_description, list_descriptions

        sid = self._add_ready(self._csv())
        root = self.bridge.root
        create_description(root, "global", "global", dict(
            logical_source_id=sid, table_name="orders", column_name="amount",
            content="金额", enabled=True, origin="hand"))
        old = create_description(root, "global", "global", dict(
            logical_source_id=sid, table_name="orders", column_name="name",
            content="客户名", enabled=True, origin="hand"))
        self.bridge.admin_source("global", "global", sid, "rebuild",
                                 {"path": str(self._csv())}, None, False)
        create_description(root, "global", "global", dict(
            logical_source_id=sid, table_name="orders", column_name="amount",
            content="最新金额", enabled=True, origin="hand"))
        self.assertTrue(delete_description(root, "global", "global", old["id"]))
        self._run_candidate()
        self.bridge.monitor_admin_scopes()
        row = self.bridge.state["scopes"]["global"]["files"][sid]
        self.assertEqual(row.get("build_stage"), "active")
        self.assertIsNone(row.get("pending_rebuild"))
        self.assertEqual(list_descriptions(root, "global", "global", sid)[0]["content"], "最新金额")
        self.assertTrue(any(call[2] == "PUT" for call in self.engine.calls))

    def _candidate(self, sid):
        self.bridge.admin_source("global", "global", sid, "rebuild",
                                 {"path": str(self._csv())}, None, False)
        self._run_candidate()
        active = self.bridge.state["scopes"]["global"]["files"][sid]
        target = active["pending_rebuild"]
        self.bridge.refresh(target)
        return active, target

    def test_delete_between_catchup_and_swap(self):
        from knowledge_store import create_description, delete_description
        sid = self._add_ready(self._csv())
        row, target = self._candidate(sid)
        item = create_description(self.bridge.root, "global", "global", dict(
            logical_source_id=sid, table_name="orders", column_name="amount", content="zombie"))
        self.assertTrue(self.bridge._description_catchup("global", "global", row, target))
        eid = target["engine_id"]
        self.assertTrue(any(m == "PUT" and body["source_id"] == eid for _, body, m in self.engine.calls))
        delete_description(self.bridge.root, "global", "global", item["id"])
        self.bridge.monitor_admin_scopes()
        self.assertEqual(row["engine_id"], eid)
        self.assertTrue(any(m == "DELETE" and "source_id=" + eid in path and "column=amount" in path
                            for path, _, m in self.engine.calls))
        self.assertNotIn("zombie", str(self.bridge._resolved_descriptions_for_rows([row])))

    def test_churn_failure_persisted(self):
        sid = self._add_ready(self._csv())
        row, target = self._candidate(sid)
        with patch("scope_admin._knowledge_revision", side_effect=range(6)):
            self.assertFalse(self.bridge._description_catchup("global", "global", row, target))
        saved = json.loads(self.bridge.path.read_text("utf8"))
        failed = saved["scopes"]["global"]["files"][sid]["pending_rebuild"]
        self.assertEqual(failed["build_stage"], "failed")
        self.assertEqual(failed["error_code"], "knowledge_revision_churn")

    def test_disabled_session_falls_back_across_rebuild(self):
        from knowledge_store import create_description
        from test_scopes_v3 import SESSION_A
        sid = self._add_ready(self._csv())
        self.session(read_scopes=["global"])
        for kind, owner, enabled in [("global", "global", True), ("session", SESSION_A, False)]:
            create_description(self.bridge.root, kind, owner, dict(logical_source_id=sid,
                table_name="orders", column_name="amount", content=kind, enabled=enabled))
        row = self.bridge.state["scopes"]["global"]["files"][sid]
        def check():
            with self.bridge.session_scope(SESSION_A):
                items = self.bridge._resolved_descriptions_for_rows([row])
            self.assertEqual([i["content"] for i in items], ["global"])
        check()
        _, target = self._candidate(sid)
        self.bridge.monitor_admin_scopes()
        self.assertEqual(row["engine_id"], target["engine_id"])
        check()

    def test_cancel_rebuild_keeps_e1_active(self):
        sid = self._add_ready(self._csv())
        old = self.bridge.state["scopes"]["global"]["files"][sid]["engine_id"]
        self.bridge.admin_source("global", "global", sid, "rebuild",
                                 {"path": str(self._csv())}, None, False)
        result = self.bridge.admin_source("global", "global", sid, "cancel_rebuild", {}, None, False)
        row = self.bridge.state["scopes"]["global"]["files"][sid]
        self.assertEqual(result["engine_id"], old)
        self.assertEqual(row["engine_id"], old)
        self.assertNotIn("pending_rebuild", row)

    def test_dropped_column_projection_is_unmatched(self):
        from knowledge_store import create_description, database

        sid = self._add_ready(self._csv())
        create_description(self.bridge.root, "global", "global", dict(
            logical_source_id=sid, table_name="orders", column_name="amount",
            content="金额", enabled=True, origin="hand"))
        self.bridge.admin_source("global", "global", sid, "rebuild",
                                 {"path": str(self._csv("orders.csv", dropped=True))}, None, False)
        self._run_candidate()
        self.bridge.monitor_admin_scopes()
        row = self.bridge.state["scopes"]["global"]["files"][sid]
        with database(self.bridge.root) as db:
            state = db.execute("SELECT state FROM knowledge_projections WHERE engine_id=?",
                               (row["engine_id"],)).fetchone()
        self.assertIsNotNone(state)
        self.assertEqual(state[0], "unmatched_column")

    def test_failed_candidate_keeps_e1_active(self):
        sid = self._add_ready(self._csv())
        active = self.bridge.state["scopes"]["global"]["files"][sid]
        old_engine = active["engine_id"]
        self.bridge.admin_source("global", "global", sid, "rebuild",
                                 {"path": str(self._csv())}, None, False)
        self._run_candidate()
        candidate = active["pending_rebuild"]
        candidate.update(error="build failed", error_code="build_error", ready=False)
        self.bridge.monitor_admin_scopes()
        self.assertEqual(active["engine_id"], old_engine)
        self.assertIs(active["pending_rebuild"], candidate)

    def test_recovery_does_not_promote_unverified_candidate(self):
        sid = self._add_ready(self._csv())
        active = self.bridge.state["scopes"]["global"]["files"][sid]
        old_engine = active["engine_id"]
        self.bridge.admin_source("global", "global", sid, "rebuild",
                                 {"path": str(self._csv())}, None, False)
        self._run_candidate()
        candidate = active["pending_rebuild"]
        candidate.update(build_stage="validating", ready=False)
        self.bridge.recover_admin_scopes()
        self.assertEqual(active["engine_id"], old_engine)
        self.assertIs(active["pending_rebuild"], candidate)
        self.assertEqual(candidate["build_stage"], "applying_descriptions")


@unittest.skipUnless(os.environ.get("RUBIK_WEIGHTS"), "requires the real embedding worker")
class LiveBlueGreen(unittest.IsolatedAsyncioTestCase):
    """A real host-managed bridge/engine smoke for the source swap contract."""

    from test_wave_documents import Documents as _Fixture
    register = _Fixture.register
    http = _Fixture.http
    ask = _Fixture.ask
    asyncSetUp = _Fixture.asyncSetUp

    async def test_real_source_rebuild_preserves_description_and_rules(self):
        from test_wave_documents import PROJ, PROJECT
        from test_wave_multi_integration import MultiChatHandler
        from knowledge_store import get_revision
        bridge = self.service.bridge
        csv = self.root / "sales.csv"
        csv.write_text("name,amount\nA,1\nB,2\n", encoding="utf8")
        ready, submitted, release_build, pinned, release_ask, swapped, retired = (
            threading.Event() for _ in range(7))
        self.addCleanup(release_build.set)
        self.addCleanup(release_ask.set)
        async def expect(event):
            self.assertTrue(await asyncio.to_thread(event.wait, 90))
        refresh = bridge.refresh
        def notify(row, *args, **kwargs):
            result = refresh(row, *args, **kwargs)
            if row.get("ready") or row.get("error"):
                ready.set()
            return result
        with patch.object(bridge, "refresh", notify):
            source = await self.http("POST", PROJ + "/sources", path=str(csv))
            await expect(ready)
        sid = source["source_id"]
        owner = bridge.state["scopes"][PROJECT]
        row = owner["files"][sid]
        old = row["engine_id"]
        route = PROJ + "/descriptions"
        def item(column, text):
            return dict(logical_source_id=sid, table_name="sales", column_name=column, content=text)
        original = await self.http("PUT", route, items=[
            item("", "订单表"), item("amount", "旧金额"), item("name", "已移除说明")])
        self.assertFalse(self.fake.calls)
        await self.http("POST", PROJ + "/rules", title="amount-rule", content="金额规则",
                        logical_source_id=sid, rule_key="amount-rule")
        gone = await self.http("POST", PROJ + "/rules", title="old", content="废弃规则")
        doc = await self.http("POST", PROJ + "/documents", path=str(self.a), logical_source_id=sid)
        submit, wait, persist = bridge.submit_build, bridge.wait, bridge.persist
        def hold_build(*args, **kwargs):
            job = submit(*args, **kwargs)
            submitted.set()
            if not release_build.wait(90):
                raise TimeoutError()
            return job
        def hold_ask(url, *args, **kwargs):
            if url.startswith("/runs/") and "/exports/" not in url:
                pinned.set()
                if not release_ask.wait(90):
                    raise TimeoutError()
            return wait(url, *args, **kwargs)
        def observe():
            persist()
            if row.get("engine_id") != old and row.get("ready"):
                swapped.set()
                if not owner.get("retired"):
                    retired.set()
        self.fake.RequestHandlerClass = MultiChatHandler
        self.fake.source_ids = [old]
        self.fake.want_mixed = True
        with patch.object(bridge, "submit_build", hold_build), patch.object(bridge, "wait", hold_ask), \
             patch.object(bridge, "persist", observe):
            try:
                await self.http("POST", PROJ + "/sources/" + sid + "/rebuild", path=str(csv))
                await expect(submitted)
                await self.http("PUT", route, **item("amount", "最新金额"))
                revision = get_revision(self.home, "project", PROJECT)
                await self.http("DELETE", route + "/" + original["items"][2]["id"])
                self.assertEqual(get_revision(self.home, "project", PROJECT), revision + 1)
                await self.http("DELETE", PROJ + "/rules/" + gone["id"])
                query = asyncio.create_task(self.ask(source=sid))
                await expect(pinned)
                release_build.set()
                await expect(swapped)
                self.assertIn(old, bridge.pins)
                self.assertIn(old, [r["engine_id"] for r in owner["retired"]])
                release_ask.set()
                answer = await query
                self.assertEqual(answer["sql_frames"][0]["engine_id"], old, answer)
                await expect(retired)
            finally:
                release_build.set()
                release_ask.set()
        self.fake.source_ids = [row["engine_id"]]
        self.fake.calls.clear()
        answer = await self.ask(source=sid)
        self.assertEqual(answer["sql_frames"][0]["engine_id"], row["engine_id"], answer)
        self.assertEqual(row["applied_revision"], revision + 2)
        prompt = json.dumps(self.fake.calls, ensure_ascii=False)
        for word in ("最新金额", "订单表", "金额规则"):
            self.assertIn(word, prompt)
        for word in ("已移除说明", "废弃规则", "旧金额"):
            self.assertNotIn(word, prompt)
        final = await self.http("GET", PROJ + "/library")
        self.assertEqual(final["counts"], dict(sources=1, documents=1, rules=1, synonyms=0, examples=0))
        self.assertEqual(final["documents"][0]["id"], doc["id"])
