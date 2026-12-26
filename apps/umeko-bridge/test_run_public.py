"""Run lifecycle invariants independent of model latency."""
import asyncio
from collections import deque
from decimal import Decimal
import json
import threading
from unittest.mock import Mock, patch

from contract import Call
from run_public import preview, exported
from scope_admin import AdminError
from shared import Service
from test_scopes_v3 import BridgeCase, SESSION_A, SESSION_B, request


class PublicRunTests(BridgeCase):
    def setUp(self):
        super().setUp()
        self.a = self.session()
        self.session(SESSION_B)
        self.a["files"]["orders"] = self.row("orders", "orders.csv")
        self.service = Service(host_managed=True)
        self.service.bridge = self.bridge
        self.enterContext(self.bridge.session_scope(SESSION_A))
        self.enterContext(self.bridge.chat_model_scope("local"))

    def route(self, suffix="", sid=SESSION_A, method="GET", body=None, query=""):
        url = "/admin/sessions/" + sid + "/runs/" + suffix
        return self.service.admin_request(self.home, request(url, method, query), body or {})[0]

    def test_grace_expires_without_dropping_answer(self):
        job = dict(status="done", result=dict(auxiliary_pending=True, answer_markdown="123"))
        self.bridge.api = Mock(return_value=job)
        with patch("rubik.time.monotonic", side_effect=[10, 10, 55]), patch.object(self.bridge.closing, "wait"):
            self.assertIs(self.bridge.wait("/runs/slow", ("done",)), job)

    def test_precision_and_page_bounds(self):
        self.bridge.api = Mock(return_value=dict(columns=["id", "amount", "empty"], row_count=300,
            rows=[[2**60+1, Decimal("123.4500"), None]] * 240, frame_payload_limit_reached=True))
        page = preview(self.bridge, "r", "f", 50, 500)
        self.assertEqual(page["rows"][0], ["1152921504606846977", "123.4500", None])
        self.assertEqual((page["limit"], page["preview_row_count"], page["total_available_rows"]), (200, 190, 240))
        self.assertTrue(page["payload_limit_reached"] and page["truncated"])
        self.bridge.api.assert_called_once_with("/runs/r/frames/f")

    def test_ownership_and_early_request_discovery(self):
        call = Call()
        call.stages = deque()

        def api(path, *args):
            if path == "/runs/run-1":
                active = self.route("active")["runs"][0]
                self.assertEqual((active["request_id"], active["status"]), ("req", "running"))
                self.assertEqual(call.run, path)
                return {"status": "cancelled"}
            return self.engine(path, *args)

        self.bridge.api = api
        self.assertEqual(self.bridge.ask("q", request_id="req", call=call)["status"], "cancelled")
        self.assertIn("正在分析问题", call.stages)
        for operation in ("", "/events", "/diagnosis", "/frames/f01", "/cancel", "/resume", "/frames/f01/export"):
            with self.assertRaises(AdminError) as error:
                self.route("run-1" + operation, SESSION_B)
            self.assertEqual(error.exception.status, 404)
        self.assertEqual(self.route("active", SESSION_B)["runs"], [])
        self.assertEqual(self.a["runs"]["run-1"]["events"][-1]["type"], "run.cancelled")

    def test_update_replaces_history_and_invalidates_export(self):
        ready, settled = threading.Event(), threading.Event()
        frame = dict(frame_id="f01", sql="select 1", row_count=1)
        pending = dict(status="done", result=dict(answer_markdown="draft", frames=[frame],
                                                 auxiliary_pending=True, number_check_pending=True))
        final = dict(status="done", result=dict(answer_markdown="final", followups=["next"],
                     frames=[dict(frame, frame_id="f02", sql="select 2")], chart={"kind": "bar"},
                     number_check=dict(outcome="checked", checks=[{"verdict": "correct"}])))
        def api(path, *args):
            if path == "/runs/run-1":
                return final if ready.is_set() else pending
            return self.engine(path, *args)

        record = self.bridge._record_history
        def history(*args, **kwargs):
            record(*args, **kwargs)
            if kwargs.get("replace"):
                settled.set()
        self.bridge.api = api
        self.bridge._record_history = history
        output = self.bridge.ask("q", delivery="progressive")
        self.assertTrue(output["auxiliary_pending"])
        exported(self.bridge, self.a["runs"]["run-1"], "f01", "old.csv")
        ready.set()
        self.assertTrue(settled.wait(4))
        snap = self.route("run-1")
        self.assertEqual((snap["revision"], snap["main_frame_id"], snap["answer"]), (2, "f02", "final"))
        self.assertEqual(snap["number_check"]["status"], "verified")
        self.assertIsNone(snap["export"]["csv_path"])
        records = (self.home / "history" / (SESSION_A + ".jsonl")).read_text(encoding="utf8").splitlines()
        self.assertEqual(len(records), 1)
        self.assertEqual(json.loads(records[0])["answer_preview"], "final")
        async def read():
            response = self.route("run-1/events", query="after=" + str(output["last_seq"]))
            return [json.loads(line.split("data: ")[1]) async for line in response.body_iterator]
        replay = asyncio.run(read())
        self.assertEqual([e["type"] for e in replay], ["export.ready", "stage.changed", "answer.updated"])
        self.assertEqual(replay[-1]["payload"], snap)

    def test_clarification_choice_and_revision_conflict(self):
        def api(path, *args):
            if path == "/runs/run-1":
                return dict(status="suspended", clarification=dict(options=[dict(title="订单日期")],
                            evidence_frame_id="f01"))
            if path.endswith("/frames/f01"):
                return dict(columns=["year"], rows=[[2025]] * 11, row_count=11)
            return self.engine(path, *args)
        self.bridge.api = api
        first = self.bridge.ask("q")
        card = first["clarification"]
        self.assertEqual(card["options"][0]["id"], "opt_1")
        self.assertEqual(len(card["evidence_preview"]["rows"]), 10)
        self.route("run-1/resume", method="POST", body=dict(choice="订单日期"))
        self.assertEqual([body for path, body, _ in self.engine.calls if path == "/runs"][-1]["answer"], {"choice": "订单日期"})
        body = [body for path, body, _ in self.engine.calls if path == "/runs"][-1]
        for key in ("run_examples", "run_synonyms", "example_revisions", "synonym_revisions"):
            self.assertEqual(body[key], {} if key.endswith("revisions") else [])
        self.assertEqual(self.route("run-1")["status"], "resumed")
        self.assertEqual([s["run_id"] for s in self.route("active")["runs"]], ["run-2"])
        self.assertEqual(self.route("run-2")["question"], "q")
        with self.assertRaises(AdminError) as conflict:
            self.route("run-1/resume", method="POST", body=dict(choice="again"))
        self.assertEqual((conflict.exception.status, conflict.exception.payload["error"]), (409, "not_suspended"))
        path = f"/admin/sessions/{SESSION_A}/synonyms"
        item, _ = self.service.admin_request(self.home, request(path, "POST"),
            dict(synonym="日期", canonical="date", table_name="orders", logical_source_id="orders"))
        with self.assertRaises(AdminError) as error:
            self.service.admin_request(self.home, request(path + "/" + item["id"], "PUT"),
                                       dict(revision=2, canonical="new"))
        self.assertEqual(error.exception.status, 409)
        self.assertEqual(self.bridge.ask("q", run_id="run-1")["error_code"], "snapshot_changed")

    def test_cancel_suspended_and_replay_empty_event_id(self):
        def api(path, *args):
            if path == "/runs/run-1":
                return dict(status="suspended", clarification=dict(options=[dict(title="orders")]))
            if path.endswith("/cancel"):
                return dict(status="cancelled")
            return self.engine(path, *args)
        self.bridge.api = api
        self.bridge.ask("question")
        before = self.route("run-1")
        self.route("run-1/cancel", method="POST")
        snap = self.route("run-1")
        self.assertEqual((snap["status"], snap["clarification"]), ("cancelled", None))
        self.assertEqual(self.route("active")["runs"], [snap])
        for key in ("revision", "last_seq"):
            self.assertEqual(snap[key], before[key] + 1)
        async def replay():
            req = request(f"/admin/sessions/{SESSION_A}/runs/run-1/events", headers={"Last-Event-ID": ""})
            stream, _ = self.service.admin_request(self.home, req, {})
            return [json.loads(line.split("data: ")[1]) async for line in stream.body_iterator]
        events = asyncio.run(replay())
        self.assertEqual((events[0]["seq"], events[-1]["type"]), (1, "run.cancelled"))

    def test_follow_exhaustion_preserves_answer(self):
        import httpx
        from run_public import Journal
        d = dict(mode="tables", sources=[])
        journal = Journal(self.bridge, d, "r", "q", None, True, None)
        journal.observe(dict(status="done", result=dict(answer_markdown="42", auxiliary_pending=True)))
        finished = threading.Event()
        self.bridge.api = Mock(side_effect=httpx.ReadError("offline"))
        self.bridge._record_history = Mock(side_effect=lambda *a, **kw: finished.set())
        journal.follow({}, {})
        self.assertTrue(finished.wait(4))
        self.assertEqual(self.bridge.api.call_count, 3)
        self.assertEqual((journal.snap["status"], journal.snap["answer"], journal.snap["auxiliary_pending"]),
                         ("done", "42", False))
        self.assertNotIn("run.failed", [e["type"] for e in d["events"]])

    def test_locked_event_db_does_not_block_terminal_result(self):
        import sqlite3
        from run_public import Journal
        journal = Journal(self.bridge, dict(mode="tables", sources=[]), "r", "q", None, True, None)
        db = self.home / "data" / "engine.db"
        db.parent.mkdir(exist_ok=True)
        db.touch()
        with patch("sqlite3.connect", side_effect=sqlite3.OperationalError("busy")) as connect:
            journal.observe(dict(last_seq=2, status="done", result=dict(answer_markdown="42")))
        self.assertLess(connect.call_args.kwargs["timeout"], 1)
        self.assertEqual((journal.cursor, journal.snap["answer"]), (0, "42"))

    def test_retention_and_failed_export_persistence(self):
        runs = self.a["runs"]
        for i in range(102):
            runs[str(i)] = {"snapshot": dict(status="suspended" if i == 0 else "done")}
        self.bridge.ask("q")
        self.assertEqual(len(runs), 100)
        self.assertIn("0", runs)
        self.assertNotIn("3", runs)
        runs["run-1"]["snapshot"]["main_frame_id"] = "f"
        with patch.object(self.bridge, "export_frame_file", side_effect=OSError), patch.object(
                self.bridge, "persist", wraps=self.bridge.persist) as persist:
            with self.assertRaises(OSError):
                self.route("run-1/frames/f/export", method="POST")
            persist.assert_called_once()
        self.assertEqual(self.route("run-1")["export"]["status"], "failed")
