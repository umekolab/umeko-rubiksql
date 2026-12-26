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
        path = f"/admin/sessions/{SESSION_A}/synonyms"
        item, _ = self.service.admin_request(self.home, request(path, "POST"),
            dict(synonym="日期", canonical="date", table_name="orders", logical_source_id="orders"))
        with self.assertRaises(AdminError) as error:
            self.service.admin_request(self.home, request(path + "/" + item["id"], "PUT"),
                                       dict(revision=2, canonical="new"))
        self.assertEqual(error.exception.status, 409)
        self.assertEqual(self.bridge.ask("q", run_id="run-1")["error_code"], "snapshot_changed")
