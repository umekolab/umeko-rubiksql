"""E6 end-to-end multi-source tests over the real bridge and local engine."""
import asyncio
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler
from unittest.mock import patch

import test_wave_documents as documents


class MultiChatHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append(request)
        messages = request.get("messages", [])
        tools = request.get("tools", [])
        called = [call.get("function", {}).get("name")
                  for message in messages for call in message.get("tool_calls", [])]
        names = {tool.get("function", {}).get("name") for tool in tools}
        calls = []
        if "ping" in names:
            calls.append({"name": "ping", "args": {"ok": True}})
        elif self.server.clarify and "run_sql" in called:
            calls.append({"name":"ask_user", "args":dict(question="Which year?", why_it_matters="Dates differ",
                          options=[dict(title=y, description=y) for y in ("2025", "2026")])})
        elif getattr(self.server, "want_mixed", False) and "search_documents" in names \
                and not any(name == "search_documents" for name in called):
            calls.append({"name": "search_documents", "args": {"query": "travel allowance"}})
        elif "run_sql" in names and not any(name == "run_sql" for name in called):
            schema = next((tool.get("function", {}).get("parameters", {})
                           for tool in tools if tool.get("function", {}).get("name") == "run_sql"), {})
            enum = schema.get("properties", {}).get("db_id", {}).get("enum", [])
            ids = list(enum or self.server.source_ids)
            for index, source_id in enumerate(ids[:2]):
                calls.append({"name": "run_sql", "args": {"db_id": source_id,
                              "sql": "SELECT SUM(amount) AS total FROM sales"}})
        elif "search_documents" in names and not any(name == "search_documents" for name in called):
            calls.append({"name": "search_documents", "args": {"query": "travel allowance"}})
        else:
            calls.append({"name": "finish", "args": {"answer_markdown": "offline multi result"}})
        tool_calls = []
        for index, item in enumerate(calls):
            tool_calls.append({"index": index, "id": "multi_%d" % index,
                               "type": "function", "function": {
                                   "name": item["name"],
                                   "arguments": json.dumps(item["args"], ensure_ascii=False)}})
        chunks = [({"role": "assistant", "tool_calls": tool_calls}, None), ({}, "tool_calls")]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for delta, reason in chunks:
            payload = {"id": "multi-chat", "model": "offline",
                       "object": "chat.completion.chunk",
                       "choices": [{"index": 0, "delta": delta,
                                    "finish_reason": reason}]}
            self.wfile.write(("data: " + json.dumps(payload) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")


@unittest.skipUnless(os.environ.get("RUBIK_WEIGHTS"), "RUBIK_WEIGHTS")
class MultiSourceIntegration(unittest.IsolatedAsyncioTestCase):
    http = documents.Documents.http
    upload = documents.Documents.upload
    register = documents.Documents.register

    async def asyncSetUp(self):
        await documents.Documents.asyncSetUp(self)
        self.fake.RequestHandlerClass = MultiChatHandler
        self.fake.calls.clear()
        self.fake.source_ids = []
        self.fake.want_mixed = False

    def _workbook(self, path, base):
        import openpyxl
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = "sales"
        sheet.append(["amount"])
        sheet.append([base])
        sheet.append([base + 1])
        workbook.save(path)

    async def _sources(self, base="/admin/scopes/global"):
        first = self.root / "multi_a.xlsx"
        second = self.root / "multi_b.xlsx"
        self._workbook(first, 10)
        self._workbook(second, 20)
        bridge = self.service.bridge
        ready = threading.Event()
        original = bridge.refresh

        def refresh(row, *args, **kwargs):
            value = original(row, *args, **kwargs)
            if row.get("ready") or row.get("error"):
                ready.set()
            return value

        with patch.object(bridge, "refresh", refresh):
            one = await self.http("POST", base+"/sources", path=str(first))
            self.assertTrue(await asyncio.to_thread(ready.wait, 90))
            ready.clear()
            two = await self.http("POST", base+"/sources", path=str(second))
            self.assertTrue(await asyncio.to_thread(ready.wait, 90))
        self.fake.source_ids = [bridge.state["scopes"][base.split("/")[-1]]["files"][sid]["engine_id"]
                                for sid in (one["source_id"], two["source_id"])]
        return one, two

    async def test_real_multi_sql_frames_and_pin_drain(self):
        one, two = await self._sources()
        answer = await self.service.perform(
            self.settings, "ask",
            {"question": "分别统计两张表", "sources": [one["source_id"], two["source_id"]]},
            asyncio.Event(), documents.SID)
        self.assertNotEqual(answer.get("status"), "error")
        self.assertEqual(answer.get("source_ids"), [one["source_id"], two["source_id"]])
        self.assertEqual({f["source_id"] for f in answer["sql_frames"]}, set(answer["source_ids"]), answer)
        self.assertEqual(self.service.bridge.pins, {})

    async def test_project_all_ready(self):
        rows = await self._sources(documents.PROJ)
        answer = await self.service.perform(self.settings, "ask", dict(
            question="分别统计两张表", selection="all_ready", scope="project"),
            asyncio.Event(), documents.SID)
        self.assertEqual({f["source_id"] for f in answer["sql_frames"]},
                         {r["source_id"] for r in rows}, answer)

    async def test_multi_clarification_rejects_when_any_source_changes(self):
        one, two = await self._sources()
        bridge = self.service.bridge
        self.fake.clarify = True
        answer = await self.service.perform(
            self.settings, "ask",
            {"question": "两张表的总额", "sources": [one["source_id"], two["source_id"]]},
            asyncio.Event(), documents.SID)
        run_id = answer.get("run_id")
        self.assertIn("clarification", answer, answer)
        self.assertTrue(run_id)
        with bridge.mutex:
            bridge.state["scopes"]["global"]["files"][two["source_id"]]["engine_id"] = "replaced"
        resumed = await self.service.perform(
            self.settings, "ask", {"question": "继续", "run_id": run_id},
            asyncio.Event(), documents.SID)
        self.assertEqual(resumed.get("error_code"), "snapshot_changed")

    async def test_real_mixed_document_bindings_are_source_scoped(self):
        one, two = await self._sources()
        self.fake.want_mixed = True
        # One document is bound to the first source and one is general.  The
        # second source must not inherit documents bound exclusively to other
        # logical tables.
        bound = await self.upload(self.a, logical_source_id=one["source_id"])
        general = await self.upload(self.b)
        excluded = await self.upload(self.c, logical_source_id="src_0000000000000000")
        self.assertNotEqual(bound["id"], general["id"])
        captured = []
        bridge = self.service.bridge
        original_api = bridge.api

        def api(path, body=None, method=None):
            if path == "/runs":
                captured.append(dict(body or {}))
            return original_api(path, body, method)

        bridge.api = api
        try:
            answer = await self.service.perform(
                self.settings, "ask",
                {"question": "差旅政策和两张表", "sources": [one["source_id"], two["source_id"]]},
                asyncio.Event(), documents.SID)
        finally:
            bridge.api = original_api
        self.assertNotEqual(answer.get("status"), "error")
        self.assertEqual(answer.get("mode"), "mixed")
        self.assertTrue(captured)
        bindings = captured[-1].get("document_bindings", [])
        collection_ids = {str(cid) for item in bindings for cid in item.get("collection_ids", [])}
        self.assertEqual(collection_ids, {bound["collection_id"], general["collection_id"]})
        self.assertNotIn(excluded["collection_id"], collection_ids)
        self.assertEqual(self.service.bridge.pins, {})

