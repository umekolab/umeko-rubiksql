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
        elif getattr(self.server, "inspect_overlay", False) and "ask_user" in called and "get_db_info" not in called:
            calls.append({"name": "get_db_info", "args": {"db_id": self.server.source_ids[0]}})
        elif self.server.clarify and ("run_sql" in called or
                                     ("run_sql" not in names and "search_documents" in called)):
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


    async def _ask(self, **kwargs):
        return await self.service.perform(self.settings, "ask", dict(question="sales", **kwargs),
                                          asyncio.Event(), documents.SID)

    async def test_resume_private_description_and_baked_tombstone(self):
        import httpx
        one, _ = await self._sources()
        sid = one["source_id"]
        bridge = self.service.bridge
        row = bridge.state["scopes"]["global"]["files"][sid]
        await self.http("PUT", documents.BASE + "/descriptions", logical_source_id=sid,
                        table_name="sales", column_name="amount", content="PRIVATE_AMOUNT")
        baked = dict(logical_source_id=sid, table_name="sales", column_name="", content="OLD_TABLE")
        await self.http("PUT", "/admin/scopes/global/descriptions", **baked)
        from knowledge_store import delete_description, list_descriptions
        row["baked_descriptions"] = list_descriptions(bridge.root, "global", "global", sid)
        delete_description(bridge.root, "global", "global", row["baked_descriptions"][0]["id"])
        self.fake.clarify = True
        answer = await self._ask(source=sid)
        self.assertIn("clarification", answer, answer)
        rid = answer["run_id"]
        with bridge.session_scope(documents.SID):
            desc = bridge.state["runs"][rid]
        self.assertIn("run_tombstone", str(desc["run_descriptions"]))
        with self.assertRaises(httpx.HTTPStatusError) as caught:
            await asyncio.to_thread(bridge.api, "/runs", dict(resume_run_id=rid, answer={"text":"2026"},
                                    session_key=documents.SID, description_revisions={"wrong": 0}))
        self.assertEqual(caught.exception.response.status_code, 409)
        self.assertIn("snapshot_changed", caught.exception.response.text)
        self.fake.clarify = False
        self.fake.inspect_overlay = True
        self.fake.calls.clear()
        result = await self._ask(run_id=rid)
        self.assertTrue(result.get("sql_frames"), result)
        messages = [c["messages"] for c in self.fake.calls if "ask_user" in str(c["messages"])]
        self.assertTrue(messages, result)
        prior = [call["function"]["name"] for message in messages[0]
                 for call in message.get("tool_calls", [])]
        self.assertIn("run_sql", prior)
        self.assertIn("ask_user", prior)
        self.assertIn("<active_run_descriptions>", str(messages[0]))
        outputs = [m["content"] for m in messages[-1] if m["role"] == "tool"]
        self.assertIn("PRIVATE_AMOUNT", str(outputs))
        self.assertNotIn("OLD_TABLE", str(outputs))

    async def test_reverse_containers_resume(self):
        one, two = await self._sources()
        a = await self.upload(self.a, logical_source_id=one["source_id"])
        b = await self.upload(self.b, base=documents.PROJ, logical_source_id=two["source_id"])
        self.assertNotEqual(a["container_id"], b["container_id"])
        ids = [one["source_id"], two["source_id"]]
        if a["container_id"] < b["container_id"]:
            ids.reverse()
        self.fake.clarify = True
        answer = await self._ask(sources=ids)
        self.assertIn("clarification", answer, answer)
        self.fake.clarify = False
        result = await self._ask(run_id=answer["run_id"])
        self.assertEqual(result.get("mode"), "mixed", result)
        self.assertTrue(result.get("sql_frames"), result)

    async def test_document_resume_ignores_sql_edits(self):
        await self.upload(self.a)
        self.fake.clarify = True
        answer = await self._ask()
        self.assertIn("clarification", answer, answer)
        one, _ = await self._sources()
        await self.http("PUT", documents.BASE + "/descriptions", logical_source_id=one["source_id"],
                        table_name="sales", column_name="amount", content="unrelated")
        self.fake.clarify = False
        result = await self._ask(run_id=answer["run_id"])
        self.assertEqual(result.get("mode"), "documents", result)
        self.assertIn("offline multi result", str(result))

    async def test_first_request_conversion(self):
        import knowledge_preview
        from test_wave_preview import _FakeChat
        self.fake.RequestHandlerClass = _FakeChat
        self.assertIsNone(self.service.bridge)
        path = self.root / "rules.txt"
        path.write_text("sales rule", encoding="utf8")
        job = await self.http("POST", "/admin/scopes/global/knowledge/convert-preview",
                              kind="rules", path=str(path), chat=dict(zip(("url","key","model"), self.settings)))
        pid = job["preview_id"]
        worker = knowledge_preview._TASKS.get(pid)
        if worker:
            await asyncio.to_thread(worker.join, 60)
        result = knowledge_preview.get_preview(pid)
        self.assertEqual(result["status"], "ready", result)
        self.assertTrue(result["items"])

    async def test_first_request_put_commit_delete_and_late_binding(self):
        one, _ = await self._sources()
        sid = one["source_id"]
        base = "/admin/scopes/global"
        async def restart():
            await asyncio.to_thread(self.service.bridge.close)
            self.service.bridge = None
            await documents.Documents.start_daemon(self)
            self.assertIsNone(self.service.bridge)

        await restart()
        put = await self.http("PUT", base + "/descriptions", logical_source_id=sid,
                              table_name="sales", column_name="", content="sales table")
        path = self.root / "descriptions.csv"
        path.write_text("table,column,description,table_description\nsales,amount,LATE_AMOUNT,\n", encoding="utf8")
        preview = await self.http("POST", base + "/knowledge/convert-preview",
                                  kind="descriptions", path=str(path))
        await restart()
        result = await self.http("POST", base + "/knowledge/previews/" + preview["preview_id"] + "/commit",
                                 commit_id="late", items=[dict(i, logical_source_id=sid) for i in preview["items"]])
        self.assertEqual(result["committed"], 1)
        await restart()
        await self.http("DELETE", base + "/descriptions/" + put["items"][0]["id"])
        await self.register()
        self.fake.calls.clear()
        answer = await self._ask(source=sid)
        self.assertIn("LATE_AMOUNT", str(self.fake.calls), answer)
        self.assertEqual(len((await self.http("GET", base + "/descriptions"))["descriptions"]), 1)
