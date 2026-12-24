"""Wave A P0-1: per-session rules stay isolated on one shared SQL source."""

import asyncio
import csv
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler
from unittest.mock import patch

import test_wave_documents as document_tests

SID, OTHER = document_tests.SID, document_tests.OTHER


SESSION_C = "121212121212"


class RuleChatHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append(request)
        messages = request.get("messages", [])
        names = {tool.get("function", {}).get("name") for tool in request.get("tools", [])}
        called = [call.get("function", {}).get("name")
                  for message in messages for call in message.get("tool_calls", [])]
        text = "\n".join(str(message.get("content", "")) for message in messages)
        if "run_sql" in names and "run_sql" not in called:
            action = "run_sql"
            sql = "SELECT SUM(amount) AS total FROM sales WHERE region='东区'"
            if "东区不含线上" in text:
                sql += " AND online='否'"
            arguments = {"sql": sql}
        else:
            action = "finish"
            if "东区含线上" in text:
                rule_id = getattr(self.server, "rule_a", "")
                phrase = "东区含线上"
            elif "东区不含线上" in text:
                rule_id = getattr(self.server, "rule_b", "")
                phrase = "东区不含线上"
            else:
                rule_id = ""
                phrase = "无自定义规则"
            total = 12 if phrase == "东区不含线上" else 35
            arguments = {"answer_markdown": f"{phrase}，合计 {total}"}
            if rule_id:
                arguments["referenced_rule_ids"] = [rule_id]
        tool = {"index": 0, "id": f"rule_call_{len(called)}", "type": "function",
                "function": {"name": action, "arguments": json.dumps(arguments, ensure_ascii=False)}}
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunks = [({"role": "assistant", "tool_calls": [tool]}, None), ({}, "tool_calls")]
        for delta, reason in chunks:
            payload = {"id": "rule-chat", "model": "offline", "object": "chat.completion.chunk",
                       "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
            self.wfile.write(("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")


@unittest.skipUnless(os.environ.get("RUBIK_WEIGHTS"), "RUBIK_WEIGHTS")
class Rules(unittest.IsolatedAsyncioTestCase):
    async def http(self, method, route, **payload):
        response = await self.client.request(method, route, json=payload)
        self.assertTrue(response.is_success, (method, route, response.status_code, response.text))
        return response.json()

    async def register(self):
        for sid in (SID, OTHER):
            await self.http("POST", "/admin/sessions", session_id=sid,
                            token=(sid + "-token-0123456789"),
                            read_scopes=[{"kind": "global", "id": "global"},
                                         {"kind": "project", "id": document_tests.PROJECT}])

    async def asyncSetUp(self):
        await document_tests.Documents.asyncSetUp(self)
        self.fake.RequestHandlerClass = RuleChatHandler
        self.fake.calls.clear()
        self.fake.rule_a = ""
        self.fake.rule_b = ""
        self.fake.total = 35

    async def test_p0_1_cross_session_rule_isolation(self):
        """One global sales.xlsx is queried by A, B and C concurrently."""
        import openpyxl

        await self.http("POST", "/admin/sessions", session_id=SESSION_C,
                        token="token-c-0123456789", read_scopes=[{"kind": "global", "id": "global"}])
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = "sales"
        sheet.append(["region", "online", "amount"])
        sheet.append(["东区", "是", 23])
        sheet.append(["东区", "否", 12])
        sales = self.root / "sales.xlsx"
        workbook.save(sales)

        bridge = self.service.bridge
        ready = threading.Event()
        original_refresh = bridge.refresh

        def notify(row, *args, **kwargs):
            result = original_refresh(row, *args, **kwargs)
            if row.get("ready") or row.get("error"):
                ready.set()
            return result

        with patch.object(bridge, "refresh", notify):
            source = await self.http("POST", "/admin/scopes/global/sources", path=str(sales))
            self.assertTrue(await asyncio.to_thread(ready.wait, 90))
        source_id = source["source_id"]
        self.fake.calls.clear()
        engine_id = bridge.state["scopes"]["global"]["files"][source_id]["engine_id"]
        api_path = f"/sources/{engine_id}/user-rules"
        before = bridge.api(api_path)

        rule_a = await self.http("POST", f"/admin/sessions/{SID}/rules",
                                title="东区线上规则", content="东区含线上", rule_key="region")
        rule_b = await self.http("POST", f"/admin/sessions/{OTHER}/rules",
                                title="东区非线上规则", content="东区不含线上", rule_key="region")
        self.fake.rule_a, self.fake.rule_b = rule_a["id"], rule_b["id"]

        captured_runs = []
        captured_errors = []
        api = bridge.api

        def capture(path, body=None, method=None):
            if path == "/runs":
                captured_runs.append(dict(body or {}))
            try:
                return api(path, body, method)
            except Exception as exc:
                response = getattr(exc, "response", None)
                captured_errors.append((path, getattr(response, "status_code", None),
                                        getattr(response, "text", "")))
                raise

        bridge.api = capture
        try:
            async def ask(session_id):
                return await self.service.perform(
                    self.settings, "ask",
                    {"question": "东区销售额是多少？", "source": source_id},
                    asyncio.Event(), session_id)

            answers = await asyncio.gather(ask(SID), ask(OTHER), ask(SESSION_C))
        finally:
            bridge.api = api

        self.assertEqual(len(answers), 3)
        self.assertTrue(all(answer.get("answer") for answer in answers),
                        {"answers": answers, "runs": captured_runs, "errors": captured_errors,
                         "chat_calls": self.fake.calls})
        self.assertEqual({body.get("mode") for body in captured_runs}, {"tables"})
        keys = [body.get("owner_key") for body in captured_runs]
        self.assertEqual(len(keys), 3)
        self.assertTrue(all(isinstance(key, str) and len(key) == 16 and
                            all(char in "0123456789abcdef" for char in key) for key in keys))
        self.assertEqual(len(set(keys)), 1)

        bodies = ["\n".join(str(message.get("content", ""))
                           for message in call.get("messages", [])) for call in self.fake.calls]
        a_bodies = [body for body in bodies if "东区含线上" in body]
        b_bodies = [body for body in bodies if "东区不含线上" in body]
        c_bodies = [body for body in bodies
                    if "无自定义规则" in body or ("东区含线上" not in body and "东区不含线上" not in body)]
        self.assertTrue(a_bodies, bodies)
        self.assertTrue(b_bodies, bodies)
        self.assertTrue(c_bodies, bodies)
        self.assertTrue(all("东区不含线上" not in body for body in a_bodies))
        self.assertTrue(all("东区含线上" not in body for body in b_bodies))
        self.assertTrue(all("东区含线上" not in body and "东区不含线上" not in body for body in c_bodies))
        self.assertEqual(answers[0]["applied_rules"][0]["id"], rule_a["id"])
        self.assertEqual(answers[1]["applied_rules"][0]["id"], rule_b["id"])
        self.assertEqual(answers[2]["applied_rules"], [])
        for answer, phrase, total in zip(answers, ("东区含线上", "东区不含线上", "无自定义规则"), (35, 12, 35)):
            with open(answer["csv"], encoding="utf-8-sig", newline="") as exported:
                row, = csv.DictReader(exported)
                self.assertEqual(float(row["total"]), total)
            self.assertIn(phrase, answer["answer"])
            self.assertIn(str(total), answer["answer"])
            self.assertEqual("online='否'" in answer["sql"], total == 12)
            self.assertEqual(answer["used_sources"][0]["source_id"], engine_id)
        self.assertEqual(bridge.api(api_path), before)
        self.assertEqual((await self.http("GET", "/admin/scopes/global/rules"))["rules"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
