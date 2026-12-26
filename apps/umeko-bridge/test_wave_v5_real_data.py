"""v0.5.0 real-data acceptance checks.

The tests in this module deliberately use a loopback OpenAI-compatible server.
They never contact a paid provider.  The small contract checks run without an
embedding model, while the bridge integration is skipped when the local model
fixture is unavailable.  Real CSV files are imported through the normal bridge
source route and the expected row counts are calculated independently with the
standard library / SQLite.

Run from ``apps/umeko-bridge`` with::

    python -m unittest test_wave_v5_real_data

Set ``UMEKO_REAL_CSV_PACK`` to the real data pack to enable CSV tests.
"""
from __future__ import annotations

import asyncio
import csv
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import test_wave_documents as documents


PACK = Path(os.environ["UMEKO_REAL_CSV_PACK"]) if os.environ.get("UMEKO_REAL_CSV_PACK") else None

REAL_FILES = {
    "superstore": PACK / "01_superstore" / "superstore_orders.csv",
    "categories": PACK / "02_northwind_multitable" / "categories.csv",
    "customers": PACK / "02_northwind_multitable" / "customers.csv",
    "order_details": PACK / "02_northwind_multitable" / "order_details.csv",
    "orders": PACK / "02_northwind_multitable" / "orders.csv",
    "products": PACK / "02_northwind_multitable" / "products.csv",
    "china_banks": PACK / "03_china_banks_2025" / "china_banks_2025_summary.csv",
    "world_co2": PACK / "04_world_co2_energy" / "world_co2_energy_2015_2023.csv",
    "netflix": PACK / "05_netflix_titles" / "netflix_titles.csv",
} if PACK else {}


def available_real_files() -> dict[str, Path]:
    return {name: path for name, path in REAL_FILES.items() if path.is_file()}


def independent_sqlite_count(path: Path) -> tuple[str, int]:
    """Load CSV records independently of the production importer for COUNT(*)."""
    with path.open("r", encoding="utf-8-sig", newline="") as stream, closing(sqlite3.connect(":memory:")) as db:
        rows = csv.reader(stream)
        next(rows)
        db.execute("CREATE TABLE reference_rows(record TEXT)")
        db.executemany("INSERT INTO reference_rows VALUES (?)",
                       ((json.dumps(row),) for row in rows if any(cell.strip() for cell in row)))
        return path.stem, db.execute("SELECT COUNT(*) FROM reference_rows").fetchone()[0]


class V5LoopbackChat(BaseHTTPRequestHandler):
    """Deterministic tool-calling model for real bridge runs."""

    def log_message(self, *_args):
        return

    def do_POST(self):  # noqa: N802 - stdlib HTTP handler API
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        self.server.calls.append(request)
        messages = request.get("messages", [])
        tools = request.get("tools", [])
        called = [call.get("function", {}).get("name")
                  for message in messages for call in message.get("tool_calls", [])]
        names = {tool.get("function", {}).get("name") for tool in tools}
        calls: list[dict] = []

        server = self.server
        ids = server.source_ids
        sql = server.sql_by_source
        text = getattr(server, "answer", "The query returned the requested result.")
        if "ping" in names:
            calls = [{"name": "ping", "args": {"ok": True}}]
        elif "submit_number_check" in names:
            checks = []
            if "21600" in text:
                start = text.index("21600")
                checks.append(dict(shown="21600", start=start, end=start+5, verdict="correct",
                                   explanation="10800 times two", expressions=["10800*2"]))
            calls = [{"name": "submit_number_check", "args": {
                "answer_markdown": text, "checks": checks, "changes": []}}]
        elif "finish" not in names:
            # Wordsmith and auxiliary prompts use a plain text response.
            time.sleep(.4)
        elif getattr(server, "overlay", False) and "get_examples" not in called:
            calls = [{"name": "get_examples", "args": {"db_id": ids[0], "question": "订单行数", "top_k": 1}}]
        elif "run_sql" not in called:
            calls = [{"name": "run_sql", "args": {"db_id": i, "sql": sql[i]}} for i in ids]
        elif server.clarify and "ask_user" not in called:
            calls = [{"name": "ask_user", "args": {
                "question": "请选择统计口径", "why_it_matters": "日期列不同",
                "evidence_frame_id": "f01",
                "options": [{"title": "订单日期", "description": "按订单日期统计"},
                            {"title": "发货日期", "description": "按发货日期统计"}]}}]
        elif "submit_final_sql" not in called:
            calls = [{"name": "submit_final_sql", "args": {"db_id": ids[0], "sql": sql[ids[0]]}}]
        else:
            calls = [{"name": "finish", "args": {
                "answer_markdown": text, "followups": ["按地区分别统计有多少笔订单？"],
                "chart": {"kind": "table"}}}]
        tool_calls = [{
            "index": index,
            "id": f"v5_call_{len(called)}_{index}",
            "type": "function",
            "function": {"name": item["name"],
                         "arguments": json.dumps(item["args"], ensure_ascii=False)},
        } for index, item in enumerate(calls)]
        payloads = [({"role": "assistant", "tool_calls": tool_calls}, None), ({}, "tool_calls")]
        if not calls:
            payloads = [({"role": "assistant", "content": text}, None), ({}, "stop")]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for delta, reason in payloads:
            payload = {"id": "v5-loopback", "model": "offline",
                       "object": "chat.completion.chunk",
                       "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
            self.wfile.write(("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")


class RealPackContractTests(unittest.TestCase):
    """Cheap checks which keep the real-data assumptions explicit."""

    def test_unset_csv_pack_disables_csv_fixtures(self):
        import runpy
        with patch.dict(os.environ):
            os.environ.pop("UMEKO_REAL_CSV_PACK", None)
            module = runpy.run_path(__file__)
        self.assertEqual(module["available_real_files"](), {})
        self.assertTrue(module["RealCSVStress"].__unittest_skip__)
        self.assertTrue(module["RealPackContractTests"].test_real_pack_contains_the_five_required_datasets.__unittest_skip__)

    @unittest.skipUnless(PACK, "UMEKO_REAL_CSV_PACK is unset")
    def test_real_pack_contains_the_five_required_datasets(self):
        files = available_real_files()
        from ingest import convert
        self.assertEqual(files.keys(), REAL_FILES.keys())
        with tempfile.TemporaryDirectory() as tmp:
            for name, path in files.items():
                table, count = independent_sqlite_count(path)
                target = Path(tmp) / (name + ".sqlite")
                self.assertEqual(convert(path, target), [table])
                with closing(sqlite3.connect(target)) as db:
                    self.assertEqual(db.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0], count)
                print(f"ground truth {name}={count}")

    def test_real_generated_sqlite_snapshot_has_expected_rows(self):
        with tempfile.TemporaryDirectory(prefix="umeko-v5-snapshot-") as folder:
            path = Path(folder) / "northwind.sqlite"
            with closing(sqlite3.connect(path)) as db:
                db.execute("CREATE TABLE orders(id INTEGER PRIMARY KEY, amount REAL)")
                db.executemany("INSERT INTO orders(amount) VALUES (?)", [(1.25,), (2.5,)])
                db.commit()
            original = path.read_bytes()
            with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as source, \
                    closing(sqlite3.connect(Path(folder) / "managed.sqlite")) as managed:
                source.backup(managed)
            self.assertEqual(path.read_bytes(), original)
            with closing(sqlite3.connect(Path(folder) / "managed.sqlite")) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM orders").fetchone()[0], 2)


@unittest.skipUnless(os.environ.get("RUBIK_WEIGHTS") and available_real_files(),
                     "RUBIK_WEIGHTS and the v0.5 real CSV pack are required")
class RealCSVStress(unittest.IsolatedAsyncioTestCase):
    """End-to-end bridge checks over all five real CSV dataset families."""

    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.home = self.root / "home"
        self.enterContext(patch.dict(os.environ, RUBIK_HOME=str(self.home),
                                     RUBIK_EMBED_MODEL="bge-base-zh-v1.5",
                                     RUBIK_ANSWER_NUMBER_FEEDBACK="1",
                                     RUBIK_ANSWER_NUMBER_CHECKER="1"))
        self.fake = ThreadingHTTPServer(("127.0.0.1", 0), V5LoopbackChat)
        self.addCleanup(self.fake.server_close)
        self.addCleanup(self.fake.shutdown)
        self.fake.calls, self.fake.source_ids = [], []
        self.fake.sql_by_source, self.fake.clarify = {}, False
        threading.Thread(target=self.fake.serve_forever, daemon=True).start()
        self.settings = (f"http://127.0.0.1:{self.fake.server_port}/v1", "local", "offline")
        await documents.Documents.start_daemon(self)
        await documents.Documents.register(self)
        self.fake.RequestHandlerClass = V5LoopbackChat

    async def http(self, method, route, **payload):
        response = await self.client.request(method, route, json=payload)
        self.assertTrue(response.is_success,
                        (method, route, response.status_code, response.text))
        return response.json()

    async def _import(self, path: Path, table: str):
        source = await self.http("POST", "/admin/scopes/global/sources", path=str(path))
        source_id = source.get("source_id")
        self.assertTrue(source_id, source)
        deadline = time.monotonic() + 300
        row = None
        while time.monotonic() < deadline:
            listed = await self.http("GET", "/admin/scopes/global/sources")
            row = next((item for item in listed.get("sources", [])
                        if item.get("source_id") == source_id), None)
            if row and row.get("state") == "ready":
                break
            if row and row.get("state") == "failed":
                self.fail(f"source import failed: {row}")
            await asyncio.sleep(.5)
        self.assertEqual((row or {}).get("state"), "ready", row)
        engine_id = row.get("engine_id")
        self.assertTrue(engine_id, row)
        self.fake.source_ids = [engine_id]
        self.fake.sql_by_source[engine_id] = f'SELECT COUNT(*) AS row_count FROM "{table}"'
        return source_id, engine_id

    async def test_real_five_csv_answers_and_multi_source_northwind(self):
        files = available_real_files()
        selected = {
            "superstore": files["superstore"],
            "china_banks": files["china_banks"],
            "world_co2": files["world_co2"],
            "netflix": files["netflix"],
        }
        logical = []
        for name, path in selected.items():
            table, expected = independent_sqlite_count(path)
            sid, _ = await self._import(path, table)
            self.fake.answer = f"The exact number of records in this dataset is {expected}."
            logical.append((sid, expected))
            answer = await self.service.perform(self.settings, "ask",
                {"question": f"统计 {name} 的行数", "sources": [sid],
                 "delivery": "progressive", "request_id": f"v5-{name}"},
                asyncio.Event(), documents.SID)
            self.assertNotEqual(answer.get("status"), "error", answer)
            self.assertTrue(answer.get("run_id"), answer)
            self.assertTrue(answer.get("sql_frames"), answer)
            self.assertEqual(answer.get("row_count"), 1, answer)
            frame = answer["sql_frames"][0]
            self.assertIn("COUNT", frame.get("sql", "").upper())
            frame_data = self.service.bridge.api(f"/runs/{answer['run_id']}/frames/{frame['frame_id']}")
            rows = frame_data.get("rows") or []
            self.assertEqual(int(rows[0][0]), expected, (name, rows, expected))
            self.assertIn("followups", answer)
            self.assertIn("chart", answer)
            provenance = self.service.bridge.api(
                f"/runs/{answer['run_id']}/number-provenance")
            self.assertIsInstance(provenance, dict)

        # Northwind is intentionally imported as separate logical sources and
        # asked in one run to exercise the multi-table source policy.
        northwind, counts = [], {}
        for name in ("categories", "customers", "order_details", "orders", "products"):
            table, expected = independent_sqlite_count(files[name])
            sid, eid = await self._import(files[name], table)
            counts[eid] = expected
            northwind.append(sid)
        self.fake.source_ids = list(counts)
        self.fake.answer = "The five tables are shown separately."
        answer = await self.service.perform(self.settings, "ask",
            {"question": "统计 Northwind 五张表", "sources": northwind,
             "delivery": "progressive", "request_id": "v5-northwind"},
            asyncio.Event(), documents.SID)
        self.assertNotEqual(answer.get("status"), "error", answer)
        self.assertEqual(set(answer.get("source_ids", [])), set(northwind), answer)
        self.assertGreaterEqual(len(answer.get("sql_frames", [])), 5, answer)
        actual = {}
        for frame in answer["sql_frames"]:
            page = await self.http("GET", f"/admin/sessions/{documents.SID}/runs/{answer['run_id']}/frames/{frame['frame_id']}")
            actual[frame["engine_id"]] = int(page["rows"][0][0])
        self.assertEqual(actual, counts)

    async def test_progressive_clarification_and_v5_admin_reads(self):
        files = available_real_files()
        table, _ = independent_sqlite_count(files["superstore"])
        sid, _ = await self._import(files["superstore"], table)
        self.fake.answer = "The order count doubled would be 21600."
        self.fake.clarify = True
        suspended = await self.service.perform(self.settings, "ask",
            {"question": "需要选择日期口径", "sources": [sid],
             "delivery": "progressive", "request_id": "v5-clarify"},
            asyncio.Event(), documents.SID)
        self.assertEqual(suspended.get("status"), "clarify", suspended)
        rid = suspended.get("run_id")
        self.assertTrue(rid)
        snap = await self.http("GET", f"/admin/sessions/{documents.SID}/runs/{rid}")
        self.assertEqual(snap.get("run_id"), rid)
        self.assertIn(snap.get("status"), {"suspended", "done", "running"})
        clarification = snap.get("clarification") or suspended.get("clarification") or {}
        self.assertTrue(clarification.get("options"), clarification)
        self.assertTrue(all(item.get("id", "").startswith("opt_")
                            for item in clarification["options"]))
        self.assertTrue(clarification.get("allow_custom"))
        self.assertEqual(clarification["evidence_preview"]["rows"], [["10800"]])
        active = await self.http("GET", f"/admin/sessions/{documents.SID}/runs/active")
        self.assertTrue(any(row.get("run_id") == rid for row in active.get("runs", active if isinstance(active, list) else [])))
        events = await self.client.get(f"/admin/sessions/{documents.SID}/runs/{rid}/events?after=0")
        self.assertIn(events.status_code, (200, 204))
        event_types = {line.removeprefix("event: ").strip()
                       for line in events.text.splitlines() if line.startswith("event:")}
        self.assertTrue({"run.started", "stage.changed", "clarification.required"} <= event_types,
                        (event_types, events.text[:1000]))
        self.fake.clarify = False
        resumed_response = await self.client.post(
            f"/admin/sessions/{documents.SID}/runs/{rid}/resume",
            json={"choice": clarification["options"][0]["title"]},
        )
        self.assertTrue(resumed_response.is_success, resumed_response.text)
        resumed = resumed_response.json()
        self.assertNotEqual(resumed.get("status"), "error", resumed)
        final_rid = resumed.get("run_id", rid)
        base = f"/admin/sessions/{documents.SID}"
        parent = await self.http("GET", f"{base}/runs/{rid}")
        self.assertEqual((parent["status"], parent["resumed_run_id"], parent["clarification"]),
                         ("resumed", final_rid, None))
        again = await self.client.post(f"{base}/runs/{rid}/resume", json={"choice": "same"})
        self.assertEqual((again.status_code, again.json()["error"]), (409, "not_suspended"))
        child = await self.http("GET", f"{base}/runs/{final_rid}")
        self.assertEqual(child["question"], "需要选择日期口径")
        history = await self.http("GET", f"{base}/history")
        self.assertEqual(next(r["question"] for r in history["items"] if r["run_id"] == final_rid),
                         child["question"])
        frame = next((item for item in resumed.get("sql_frames", []) if item.get("frame_id")), None)
        if frame:
            preview = await self.client.get(
                f"/admin/sessions/{documents.SID}/runs/{final_rid}/frames/{frame['frame_id']}",
                params={"offset": 0, "limit": 10},
            )
            self.assertTrue(preview.is_success, preview.text)
            body = preview.json()
            self.assertEqual(body.get("frame_id"), frame["frame_id"])
            self.assertLessEqual(body.get("preview_row_count", 0), 10)
            self.assertTrue({"columns", "rows", "offset", "limit", "row_count",
                             "preview_row_count", "total_available_rows", "truncated",
                             "row_limit_reached", "payload_limit_reached"} <= body.keys(), body)
            if body.get("rows") and body["rows"][0]:
                self.assertIsInstance(body["rows"][0][0], (str, type(None)))
        events = await self.client.get(f"/admin/sessions/{documents.SID}/runs/{final_rid}/events")
        stream = [json.loads(line[6:]) for line in events.text.splitlines() if line.startswith("data: ")]
        stages = [e["payload"]["stage"] for e in stream if e["type"] == "stage.changed"]
        self.assertIn("executing_sql", stages)
        answers = [e for e in stream if e["type"].startswith("answer.")]
        self.assertEqual([e["type"] for e in answers], ["answer.ready", "answer.updated"])
        initial, final = (e["payload"] for e in answers)
        self.assertLess(initial["revision"], final["revision"])
        self.assertTrue(initial["auxiliary_pending"])
        self.assertFalse(final["auxiliary_pending"])
        self.assertTrue(final["followups"])
        self.assertEqual(final["chart"]["kind"], "table")
        self.assertIsNotNone(final["number_check"], final)
        self.assertIn("number_check", resumed)
        self.assertIn("warnings", resumed)
        self.assertIn("main_frame_id", resumed)
        self.assertIn("revision", resumed)
        synonym = await self.http("POST", f"/admin/sessions/{documents.SID}/synonyms",
                                 logical_source_id=sid, table_name=table,
                                 column_name="", synonym="订单", canonical="orders")
        self.assertTrue(synonym.get("id"), synonym)
        example = await self.http("POST", f"/admin/sessions/{documents.SID}/examples",
                                 logical_source_id=sid, question="知识样例唯一标记", sql=f'SELECT COUNT(*) FROM "{table}"',
                                 referenced_tables=[table], notes="v5 real-data", verified_by_user=True)
        self.assertTrue(example.get("id"), example)
        library = await self.http("GET", f"/admin/sessions/{documents.SID}/library")
        self.assertTrue(library.get("synonyms"), library)
        self.assertTrue(library.get("examples"), library)
        hidden_example = await self.http(
            "POST", f"/admin/sessions/{documents.SID}/examples",
            logical_source_id="src_" + "f" * 16, question="不可见问题",
            sql="SELECT hidden_overlay_value", referenced_tables=["denied_table"],
            verified_by_user=True)
        self.fake.overlay = True
        before = len(self.fake.calls)
        overlay_answer = await self.service.perform(self.settings, "ask",
            {"question": "再次统计订单行数", "sources": [sid]},
            asyncio.Event(), documents.SID)
        self.assertNotEqual(overlay_answer.get("status"), "error", overlay_answer)
        context = json.dumps(self.fake.calls[before:], ensure_ascii=False)
        self.assertIn("SELECT COUNT", context.upper())
        self.assertIn("active_run_synonyms", context)
        self.assertIn("知识样例唯一标记", context)
        self.assertTrue(overlay_answer.get("csv"), overlay_answer)
        self.assertFalse(overlay_answer["auxiliary_pending"])
        self.assertNotIn("hidden_overlay_value", context)
        for resource, item in (("synonyms", synonym), ("examples", example)):
            url = f"{base}/{resource}/{item['id']}"
            current = item["revision"]
            for kwargs in (dict(params={"revision": current + 1}),
                           dict(params={"revision": current}, json={"revision": current + 1})):
                response = await self.client.request("DELETE", url, **kwargs)
                self.assertEqual((response.status_code, response.json()["error_code"]), (409, "knowledge_conflict"))
        await self.http("DELETE", f"/admin/sessions/{documents.SID}/synonyms/{synonym['id']}")
        await self.http("DELETE", f"/admin/sessions/{documents.SID}/examples/{example['id']}")
        await self.http("DELETE", f"/admin/sessions/{documents.SID}/examples/{hidden_example['id']}")
        before = len(self.fake.calls)
        diagnosis = await self.http("GET", f"/admin/sessions/{documents.SID}/runs/{final_rid}/diagnosis")
        self.assertIsInstance(diagnosis, dict)
        self.assertEqual(len(self.fake.calls), before)

    async def test_sqlite_snapshot_is_managed_and_original_survives_purge(self):
        with tempfile.TemporaryDirectory(prefix="umeko-v5-real-sqlite-") as folder:
            original_path = Path(folder) / "real.sqlite3"
            with closing(sqlite3.connect(original_path)) as db:
                db.execute("CREATE TABLE orders(id INTEGER PRIMARY KEY, amount REAL)")
                db.execute("CREATE TABLE private_costs(cost INTEGER)")
                db.execute("INSERT INTO private_costs VALUES (123)")
                db.executemany("INSERT INTO orders(amount) VALUES (?)", [(10.5,), (20.25,)])
                db.commit()
            original_bytes = original_path.read_bytes()
            source = await self.http("POST", "/admin/sessions/" + documents.SID + "/sources",
                                     path=str(original_path), name="managed-real-snapshot")
            source_id = source.get("source_id")
            self.assertTrue(source_id, source)
            deadline = time.monotonic() + 180
            row = None
            while time.monotonic() < deadline:
                listed = await self.http("GET", "/admin/sessions/" + documents.SID + "/sources")
                row = next((item for item in listed.get("sources", [])
                            if item.get("source_id") == source_id), None)
                if row and row.get("state") in {"ready", "failed"}:
                    break
                await asyncio.sleep(.25)
            self.assertEqual((row or {}).get("state"), "ready", row)
            eid = row["engine_id"]
            self.fake.source_ids = [eid]
            self.fake.sql_by_source[eid] = "SELECT SUM(amount) AS total FROM orders"
            with closing(sqlite3.connect(original_path.as_uri()+"?mode=ro", uri=True)) as db:
                expected = db.execute(self.fake.sql_by_source[eid]).fetchone()[0]
            self.fake.answer = f"The total order amount is {expected}."
            result = await self.service.perform(self.settings, "ask",
                dict(question="订单合计", source=source_id), asyncio.Event(), documents.SID)
            self.assertTrue(result.get("csv"), result)
            with open(result["csv"], encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(float(list(csv.reader(stream))[1][0]), expected)
            bridge = self.service.bridge
            session = bridge.state["sessions"][documents.SID]
            self.fake.overlay = True
            before = len(self.fake.calls)
            common = dict(source_id=eid, revision=1, verified_by_user=True)
            payload = dict(project_id=session["project_id"], source_ids=[eid],
                           chat_model_id=session["runs"][result["run_id"]]["chat_model_id"],
                           question="统计订单金额", table_policy={eid: dict(mode="listed", allow=["orders"])},
                           run_synonyms=[
                               dict(common, id="hidden", table_name="private_costs", synonym="forbidden_term", canonical="cost"),
                               dict(common, id="visible", table_name="orders", synonym="public_term", canonical="amount")],
                           run_examples=[
                               dict(common, id="bad", question="forbidden_example", sql="SELECT * FROM private_costs",
                                    referenced_tables=["orders", "private_costs"]),
                               dict(common, id="good", question="public_example", sql="SELECT SUM(amount) FROM orders",
                                    referenced_tables=["orders"])])
            job = await asyncio.to_thread(bridge.api, "/runs", payload)
            completed = await asyncio.to_thread(bridge.wait, "/runs/" + job["run_id"], ("done",))
            self.assertEqual(completed["status"], "done")
            prompt = json.dumps(self.fake.calls[before:], ensure_ascii=False)
            self.assertIn("public_term", prompt)
            self.assertIn("public_example", prompt)
            self.assertNotIn("forbidden_term", prompt)
            self.assertNotIn("forbidden_example", prompt)
            await self.http("DELETE", f"/admin/sessions/{documents.SID}/sources/{source_id}")
            self.assertTrue(original_path.is_file())
            self.assertEqual(original_path.read_bytes(), original_bytes)


if __name__ == "__main__":
    unittest.main()
