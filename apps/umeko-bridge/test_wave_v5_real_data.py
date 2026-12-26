"""v0.5.0 real-data acceptance checks.

The tests in this module deliberately use a loopback OpenAI-compatible server.
They never contact a paid provider.  The small contract checks run without an
embedding model, while the bridge integration is skipped when the local model
fixture is unavailable.  Real CSV files are imported through the normal bridge
source route and the expected row counts are calculated independently with the
standard library / SQLite.

Run from ``apps/umeko-bridge`` with::

    python -m unittest test_wave_v5_real_data

Set ``UMEKO_V5_REAL_PACK`` to use another checked-out copy of the real data
pack.  The default is the shared path from the v0.5 contract.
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


PACK = Path(os.environ.get(
    "UMEKO_V5_REAL_PACK",
    r"C:\DSRuns\umeko-database\real-csv-pack\pack",
))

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
}


def available_real_files() -> dict[str, Path]:
    return {name: path for name, path in REAL_FILES.items() if path.is_file()}


def csv_row_count(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        next(rows, None)
        return sum(1 for row in rows if any(value.strip() for value in row))


def independent_sqlite_count(path: Path) -> tuple[str, int]:
    """Build a throw-away SQLite copy and return its only table and count."""
    from ingest import convert

    with tempfile.TemporaryDirectory(prefix="umeko-v5-groundtruth-") as folder:
        target = Path(folder) / "groundtruth.sqlite"
        tables = convert(path, target)
        if len(tables) != 1:
            raise AssertionError(f"expected one CSV table for {path.name}: {tables}")
        table = tables[0]
        with closing(sqlite3.connect(target)) as db:
            count = db.execute(f'SELECT COUNT(*) FROM "{table.replace(chr(34), chr(34) * 2)}"').fetchone()[0]
        return table, int(count)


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

        if "ping" in names:
            calls = [{"name": "ping", "args": {"ok": True}}]
        elif getattr(self.server, "clarify", False) and "ask_user" in names and "ask_user" not in called:
            calls = [{"name": "ask_user", "args": {
                "question": "请选择统计口径", "why_it_matters": "不同日期口径会产生不同结果",
                "options": [
                    {"title": "订单日期", "description": "按订单日期统计"},
                    {"title": "发货日期", "description": "按发货日期统计"},
                ],
            }}]
        elif "run_sql" in names and "run_sql" not in called:
            schema = next((tool.get("function", {}).get("parameters", {})
                           for tool in tools if tool.get("function", {}).get("name") == "run_sql"), {})
            ids = list(schema.get("properties", {}).get("db_id", {}).get("enum", []))
            ids = ids or list(getattr(self.server, "source_ids", []))
            # One run may contain the five Northwind sources.  Keep one SQL
            # call per permitted source so the engine produces one frame per
            # source and can exercise the multi-source contract.
            for source_id in ids:
                sql = getattr(self.server, "sql_by_source", {}).get(source_id)
                if sql:
                    calls.append({"name": "run_sql", "args": {"db_id": source_id, "sql": sql}})
            if not calls:
                calls = [{"name": "run_sql", "args": {"db_id": ids[0] if ids else "", "sql": "SELECT 1 AS value"}}]
        else:
            calls = [{"name": "finish", "args": {
                "answer_markdown": "回环服务器已完成真实 SQLite 查询。",
                "followups": ["请继续按地区拆分结果"],
                "chart": {"kind": "bar", "x": "table", "y": "row_count"},
            }}]

        tool_calls = [{
            "index": index,
            "id": f"v5_call_{index}",
            "type": "function",
            "function": {"name": item["name"],
                         "arguments": json.dumps(item["args"], ensure_ascii=False)},
        } for index, item in enumerate(calls)]
        payloads = [({"role": "assistant", "tool_calls": tool_calls}, None), ({}, "tool_calls")]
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

    def test_real_pack_contains_the_five_required_datasets(self):
        files = available_real_files()
        required = {"superstore", "categories", "china_banks", "world_co2", "netflix"}
        self.assertTrue(required <= files.keys(), sorted(files))
        for name in required:
            table, sqlite_count = independent_sqlite_count(files[name])
            self.assertTrue(table)
            self.assertEqual(sqlite_count, csv_row_count(files[name]), name)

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
        self.fake.source_ids.append(engine_id)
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
        northwind = []
        for name in ("categories", "customers", "order_details", "orders", "products"):
            table, _ = independent_sqlite_count(files[name])
            sid, _ = await self._import(files[name], table)
            northwind.append(sid)
        answer = await self.service.perform(self.settings, "ask",
            {"question": "统计 Northwind 五张表", "sources": northwind,
             "delivery": "progressive", "request_id": "v5-northwind"},
            asyncio.Event(), documents.SID)
        self.assertNotEqual(answer.get("status"), "error", answer)
        self.assertEqual(set(answer.get("source_ids", [])), set(northwind), answer)
        self.assertGreaterEqual(len(answer.get("sql_frames", [])), 5, answer)

    async def test_progressive_clarification_and_v5_admin_reads(self):
        files = available_real_files()
        table, _ = independent_sqlite_count(files["superstore"])
        sid, _ = await self._import(files["superstore"], table)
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
        self.assertIn("number_check", resumed)
        self.assertIn("warnings", resumed)
        self.assertIn("main_frame_id", resumed)
        self.assertIn("revision", resumed)
        synonym = await self.http("POST", f"/admin/sessions/{documents.SID}/synonyms",
                                 logical_source_id=sid, table_name=table,
                                 column_name="", synonym="订单", canonical="orders")
        self.assertTrue(synonym.get("id"), synonym)
        example = await self.http("POST", f"/admin/sessions/{documents.SID}/examples",
                                 logical_source_id=sid, question="订单行数", sql=f'SELECT COUNT(*) FROM "{table}"',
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
        before = len(self.fake.calls)
        overlay_answer = await self.service.perform(self.settings, "ask",
            {"question": "再次统计订单行数", "sources": [sid]},
            asyncio.Event(), documents.SID)
        self.assertNotEqual(overlay_answer.get("status"), "error", overlay_answer)
        context = json.dumps(self.fake.calls[before:], ensure_ascii=False)
        self.assertIn("SELECT COUNT", context.upper())
        self.assertIn("订单", context)
        self.assertNotIn("hidden_overlay_value", context)
        await self.http("DELETE", f"/admin/sessions/{documents.SID}/synonyms/{synonym['id']}")
        await self.http("DELETE", f"/admin/sessions/{documents.SID}/examples/{example['id']}")
        await self.http("DELETE", f"/admin/sessions/{documents.SID}/examples/{hidden_example['id']}")
        diagnosis = await self.http("GET", f"/admin/sessions/{documents.SID}/runs/{rid}/diagnosis")
        self.assertIsInstance(diagnosis, dict)

    async def test_sqlite_snapshot_is_managed_and_original_survives_purge(self):
        with tempfile.TemporaryDirectory(prefix="umeko-v5-real-sqlite-") as folder:
            original_path = Path(folder) / "real.sqlite3"
            with sqlite3.connect(original_path) as db:
                db.execute("CREATE TABLE orders(id INTEGER PRIMARY KEY, amount REAL)")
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
            self.assertNotEqual(row.get("path"), str(original_path))
            engine_id = row.get("engine_id")
            self.fake.source_ids = [engine_id]
            self.fake.sql_by_source = {engine_id: 'SELECT SUM(amount) AS total FROM "orders"'}
            answer = await self.service.perform(self.settings, "ask",
                {"question": "SQLite 订单总额", "sources": [source_id]},
                asyncio.Event(), documents.SID)
            self.assertNotEqual(answer.get("status"), "error", answer)
            frame = (answer.get("sql_frames") or [{}])[0]
            frame_data = self.service.bridge.api(f"/runs/{answer['run_id']}/frames/{frame['frame_id']}")
            self.assertAlmostEqual(float((frame_data.get("rows") or [[None]])[0][0]), 30.75, places=6)
            await self.http("DELETE", f"/admin/sessions/{documents.SID}/sources/{source_id}")
            self.assertTrue(original_path.is_file())
            self.assertEqual(original_path.read_bytes(), original_bytes)


if __name__ == "__main__":
    unittest.main()
