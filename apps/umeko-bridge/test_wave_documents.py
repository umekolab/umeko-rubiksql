"""Wave A integration checks using real parsers, ONNX, Chroma and loopback chat."""
import asyncio
import json
import os
from pathlib import Path
import runpy
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import httpx

REPO = Path(__file__).resolve().parents[2]


def fixtures(root):
    from docx import Document
    doc = Document()
    doc.add_heading("Travel policy", 1)
    doc.add_paragraph("Alpha travel allowance 2026年 ¥1,200")
    a = root / ("财务差旅" * 20 + ".docx")
    doc.save(a)
    b = root / "B.md"
    b.write_text("# Bravo\nTravel allowance Bravo", encoding="utf8")
    c = root / "C.pdf"
    stream = b"BT /F1 14 Tf 40 650 Td (Charlie travel allowance 1200) Tj ET\n"
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
               b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Contents 4 0 R "
               b"/Resources << /Font << /F1 5 0 R >> >> >>",
               b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"endstream",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(b"%d 0 obj\n" % i + obj + b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(b"xref\n0 6\n0000000000 65535 f \n")
    for offset in offsets:
        pdf.extend(b"%010d 00000 n \n" % offset)
    pdf.extend(b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref)
    c.write_bytes(pdf)
    return a, b, c


class Packaging(unittest.TestCase):
    def test_no_pillow(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, _, c = fixtures(Path(tmp))
            subprocess.run([sys.executable, "-c", """
import sys
class Block:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] == 'PIL':
            raise ImportError(fullname)
sys.meta_path.insert(0, Block())
from pathlib import Path
from rubik_engine.documents.parsing import parse_file, _pdfium_text
a, c = map(Path, sys.argv[1:])
assert 'Alpha' in parse_file(a)[0].text
assert 'Charlie' in parse_file(c)[0].text
assert 'Charlie' in _pdfium_text(c, 0)
""", str(a), str(c)], check=True, stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def test_manifest(self):
        import contract
        bundle = runpy.run_path(str(REPO / "packaging/bundle.py"))
        self.assertEqual(bundle["ENGINE_PATH"], {"engine": "rubik/rubik.exe"})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dist/rubik"
            root.mkdir(parents=True)
            bundle["write_capabilities"](REPO / "apps", root)
            self.assertEqual(json.loads((root / "capabilities.json").read_text()), dict(
                bridge_version="0.5.0", protocol_version=5, capabilities=contract.CAPABILITIES,
                document_formats=contract.DOCUMENT_FORMATS))
        spec = Path(__file__).with_name("rubik.spec").read_text()
        excluded = spec.split("excludes=")[1].split("]")[0] + spec.split("excluded_distributions =")[1]
        inventory = (REPO / "packaging/inventory.py").read_text()
        for text in (excluded.lower(), inventory.lower()):
            for name in ("pil", "pillow"):
                self.assertIn(f'"{name}"', text)
            for name in ("docx", "python_docx", "lxml", "pdfplumber", "pdfminer",
                         "pdfminer_six", "pypdfium2", "pypdfium2_raw"):
                self.assertNotIn(f'"{name}"', text)



SID = "abcabcabcabc"
OTHER = "defdefdefdef"
PROJECT = "123123123123"
BASE = f"/admin/sessions/{SID}"
PROJ = f"/admin/scopes/{PROJECT}"


def chat_handler():
    from http.server import BaseHTTPRequestHandler
    import re

    class Chat(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.calls.append(req)
            messages = req["messages"]
            calls = [c["function"]["name"] for msg in messages for c in msg.get("tool_calls", [])]
            tools = [m["content"] for m in messages if m["role"] == "tool"]
            if any(t["function"]["name"] == "ping" for t in req.get("tools", [])):
                name, args = "ping", dict(ok=True)
            elif getattr(self.server, "mixed", False):
                if not calls:
                    name, args = "search_documents", dict(query="travel allowance")
                elif len(calls) in (1, 2):
                    name = "search_documents"
                    args = dict(query="travel allowance", collection=self.server.excluded[len(calls) - 1])
                else:
                    name = "ask_user"
                    args = dict(question="Which year?", why_it_matters="Dates differ",
                                options=[dict(title=y, description=y) for y in ("2025", "2026")])
            elif self.server.clarify:
                name = "ask_user"
                args = dict(question="Which year?", why_it_matters="Dates differ",
                            options=[dict(title=y, description=y) for y in ("2025", "2026")])
            elif not calls:
                name, args = "search_documents", dict(query="travel allowance")
            elif calls == ["search_documents"]:
                name = "read_document"
                args = dict(doc_id=self.server.doc_id)
            else:
                name = "finish"
                result = tools[-1] if tools else ""
                chunk = re.search(r'"chunk_id"\s*:\s*"([^"]+)"', result)
                args = dict(answer_markdown="2026年 ¥1,200 [1]", referenced_rule_ids=[self.server.rule_id],
                            citations=[dict(number=1, doc_id=self.server.doc_id,
                                            chunk_id=chunk[1] if chunk else "", quote="2026年 ¥1,200")])
            tool = dict(index=0, id=f"call_{len(calls)}", type="function",
                        function=dict(name=name, arguments=json.dumps(args)))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta, reason in [({"role": "assistant", "tool_calls": [tool]}, None), ({}, "tool_calls")]:
                out = dict(id="chatcmpl-doc", model="offline", object="chat.completion.chunk",
                           choices=[dict(index=0, delta=delta, finish_reason=reason)])
                self.wfile.write(("data: " + json.dumps(out) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
    return Chat


@unittest.skipUnless(os.environ.get("RUBIK_WEIGHTS"), "RUBIK_WEIGHTS")
class Documents(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from http.server import ThreadingHTTPServer
        import shared
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.home = self.root / "home"
        self.enterContext(patch.dict(os.environ, RUBIK_HOME=str(self.home),
                                     RUBIK_EMBED_MODEL="bge-base-zh-v1.5",
                                     RUBIK_ANSWER_NUMBER_FEEDBACK="1", RUBIK_ANSWER_NUMBER_CHECKER="1"))
        self.a, self.b, self.c = fixtures(self.root)
        self.fake = fake = ThreadingHTTPServer(("127.0.0.1", 0), chat_handler())
        self.addCleanup(fake.server_close)
        self.addCleanup(fake.shutdown)
        fake.calls, fake.clarify, fake.rule_id = [], False, ""
        threading.Thread(target=fake.serve_forever, daemon=True).start()
        self.settings = (f"http://127.0.0.1:{fake.server_port}/v1", "local", "offline")
        await Documents.start_daemon(self)
        if self._testMethodName not in {"test_admin_and_cold_reads", "test_first_request_conversion"}:
            await self.register()

    async def start_daemon(self):
        import shared
        self.service = shared.Service(host_managed=True, admin_token="local-admin")
        self.addCleanup(lambda service=self.service: service.bridge and service.bridge.close())

        async def capture(server, sockets):
            self.app = server.config.app
            for sock in sockets:
                sock.close()

        with patch("shared._read_admin_token", return_value="local-admin"), \
             patch("shared.Service", return_value=self.service), patch("uvicorn.Server.serve", capture):
            await shared.daemon(True)
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://127.0.0.1",
            headers={"Authorization": "Bearer local-admin"}))

    async def register(self):
        for sid in (SID, OTHER):
            await self.http("POST", "/admin/sessions", session_id=sid, token=os.urandom(32).hex(),
                            read_scopes=[dict(kind="global", id="global"), dict(kind="project", id=PROJECT)])

    async def http(self, method, route, **payload):
        r = await self.client.request(method, route, json=payload)
        self.assertTrue(r.is_success, (method, route, r.status_code, r.text))
        return r.json()

    async def upload(self, path, base=BASE, **kwargs):
        return await self.http("POST", base + "/documents", path=str(path), **kwargs)

    async def ask(self, sid=SID, **kwargs):
        return await self.service.perform(self.settings, "ask",
                                          dict(question="travel allowance?", **kwargs), asyncio.Event(), sid)

    async def test_admin_and_cold_reads(self):
        import contract
        health = await self.http("GET", "/health")
        self.assertEqual(health["protocol_version"], 5)
        self.assertEqual(health["document_formats"], contract.DOCUMENT_FORMATS)
        self.assertEqual(health["capabilities"], contract.CAPABILITIES)
        self.assertNotIn("capabilities", await self.http("GET", "/health?live=1"))
        rule = await self.http("POST", BASE + "/rules", title="R", content="test", logical_source_id="src_" + "1"*16)
        for path in ("rules", "documents", "library"):
            result = await self.http("GET", BASE + "/" + path)
            if path != "documents":
                self.assertEqual(result["rules"][0]["id"], rule["id"])
        self.assertIsNone(self.service.bridge)
        await self.register()
        route = BASE + "/rules/" + rule["id"]
        updated = await self.http("PUT", route, logical_source_id=None, content="changed")
        self.assertIsNone(updated["logical_source_id"])
        self.assertEqual(updated["content"], "changed")
        await self.http("DELETE", route)
        sheet = self.root / "bad.csv"
        sheet.write_text("name,amount", encoding="utf8")
        error = await self.client.post(BASE + "/documents", json=dict(path=str(sheet), format="txt"))
        self.assertEqual(error.status_code, 400)
        doc = await self.upload(self.b, logical_source_id="src_" + "1"*16)
        route = BASE + "/documents/" + doc["id"]
        updated = await self.http("PUT", route, path=str(self.a), logical_source_id=None)
        self.assertIsNone(updated["logical_source_id"])
        self.assertNotEqual(doc["collection_id"], updated["collection_id"])
        self.assertEqual(updated["display_name"], self.a.name)
        from shared import Service
        from starlette.requests import Request
        cold = Service(host_managed=True, admin_token="cold-admin")
        request = Request(dict(type="http", method="GET", scheme="http", path=BASE + "/library",
                               headers=[], query_string=b"", server=("127.0.0.1", 80)))
        library, status = cold.admin_request(self.home, request, {})
        self.assertEqual(status, 200)
        self.assertEqual(library["documents"][0]["display_name"], self.a.name)
        self.assertIsNone(cold.bridge)
        await self.http("DELETE", route)
        self.assertEqual((await self.http("GET", BASE + "/library"))["counts"]["documents"], 0)

    async def test_numbers_and_snapshot(self):
        a = await self.upload(self.a)
        await self.upload(self.c)
        from rubik import SOURCE_ERROR
        self.assertEqual((await self.ask(source="missing"))["status"], SOURCE_ERROR)
        from knowledge_store import database
        with database(self.home, write=True) as db:
            db.execute("UPDATE document_containers SET revision=999 WHERE id=?", (a["container_id"],))
        self.fake.doc_id = a["id"]
        self.fake.rule_id = (await self.http("POST", BASE + "/rules", title="currency", content="Include amount"))["id"]
        answer = await self.ask()
        self.assertEqual(answer.get("mode"), "documents", answer)
        self.assertIn("¥1,200", answer["answer"])
        self.assertIsNone(answer["sql"])
        self.assertIsNone(answer["csv"])
        self.assertEqual(answer["applied_rules"][0]["evidence"], "model_referenced")
        citation = answer["citations"][0]
        self.assertTrue(citation["accessible"] and citation["verbatim"], citation)
        self.assertEqual(citation["display_name"], self.a.name)
        self.assertEqual(citation["document_revision"], 1)
        self.assertEqual(citation["document_id"], a["id"])
        self.assertTrue(any(x["source_id"] == a["id"] for x in answer["used_sources"]))
        calls = [c for c in self.fake.calls if not any(t["function"]["name"] == "ping" for t in c.get("tools", []))]
        self.assertEqual(len(calls), 3)
        for call in calls:
            self.assertNotRegex(call["messages"][0]["content"].lower(), r"\bsql\b|run_sql|\bcharts?\b")
            finish = next(t["function"] for t in call["tools"] if t["function"]["name"] == "finish")
            self.assertNotIn("description_proposal", finish["parameters"]["properties"])
            self.assertEqual({t["function"]["name"] for t in call["tools"]},
                             {"search_documents", "read_document", "read_tool_result", "ask_user", "finish"})
        history = json.loads((self.home / "history" / (SID + ".jsonl")).read_text(encoding="utf8").splitlines()[-1])
        for key in ("citations", "applied_rules", "mode", "used_sources"):
            self.assertEqual(history[key], answer[key])
        self.fake.clarify = True
        before = len(self.fake.calls)
        suspended = await self.ask()
        self.assertEqual(len(self.fake.calls) - before, 1)
        self.assertIn("clarification", suspended)
        from rubik import CLARIFY_ERROR
        run = suspended["run_id"]
        self.assertEqual((await self.ask(OTHER, run_id=run))["status"], CLARIFY_ERROR)
        bridge = self.service.bridge

        def reject(session):
            with self.assertRaises(httpx.HTTPStatusError) as cm:
                bridge.api("/runs", dict(resume_run_id=run, session_key=session, answer={"text": "2026"}))
            self.assertIn("snapshot_changed", cm.exception.response.text)

        reject(OTHER)
        resumed = await self.ask(run_id=run)
        self.assertIn("clarification", resumed)
        run = resumed["run_id"]
        await self.http("DELETE", BASE + "/documents/" + a["id"])
        reject(SID)
        self.assertEqual(self.rows("knowledge.sqlite3", "SELECT revision FROM document_containers"),
                         self.rows("data/documents/documents.sqlite3", "SELECT revision FROM document_containers"))
        self.assertEqual((await self.ask(run_id=run))["status"], CLARIFY_ERROR)

    def rows(self, filename, sql, args=()):
        from contextlib import closing
        with closing(sqlite3.connect((self.home / filename).as_uri() + "?mode=ro", uri=True)) as db:
            return [r[0] for r in db.execute(sql, args)]

    async def test_incremental_and_purge(self):
        from rubik_engine.documents.redetection import MetadataRedetection
        from types import SimpleNamespace
        from contextlib import closing
        a, b, c = [await self.upload(f) for f in (self.a, self.b, self.c)]
        dc = a["container_id"]
        self.assertRegex(dc, "^dc_[0-9a-f]{16}$")
        staged = self.home / "docs" / dc
        self.assertEqual(Path(a["staged_path"]), staged / (a["id"] + ".docx"))
        self.assertTrue(staged.is_dir())
        docs = self.home / "data/documents"
        dbpath = "data/documents/documents.sqlite3"
        chroma = "data/documents/chroma/chroma.sqlite3"
        self.assertEqual(self.rows(dbpath, "SELECT title FROM documents WHERE id=?", (c["id"],)), [self.c.stem])
        self.assertEqual(self.rows(dbpath, "SELECT title FROM documents WHERE id=?", (b["id"],)), ["Bravo"])
        with closing(sqlite3.connect(docs / "documents.sqlite3")) as db, \
             closing(sqlite3.connect(docs / "jobs.sqlite3")) as jobs:
            db.row_factory = sqlite3.Row
            worker = MetadataRedetection(SimpleNamespace(lock=threading.RLock(),
                                          store=SimpleNamespace(db=db), jobs=jobs))
            from rubik_engine.documents.redetection import progress
            self.assertEqual(progress(worker.service.store, a["collection_id"])["pending"], 0)
            self.assertIsNone(worker.prepare())
            self.assertEqual(db.execute("SELECT COUNT(*) FROM metadata_detection_jobs").fetchone()[0], 0)
        self.assertEqual(len(self.fake.calls), 0)
        bridge = self.service.bridge

        def search():
            hits = bridge.api(f"/sources/{dc}/documents/search", dict(query="travel allowance"))
            return {h["display_name"] for h in hits["chunks"]}

        self.assertEqual(search(), {self.a.name, self.b.name, self.c.name})
        new = self.root / "different.md"
        new.write_text("Replaced travel allowance", encoding="utf8")
        route = BASE + "/documents/" + b["id"]
        replaced = await self.http("PUT", route, path=str(new))
        self.assertEqual(replaced["id"], b["id"])
        bad = self.root / "broken.docx"
        bad.write_bytes(b"invalid")
        failed = await self.client.put(route, json=dict(path=str(bad)))
        self.assertGreaterEqual(failed.status_code, 400)
        chunks = self.rows(dbpath, "SELECT id FROM chunks WHERE document_id=?", (a["id"],))
        self.assertTrue(chunks)
        self.assertTrue(set(chunks) <= set(self.rows(chroma, "SELECT embedding_id FROM embeddings")))
        await self.http("DELETE", BASE + "/documents/" + a["id"])
        self.assertEqual(search(), {new.name, self.c.name})
        self.assertFalse(self.rows(dbpath, "SELECT id FROM chunks WHERE document_id=?", (a["id"],)))
        self.assertFalse(set(chunks) & set(self.rows(chroma, "SELECT embedding_id FROM embeddings")))
        for base in ("/admin/scopes/global", PROJ):
            await self.upload(self.b, base)
        await self.http("POST", BASE + "/rules", title="local", content="only here")
        started, release = threading.Event(), threading.Event()
        original = bridge.relay._forward_embed

        async def gated(req, receive, send):
            if req.method == "POST":
                started.set()
                await asyncio.to_thread(release.wait, 20)
            return await original(req, receive, send)

        with patch.object(bridge.relay, "_forward_embed", gated):
            upload = asyncio.create_task(self.client.post(BASE + "/documents", json=dict(path=str(self.b))))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 15))
                purge = asyncio.create_task(self.http("DELETE", BASE))
                await asyncio.sleep(.35)
            finally:
                release.set()
            response = await upload
            await purge
            self.assertFalse(response.is_success, response.text)
        self.assertFalse(staged.exists())
        self.assertFalse(self.rows(dbpath, "SELECT id FROM document_containers WHERE id=?", (dc,)))
        self.assertFalse(self.rows("knowledge.sqlite3", "SELECT id FROM knowledge_items WHERE owner_id=?", (SID,)))
        self.assertFalse(self.rows("knowledge.sqlite3", "SELECT id FROM document_records WHERE container_id=?", (dc,)))
        self.assertEqual(set(self.rows(chroma, "SELECT embedding_id FROM embeddings")),
                         set(self.rows(dbpath, "SELECT id FROM chunks")))
        for base in ("/admin/scopes/global", PROJ):
            self.assertEqual(len((await self.http("GET", base + "/documents"))["documents"]), 1)

    async def test_structured_document_error_codes(self):
        scanned = self.root / "scanned.pdf"
        scanned.write_bytes(
            b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
            b"2 0 obj<</Type/Pages/Count 1/Kids[3 0 R]>>endobj\n"
            b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 100 100]>>endobj\n"
            b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n"
            b"0000000054 00000 n \n0000000105 00000 n \n"
            b"trailer<</Size 4/Root 1 0 R>>\nstartxref\n170\n%%EOF\n"
        )
        empty = self.root / "blank.txt"
        empty.write_text("   \n\t  ", encoding="utf8")
        encrypted = self.root / "locked.docx"
        encrypted.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 512)
        for path, code in (
            (scanned, "pdf_no_extractable_text"),
            (empty, "empty_document"),
            (encrypted, "encrypted_document"),
        ):
            resp = await self.client.post(BASE + "/documents", json=dict(path=str(path)))
            self.assertEqual(resp.status_code, 400, (code, resp.text))
            self.assertEqual(resp.json().get("error_code"), code, resp.text)

    async def test_mixed(self):
        bridge = self.service.bridge
        ready = threading.Event()
        refresh = bridge.refresh

        def notify(row, *args, **kwargs):
            result = refresh(row, *args, **kwargs)
            if row.get("ready") or row.get("error"):
                ready.set()
            return result

        ids = []
        with patch.object(bridge, "refresh", notify):
            for name in ("orders", "other"):
                csv = self.root / (name + ".csv")
                csv.write_text("name,amount\nA,23\nB,12\n", encoding="utf8")
                ready.clear()
                row = await self.http("POST", PROJ + "/sources", path=str(csv))
                self.assertTrue(await asyncio.to_thread(ready.wait, 90))
                ids.append(row["source_id"])
        await self.upload(self.a, PROJ, logical_source_id=ids[0])
        b = await self.upload(self.b, PROJ, logical_source_id=ids[1])
        await self.upload(self.c, PROJ)
        self.assertEqual((await self.http("GET", PROJ + "/library"))["counts"],
                         dict(sources=2, documents=3, rules=0, synonyms=0, examples=0))
        self.fake.mixed = True
        self.fake.excluded = [b["collection_id"], ids[1]]
        answer = await self.service.perform(self.settings, "ask", dict(
            question="travel allowance " + " ".join(self.fake.excluded), source=ids[0]), asyncio.Event(), SID)
        self.assertIn("clarification", answer)
        self.assertEqual(answer["mode"], "mixed")
        evidence = str([m["content"] for req in self.fake.calls for m in req["messages"] if m["role"] == "tool"])
        self.assertIn("Alpha", evidence)
        self.assertIn("Charlie", evidence)
        self.assertNotIn("Bravo", evidence)
        attempts = {json.loads(call["function"]["arguments"]).get("collection")
                    for req in self.fake.calls for msg in req["messages"] for call in msg.get("tool_calls", [])
                    if call["function"]["name"] == "search_documents"}
        self.assertTrue(set(self.fake.excluded) <= attempts)

    async def test_rule_precedence_and_admission(self):
        global_path = "/admin/scopes/global"
        logical = "src_123456789abcdef0"
        for path in (BASE, PROJ, global_path):
            await self.http("POST", path + "/rules", title="same", content=path, rule_key="same")
            await self.http("POST", path + "/rules", title="all", content=path)
        await self.http("POST", global_path + "/rules", title="targeted", content="target",
                        rule_key="same", logical_source_id=logical)
        await self.http("POST", BASE + "/rules", title="off", content="ignored", enabled=False)
        bridge = self.service.bridge
        with bridge.session_scope(SID):
            for source, winner in [(logical, "target"), ("unrelated", BASE)]:
                rules = bridge._resolved_rules(dict(source_id=source))
                self.assertEqual(len(rules), 4)
                self.assertEqual([r["content"] for r in rules if r["rule_key"]], [winner])
        self.assertTrue(await asyncio.to_thread(bridge.started.wait, 60))
        model = bridge.ensure_chat_model(self.settings)
        project = bridge.ensure_session_project(SID)
        cid = "dc_0123456789abcdef"
        empty = bridge.api("/document-containers", dict(container_id=cid))
        binding = dict(container_id=cid, collection_ids=[empty["collection_id"]], revision=1)
        for mode, ids in [("documents", []), ("documents", ["missing"]), ("tables", []), (None, [])]:
            with self.assertRaises(httpx.HTTPStatusError) as caught:
                bridge.api("/runs", dict(project_id=project, question="travel", mode=mode,
                                         source_ids=ids, chat_model_id=model, document_bindings=[binding]))
            self.assertIn(caught.exception.response.status_code, (400, 422))
        bridge.api("/document-containers/" + cid, method="DELETE")


class SnapshotPages(unittest.TestCase):
    def test_page_grants_require_same_session_rules_and_live_documents(self):
        from types import SimpleNamespace
        from contextlib import closing
        from rubik_engine.documents.service import ScopedDocuments
        from rubik_engine.documents.store import DocumentAccess, DocumentStore
        from rubik_engine.runs.scope import Scope
        from rubik_engine.runs.tool_results import ToolResultPages

        with tempfile.TemporaryDirectory() as root, closing(DocumentStore(root)) as store:
            cid = "dc_123456789abcdef0"
            col = store.create_container_collection(cid)["id"]
            docs = ScopedDocuments(SimpleNamespace(lock=threading.RLock(), store=store),
                                   [cid], DocumentAccess({cid: set()}, {cid: {col}}))
            docs.bindings = [dict(container_id=cid, collection_ids=[col], revision=1)]
            pages = ToolResultPages(Scope([]), run_id="example")
            pages.check_document_snapshot = docs.check_snapshot
            snapshot = dict(mode="documents", session_key=SID, document_bindings=docs.bindings,
                            rule_revisions={"one": 3}, source_versions={})
            pages.run_snapshot = snapshot
            pages.bound("read_document", "private text", force=True)
            result_id, = pages._allowed
            for change in (dict(session_key=OTHER), dict(rule_revisions={"one": 4})):
                pages.run_snapshot = dict(snapshot, **change)
                denied = json.loads(pages.read(result_id))
                self.assertIn("unavailable", denied["error"])
                self.assertNotIn("private text", str(denied))
            pages.run_snapshot = snapshot
            store.delete_container(cid)
            denied = json.loads(pages.read(result_id))
            self.assertIn("snapshot_changed", denied["error"])
            self.assertNotIn("private text", str(denied))


from test_scopes_v3 import BridgeCase, SESSION_A


class StageBBridge(BridgeCase):
    def test_failed_start_retains_mapping_and_deferred_paths_merge(self):
        from knowledge_store import ensure_container, database
        from rubik import START_ERROR
        session = self.session(project=None)
        cid = ensure_container(self.home, "session", SESSION_A)["container_id"]
        docs = self.home / "docs" / cid
        docs.mkdir(parents=True)
        self.bridge.failed = START_ERROR
        with self.assertRaises(RuntimeError):
            self.bridge.delete_session(SESSION_A)
        with database(self.home) as db:
            self.assertEqual(db.execute("SELECT id FROM document_containers").fetchone()[0], cid)
        self.assertTrue(docs.exists())
        self.bridge.failed = None
        session["project_id"] = "project"
        def delete(path, *args, **kwargs):
            if path.startswith("/projects/"):
                return dict(deferred_deletes=["sql-pending"])
            self.assertEqual(path, "/document-containers/" + cid)
            return {}
        with patch.object(self.bridge, "api", delete), patch("shutil.rmtree", side_effect=PermissionError):
            result = self.bridge.delete_session(SESSION_A)
        self.assertCountEqual(result["deferred_deletes"], ["sql-pending", str(docs)])

    def test_scoped_document_and_tables_only_grants(self):
        from knowledge_store import ensure_container, upsert_document
        owners = [("session", SESSION_A), ("global", "global"), ("project", PROJECT)]
        session = self.session(read_scopes=[dict(kind=k, id=i) for k, i in owners[1:]])
        for kind, owner in owners:
            cid = ensure_container(self.home, kind, owner, col=kind)["container_id"]
            upsert_document(self.home, kind, owner, dict(id=kind, display_name="doc.txt",
                            format="txt", staged_path="doc.txt", source_path="doc.txt",
                            container=dict(id=cid, revision=2)), cid, kind)
        with self.bridge.session_scope(SESSION_A), self.bridge.chat_model_scope("model"):
            self.bridge.ask("document", scope="session")
            session["files"]["sales"] = self.row("sales", "sales.xlsx")
            self.bridge.ask("tables", source="sales", mode="tables")
        docs, tables = [body for path, body, _ in self.engine.calls if path == "/runs"]
        self.assertEqual(docs["mode"], "documents")
        self.assertEqual([b["collection_ids"] for b in docs["document_bindings"]], [["session"]])
        self.assertEqual(tables["mode"], "tables")
        self.assertEqual(tables["document_bindings"], [])


class StageBStorage(unittest.TestCase):
    def run_storage(self, method):
        # Chroma keeps native handles alive until process exit on Windows.
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "-c",
                            "from test_wave_documents import StageBStorage; import sys; "
                            "getattr(StageBStorage(), sys.argv[1])(sys.argv[2])", method, tmp],
                           cwd=Path(__file__).parent, check=True, stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def test_multibatch_chroma_rollback(self):
        self.run_storage("rollback")

    def rollback(self, tmp):
        from rubik_engine.documents.store import DocumentStore
        from contextlib import closing
        with closing(DocumentStore(tmp)) as store:
            cid = "dc_0123456789abcdef"
            col = store.create_container_collection(cid)["id"]
            vectors = store._vector_collection()
            failure = RuntimeError("second embedding batch failed")
            def embed(texts):
                if texts == ["second"]:
                    self.assertEqual(vectors.count(), 1)
                    raise failure
                return [[1., 0.]]
            doc = dict(id="new", path="source.txt", content_hash="fixture",
                       chunks=[dict(text=t, page_number=1) for t in ("first", "second")])
            with self.assertRaises(RuntimeError) as caught:
                store.sync_documents(cid, col, [doc], embed_many=embed, batch_size=1, replace_missing=False)
            self.assertIs(caught.exception, failure)
            self.assertEqual(vectors.count(), 0)
            self.assertEqual(store.db.execute(
                "SELECT count(*) FROM documents WHERE json_extract(metadata,'$._indexing') IS NOT NULL"
            ).fetchone()[0], 0)

    def test_legacy_catalog_purges(self):
        self.run_storage("legacy")

    def legacy(self, tmp):
        from contextlib import closing
        from types import SimpleNamespace
        from rubik_engine.catalog.service import CatalogService
        from rubik_engine.documents.service import DocumentService
        from rubik_engine.storage.db import Database
        root = Path(tmp)
        catalog = CatalogService.__new__(CatalogService)
        catalog.settings = SimpleNamespace(data_dir=root, knowledge_dir=root / "knowledge")
        catalog.workspaces = SimpleNamespace(drop=lambda *_: None)
        catalog.knowledge_state = SimpleNamespace(forget=lambda *_: None)
        catalog.uploads = SimpleNamespace(discard=lambda *_: None)
        catalog._link, catalog._link_written_ok, catalog._link_lock = {}, {}, threading.Lock()
        catalog._source_upload_ids = lambda _: set()
        catalog.get_source = lambda sid: dict(id=sid, kind="sqlite", active_version=1, last_job=None)
        catalog._row = lambda sid: dict(id=sid, kind="sqlite", options_json="{}", conn_enc="{}")
        with closing(Database(root / "engine.db")) as db, closing(DocumentService(catalog.settings, catalog, None)) as service:
            catalog.db = db
            catalog.attach_documents(service)
            store = service.store
            db.execute("INSERT INTO projects(id,name,created_at) VALUES('p','Project','now')")
            for sid in ("a", "b"):
                db.execute("""INSERT INTO sources(id,project_id,name,kind,conn_enc,options_json,
                           status,active_version,created_at,updated_at)
                           VALUES(?,'p',?,'sqlite','{}','{}','ready',1,'now','now')""", (sid, sid))
                col = store.create_collection(sid, sid)["id"]
                store.sync_documents(sid, col, [dict(id=sid, path=sid+".txt", content_hash="fixture",
                                     chunks=[dict(text=sid, page_number=1, embedding=[1., 0.])])])
            vectors = store._vector_collection()
            self.assertEqual(vectors.count(), 2)
            catalog.delete_source("a", in_use=False, purge=True, force=False)
            self.assertEqual(vectors.get(include=["metadatas"])["metadatas"][0]["source_id"], "b")
            self.assertEqual([r[0] for r in store.db.execute("SELECT source_id FROM collections")], ["b"])
            catalog.purge_project("p")
            self.assertEqual(vectors.count(), 0)
            self.assertEqual(store.db.execute("SELECT count(*) FROM collections").fetchone()[0], 0)
