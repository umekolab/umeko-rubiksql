"""Wave B E7 conversion-preview contract tests.

The tests use an HTTP server bound to loopback.  No provider or paid API is
reachable from this module.  Standard files go through the same public
preview functions and assert that the fake server received no request.
"""
from __future__ import annotations

import json
import os
import socket
import tempfile
import threading
import time
import unittest
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import knowledge_preview as preview
import preview_commit
from knowledge_store import initialize, list_rules, list_descriptions
from relay import Relay


class _FakeChat(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        size = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(size) or b"{}")
        self.server.calls.append(body)
        if getattr(self.server, "block", None) and "DELAY" in str(body):
            self.server.entered.set()
            self.server.block.wait(15)
        tools = body.get("tools") or []
        if tools:
            content = ""
            tool = {"id": "probe", "type": "function",
                    "function": {"name": "finish", "arguments": "{}"}}
            payload = {"id": "probe", "model": "offline", "choices": [{
                "index": 0, "message": {"role": "assistant", "content": content,
                                           "tool_calls": [tool]}, "finish_reason": "tool_calls"}]}
        else:
            content = json.dumps([{"title": "sales_rule", "display_title": "销售规则", "desc": "销售额按含税金额计算",
                                  "tags": ["domain"], "triggers": ["销售额"],
                                  "scope": "database", "example": ""}], ensure_ascii=False)
            payload = {"id": "convert", "model": "offline", "choices": [{
                "index": 0, "message": {"role": "assistant", "content": content},
                "finish_reason": "stop"}]}
        if body.get("stream"):
            chunk = {"id": "convert", "model": "offline", "object": "chat.completion.chunk",
                     "choices": [{"index": 0, "delta": {"role": "assistant", "content": content},
                                  "finish_reason": "stop"}]}
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n").encode())
            except ConnectionError:
                if not getattr(self.server, "block", None):
                    raise
            return
        raw = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class _Bridge:
    def __init__(self, root, chat):
        self.root = root
        self.mutex = threading.RLock()
        self.state = {"scopes": {}}
        self.relay = Relay(root)
        self.chat = chat

    def close(self):
        self.relay.close()

    def session_scope(self, owner):
        from contextlib import nullcontext
        return nullcontext()

    def _visible_rows(self):
        return []


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rubik-preview-test-")
        self.root = Path(self.tmp.name)
        initialize(self.root)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeChat)
        self.server.calls = []
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.chat = (f"http://127.0.0.1:{self.server.server_port}/v1", "fake-key", "offline")
        self.bridge = _Bridge(self.root, self.chat)
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        self.bridge.close()
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def wait(self, ident, *, timeout=15):
        end = time.time() + timeout
        while time.time() < end:
            state = preview.get_preview(ident)
            if state["status"] in {"ready", "failed", "cancelled", "committed", "needs_model_conversion"}:
                return state
            time.sleep(.03)
        self.fail(preview.get_preview(ident))

    def test_standard_json_rules_are_zero_llm_and_idempotent_commit(self):
        source = self.root / "rules.json"
        source.write_text(json.dumps([{"title": "有效客户", "content": "status=A",
                                       "rule_key": "active_customer", "triggers": ["活跃客户"]}], ensure_ascii=False), encoding="utf8")
        result = preview.start_preview(self.root, self.bridge, "rules", "session", "sid", {"path": str(source)})
        self.assertEqual(result["status"], "ready")
        self.assertEqual(len(self.server.calls), 0)
        saved = preview_commit.commit(self.root, self.bridge, "session", "sid", result["preview_id"],
                                      {"commit_id": "commit-json-1", "items": result["items"]})
        self.assertEqual(saved["committed"], 1)
        initialize(self.root)  # force a fresh SQLite connection for replay
        replay = preview_commit.commit(self.root, self.bridge, "session", "sid", result["preview_id"],
                                       {"commit_id": "commit-json-1", "items": result["items"]})
        self.assertEqual(saved, replay)
        self.assertEqual(len(list_rules(self.root, "session", "sid")), 1)

    def test_standard_csv_descriptions_are_zero_llm(self):
        source = self.root / "sales.csv"
        source.write_text("table,column,description,table_description\nsales,id,订单号,销售订单\nsales,total,含税金额,\n", encoding="utf8")
        result = preview.start_preview(self.root, self.bridge, "descriptions", "session", "sid", {"path": str(source)})
        self.assertEqual(result["status"], "ready")
        self.assertEqual(len(result["items"]), 3)
        self.assertEqual(len(self.server.calls), 0)
        from scope_admin import AdminError
        with self.assertRaises(AdminError) as error:
            preview_commit.commit(self.root, self.bridge, "session", "sid", result["preview_id"],
                                  {"commit_id": "commit-csv-1", "items": result["items"]})
        self.assertEqual(error.exception.status, 400)
        self.assertEqual(error.exception.payload["error_code"], "invalid_items")
        self.assertFalse(list_descriptions(self.root, "session", "sid"))

    def test_nonstandard_json_and_csv_wait_for_explicit_model(self):
        rules = self.root / "rules.json"
        rules.write_text("{\"title\": \"missing array\"}", encoding="utf8")
        got = preview.start_preview(self.root, self.bridge, "rules", "session", "sid", {"path": str(rules)})
        self.assertEqual(got["status"], "needs_model_conversion")
        self.assertEqual(got["error_code"], "needs_model_conversion")
        self.assertEqual(len(self.server.calls), 0)

        csv = self.root / "bad.csv"
        csv.write_text("wrong,header\n1,2\n", encoding="utf8")
        got = preview.start_preview(self.root, self.bridge, "descriptions", "session", "sid", {"path": str(csv)})
        self.assertEqual(got["status"], "needs_model_conversion")
        self.assertEqual(len(self.server.calls), 0)

    def test_docx_conversion_uses_loopback_and_preserves_display_title(self):
        source = self.root / "rules.docx"
        from docx import Document
        document = Document()
        document.add_paragraph("有效客户规则")
        document.add_table(rows=1, cols=1).cell(0,0).text = "销售额按含税金额计算"
        document.save(source)
        result = preview.start_preview(self.root, self.bridge, "rules", "session", "sid",
                                       {"path": str(source), "force_model_conversion": True}, chat=self.chat,
                                       deadline_s=20)
        final = self.wait(result["preview_id"])
        self.assertEqual(final["status"], "ready", final)
        self.assertTrue(self.server.calls)
        self.assertEqual(final["items"][0]["title"], "销售规则")
        self.assertEqual(final["items"][0]["rule_key"], "sales_rule")
        self.assertFalse(list_rules(self.root, "session", "sid"))
        from check_frozen_v4 import _make_pdf
        pdf = self.root / "sales.pdf"
        _make_pdf(pdf, "Sales rule")
        other = preview.start_preview(self.root, self.bridge, "rules", "session", "sid",
                                      {"path": str(pdf)}, chat=self.chat)
        self.assertEqual(self.wait(other["preview_id"])["items"][0]["title"], "销售规则")
        for job in (other, result):
            receipt = preview_commit.commit(self.root, self.bridge, "session", "sid", job["preview_id"],
                                            {"commit_id": job["preview_id"]})
            self.assertEqual(receipt["committed"], 1)

    def test_model_required_is_immediate_for_unstructured(self):
        source = self.root / "rules.txt"
        source.write_text("销售额按含税金额计算", encoding="utf8")
        with self.assertRaises(Exception) as caught:
            preview.start_preview(self.root, self.bridge, "rules", "session", "sid",
                                 {"path": str(source), "force_model_conversion": True})
        self.assertEqual(getattr(caught.exception, "payload", {}).get("error_code"), "model_required")

    def test_cancel_revokes_only_preview_route(self):
        import httpx
        source = self.root / "rules.txt"
        source.write_text("DELAY " * 20000, encoding="utf8")
        self.server.block = threading.Event()
        self.server.entered = threading.Event()
        try:
            job = preview.start_preview(self.root, self.bridge, "rules", "session", "sid",
                                        {"path": str(source)}, chat=self.chat)
            self.assertTrue(self.server.entered.wait(10))
            worker = preview._TASKS[job["preview_id"]]
            normal = self.bridge.relay.entry(self.chat)
            cancelled = preview.cancel_preview(job["preview_id"])
            self.assertEqual(cancelled["status"], "cancelled")
            worker.join(5)
            self.assertFalse(worker.is_alive())
            self.assertEqual(len(self.bridge.relay.routes), 1)
            self.assertFalse(list_rules(self.root, "session", "sid"))
            response = httpx.post(normal["base_url"]+"/chat/completions",
                                  headers={"Authorization":"Bearer "+normal["api_key"]},
                                  json={"messages":[{"role":"user","content":"ask"}]}, trust_env=False)
            response.raise_for_status()
        finally:
            self.server.block.set()

    def test_expiry_stops_running_conversion(self):
        source = self.root / "rules.txt"
        source.write_text("DELAY", encoding="utf8")
        self.server.block = threading.Event()
        self.server.entered = threading.Event()
        try:
            job = preview.start_preview(self.root, self.bridge, "rules", "session", "sid",
                                        {"path": str(source)}, chat=self.chat)
            self.assertTrue(self.server.entered.wait(10))
            pid = job["preview_id"]
            worker = preview._TASKS[pid]
            preview._PREVIEWS[pid]["expires_at"] = 0
            self.assertEqual(preview.get_preview(pid)["error_code"], "preview_expired")
            worker.join(5)
            self.assertFalse(worker.is_alive())
            self.assertFalse(self.bridge.relay.routes)
            self.assertEqual(preview._PREVIEWS[pid]["status"], "failed")
        finally:
            self.server.block.set()

    def test_timeout_and_ttl(self):
        source = self.root / "rules.txt"
        source.write_text("DELAY", encoding="utf8")
        self.server.block = threading.Event()
        self.server.entered = threading.Event()
        try:
            result = preview.start_preview(self.root, self.bridge, "rules", "session", "sid",
                                           {"path": str(source)}, chat=self.chat, deadline_s=.1)
            final = self.wait(result["preview_id"])
            self.assertEqual(final["error_code"], "conversion_timeout", final)
        finally:
            self.server.block.set()
        (self.root / "rules.json").write_text('[{"title":"r","content":"c"}]', encoding="utf8")
        expired = preview.start_preview(self.root, self.bridge, "rules", "session", "sid",
                                        {"path": str(self.root / "rules.json")}, ttl_s=-1)
        self.assertEqual(preview.get_preview(expired["preview_id"])["error_code"], "preview_expired")

    def test_encrypted_and_scanned_pdf_errors(self):
        docx = self.root / "encrypted.docx"
        docx.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"x")
        result = preview.start_preview(self.root, self.bridge, "rules", "session", "sid",
                                       {"path": str(docx), "force_model_conversion": True}, chat=self.chat)
        final = self.wait(result["preview_id"])
        self.assertEqual(final["error_code"], "encrypted_document", final)

        import base64
        import pypdfium2
        # Blank page encrypted by pypdf with a fixture-only password.
        encrypted = self.root / "encrypted.pdf"
        encrypted.write_bytes(base64.b64decode("JVBERi0xLjMKJeLjz9MKMSAwIG9iago8PAovUHJvZHVjZXIgPGQxZDdmZGQwNWQ+Cj4+CmVuZG9iagoyIDAgb2JqCjw8Ci9UeXBlIC9QYWdlcwovQ291bnQgMQovS2lkcyBbIDQgMCBSIF0KPj4KZW5kb2JqCjMgMCBvYmoKPDwKL1R5cGUgL0NhdGFsb2cKL1BhZ2VzIDIgMCBSCj4+CmVuZG9iago0IDAgb2JqCjw8Ci9UeXBlIC9QYWdlCi9SZXNvdXJjZXMgPDwKPj4KL01lZGlhQm94IFsgMC4wIDAuMCAxMDAgMTAwIF0KL1BhcmVudCAyIDAgUgo+PgplbmRvYmoKNSAwIG9iago8PAovViAyCi9SIDMKL0xlbmd0aCAxMjgKL1AgNDI5NDk2NzI5MgovRmlsdGVyIC9TdGFuZGFyZAovTyA8MDdjOTBjZDExMTdmODU0NmIzZGM0MWM3YTc5OTA0MWRhOGE0ZWI4ODViMmY1YmQ1NDY3NGJmYmUxYzNkOTRjOT4KL1UgPDY3MmIzOGY0YjI3NWY0MThiOTliMjAxNjQyM2QzMjkxMjhiZjRlNWU0ZTc1OGE0MTY0MDA0ZTU2ZmZmYTAxMDg+Cj4+CmVuZG9iagp4cmVmCjAgNgowMDAwMDAwMDAwIDY1NTM1IGYgCjAwMDAwMDAwMTUgMDAwMDAgbiAKMDAwMDAwMDA1OSAwMDAwMCBuIAowMDAwMDAwMTE4IDAwMDAwIG4gCjAwMDAwMDAxNjcgMDAwMDAgbiAKMDAwMDAwMDI2MSAwMDAwMCBuIAp0cmFpbGVyCjw8Ci9TaXplIDYKL1Jvb3QgMyAwIFIKL0luZm8gMSAwIFIKL0lEIFsgPDFmOGY2MDUwNmFkZTZhNTFkNDc5YzM4ZTUxZjE4MzA1PiA8MWY4ZjYwNTA2YWRlNmE1MWQ0NzljMzhlNTFmMTgzMDU+IF0KL0VuY3J5cHQgNSAwIFIKPj4Kc3RhcnR4cmVmCjQ3NgolJUVPRgo="))
        scanned = self.root / "scanned.pdf"
        blank = pypdfium2.PdfDocument.new()
        blank.new_page(200, 200).close()
        blank.save(str(scanned))
        blank.close()
        for file, code in [(encrypted, "encrypted_document"), (scanned, "pdf_no_extractable_text")]:
            result = preview.start_preview(self.root, self.bridge, "rules", "session", "sid",
                                           {"path": str(file)}, chat=self.chat)
            final = self.wait(result["preview_id"])
            self.assertEqual(final["error_code"], code, final)

    def test_commit_rejects_schema_change(self):
        source = self.root / "rules.json"
        source.write_text(json.dumps([{"title": "规则", "content": "内容",
                                       "logical_source_id": "src"}], ensure_ascii=False), encoding="utf8")
        with patch.object(preview_commit, "targets", side_effect=[{"src": ("engine-a", ())},
                                                                      {"src": ("engine-b", ())}]) as target:
            result = preview.start_preview(self.root, self.bridge, "rules", "session", "sid", {"path": str(source)})
            self.assertEqual(result["status"], "ready")
            with self.assertRaises(preview.AdminError) as caught:
                preview_commit.commit(self.root, self.bridge, "session", "sid", result["preview_id"],
                                      {"commit_id": "schema-change", "items": result["items"]})
        self.assertEqual(caught.exception.payload["error_code"], "schema_changed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
