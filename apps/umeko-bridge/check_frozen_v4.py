"""Frozen ``rubik.exe`` acceptance for the v0.4 Wave B build.

This verifier deliberately talks to a host-managed frozen daemon.  The daemon
is given its administrator token on stdin, while user calls go through a
separate frozen ``slim_stdio`` child with a registered session token.  Every
HTTP model request is served by the local :class:`test_bridge.Fake` fixture.

Usage::

    python check_frozen_v4.py path/to/dist/rubik/rubik.exe path/to/weights

The script keeps all state under a temporary directory and never uses the
desktop launcher.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import queue
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer

import httpx

from test_bridge import Fake
from test_wave_documents import chat_handler as document_chat_handler


CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
_CAPABILITIES = {
    "scopes_v3", "schema_v1", "lazy_stdio", "history_v1", "history_v2",
    "documents_v1", "document_only_runs_v1", "knowledge_v1",
    "multisource_ask_v1", "knowledge_preview_v1",
}
_DOCUMENT_FORMATS = ["docx", "md", "txt", "pdf", "html", "htm", "eml"]


@contextmanager
def fake_chat():
    """Start the loopback OpenAI-compatible fixture used by all checks."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    server.total = 110
    server.delay = 0.01
    server.inject = False
    server.requests = []
    server.record = lambda request, auth: server.requests.append(request)
    for name in ("hold_starter", "hold_question", "release", "wording"):
        setattr(server, name, threading.Event())
    server.release.set()

    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", server
    finally:
        server.shutdown()
        server.server_close()


@contextmanager
def document_chat():
    """The citation-aware local fixture used by the document acceptance suite."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), document_chat_handler())
    server.calls = []
    server.clarify = False
    server.mixed = False
    server.doc_id = ""
    server.rule_id = ""
    server.excluded = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", server
    finally:
        server.shutdown()
        server.server_close()


@contextmanager
def conversion_chat():
    """OpenAI-compatible JSON converter fixture for DOCX preview."""
    from http.server import BaseHTTPRequestHandler

    class Converter(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.calls.append(request)
            value = [{"title": "reimbursement_limit", "display_title": "报销上限",
                      "desc": "报销上限为 1200 元。", "tags": [], "triggers": [],
                      "scope": "global", "example": ""}]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = {"id": "chatcmpl-convert", "model": "offline",
                     "object": "chat.completion.chunk",
                     "choices": [{"index": 0, "delta": {"role": "assistant",
                     "content": json.dumps(value, ensure_ascii=False)}, "finish_reason": "stop"}]}
            self.wfile.write(("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Converter)
    server.calls = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", server
    finally:
        server.shutdown()
        server.server_close()


def _env(root: Path, home: Path, weights: Path, chat_url: str, model: str,
         token: str | None = None) -> dict[str, str]:
    """Return a clean environment for a frozen child process."""
    env = {key: value for key, value in os.environ.items()
           if key not in {"RUBIK_HOME", "RUBIK_SESSION_TOKEN", "RUBIK_SHARED_MODE"}}
    env.update({
        "RUBIK_HOME": str(home),
        "RUBIK_WEIGHTS": str(weights),
        "RUBIK_EMBED_MODEL": "bge-base-zh-v1.5",
        "RUBIK_CHAT_URL": chat_url,
        "RUBIK_CHAT_KEY": "local",
        "RUBIK_CHAT_MODEL": model,
        "PYTHON_DOTENV_DISABLED": "1",
        "TEMP": str(root / "tmp"),
        "TMP": str(root / "tmp"),
    })
    if token:
        env.update(RUBIK_SESSION_TOKEN=token, RUBIK_SHARED_MODE="1")
    (root / "tmp").mkdir(parents=True, exist_ok=True)
    return env


def _wait_descriptor(home: Path, process: subprocess.Popen, timeout: float = 60.0) -> dict:
    deadline = time.monotonic() + timeout
    descriptor = home / "service.json"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"frozen daemon exited with {process.returncode}")
        try:
            data = json.loads(descriptor.read_text("utf-8"))
            if data.get("shared") and isinstance(data.get("port"), int):
                return data
        except (OSError, UnicodeError, ValueError):
            pass
        time.sleep(0.1)
    raise TimeoutError("frozen host-managed daemon did not publish service.json")


def _admin(client: httpx.Client, method: str, path: str, /, **payload):
    response = client.request(method, path, json=payload or None)
    if response.status_code >= 400:
        raise RuntimeError(f"{method} {path}: {response.status_code} {response.text[:500]}")
    try:
        return response.json()
    except ValueError:
        return {}


def _source(client: httpx.Client, owner_path: str, source_id: str) -> dict:
    """Read a source through the supported list route and select its row."""
    value = _admin(client, "GET", owner_path + "/sources")
    rows = value.get("sources", []) if isinstance(value, dict) else value
    for row in rows or []:
        if row.get("source_id") == source_id:
            return row
    raise RuntimeError(f"source {source_id!r} not returned by {owner_path}/sources")


def _rpc(proc: subprocess.Popen, packet: dict, timeout: float = 180.0) -> dict:
    """Send one JSON-line MCP packet and return its matching response."""
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write((json.dumps(packet, ensure_ascii=False) + "\n").encode("utf-8"))
    proc.stdin.flush()
    ident = packet.get("id")
    end = time.monotonic() + timeout
    lines = getattr(proc, "_frozen_lines", None)
    if lines is None:
        lines = queue.Queue()
        setattr(proc, "_frozen_lines", lines)
        def reader():
            assert proc.stdout is not None
            for line in proc.stdout:
                lines.put(line)
            lines.put(None)
        threading.Thread(target=reader, daemon=True).start()
    while time.monotonic() < end:
        try:
            line = lines.get(timeout=max(0.05, end - time.monotonic()))
        except queue.Empty:
            raise TimeoutError(f"timed out waiting for MCP packet {ident!r}")
        if line is None:
            raise RuntimeError("frozen slim_stdio child exited before MCP response")
        if not line:
            raise RuntimeError("frozen slim_stdio child exited before MCP response")
        try:
            value = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            continue
        if value.get("method") == "notifications/progress" and hasattr(proc, "progress_messages"):
            proc.progress_messages.append(value["params"].get("message"))
        if ident is None or value.get("id") == ident:
            if value.get("error"):
                raise RuntimeError(f"MCP error: {value['error']}")
            return value
    raise TimeoutError(f"timed out waiting for MCP packet {ident!r}")


@contextmanager
def _stdio(exe: Path, env: dict[str, str]):
    process = subprocess.Popen(
        [str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, env=env, creationflags=CREATE_NO_WINDOW,
    )
    try:
        _rpc(process, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                       "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                                  "clientInfo": {"name": "wave-b-check", "version": "1"}}})
        process.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
        process.stdin.flush()
        tools = _rpc(process, {"jsonrpc": "2.0", "id": 2, "method": "tools/list",
                               "params": {}})
        names = {row.get("name") for row in tools.get("result", {}).get("tools", [])}
        if names != {"add_data_file", "data_status", "list_data", "ask"}:
            raise RuntimeError(f"unexpected frozen MCP tool set: {sorted(names)}")
        yield process
    finally:
        if process.poll() is None:
            try:
                assert process.stdin is not None
                process.stdin.close()
            except OSError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


def _call(proc: subprocess.Popen, ident: int, name: str, arguments: dict) -> dict:
    result = _rpc(proc, {"jsonrpc": "2.0", "id": ident, "method": "tools/call",
                         "params": {"name": name, "arguments": arguments,
                                  **({"_meta": {"progressToken": ident}} if hasattr(proc, "progress_messages") else {})}})
    value = result.get("result", {})
    structured = value.get("structuredContent")
    if isinstance(structured, dict):
        return structured.get("result", structured)
    content = value.get("content") or []
    if content and isinstance(content[0], dict):
        text = content[0].get("text", "")
        try:
            return json.loads(text)
        except ValueError:
            return {"result": text}
    return value


def _make_pdf(path: Path, text: str):
    """Write a tiny valid PDF with a text object and an xref table."""
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)").encode("latin1", "replace")
    stream = b"BT /F1 14 Tf 72 720 Td (" + safe + b") Tj ET\n"
    objects.append(b"5 0 obj\n<< /Length " + str(len(stream)).encode() +
                   b" >>\nstream\n" + stream + b"endstream\nendobj\n")
    body = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)
    xref = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    body.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        body.extend(f"{offset:010d} 00000 n \n".encode())
    body.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    path.write_bytes(body)


def _make_cid_pdf(path: Path, text: str):
    """Write a PDF Type0/Identity-H page without a ToUnicode map.

    pdfplumber reports ``(cid:N)`` for this font.  The engine must then use its
    PDFium fallback, which is why this file is indexed alongside the ordinary
    PDF in the frozen check.
    """
    code = text.encode("ascii", "replace")
    stream = b"BT /F1 14 Tf 72 720 Td <" + b"".join(f"{b:04X}".encode() for b in code) + b"> Tj ET\n"
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"endstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type0 /BaseFont /FrozenCID /Encoding /Identity-H /DescendantFonts [6 0 R] >>\nendobj\n",
        b"6 0 obj\n<< /Type /Font /Subtype /CIDFontType2 /BaseFont /FrozenCID /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 1000 /CIDToGIDMap /Identity /FontDescriptor 7 0 R >>\nendobj\n",
        b"7 0 obj\n<< /Type /FontDescriptor /FontName /FrozenCID /Flags 4 /FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>\nendobj\n",
    ]
    body = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)
    xref = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    body.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        body.extend(f"{offset:010d} 00000 n \n".encode())
    body.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    path.write_bytes(body)


def _make_inputs(root: Path):
    import openpyxl
    from docx import Document

    csv = root / "orders.csv"
    csv.write_text("name,amount\na,42\nb,68\n", encoding="utf-8")
    xlsx = root / "global.xlsx"
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "orders"
    sheet.append(["item", "amount"])
    sheet.append(["alpha", 12])
    sheet.append(["beta", 98])
    workbook.save(xlsx)
    workbook.close()
    md = root / "guide.md"
    md.write_text("# Frozen guide\nTravel allowance 2026年 ¥1,200\n", encoding="utf-8")
    docx = root / "rules.docx"
    document = Document()
    document.add_heading("费用规则", level=1)
    document.add_paragraph("出差报销上限为 1200 元。")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "项目"
    table.cell(0, 1).text = "金额"
    table.cell(1, 0).text = "交通"
    table.cell(1, 1).text = "1200"
    document.save(docx)
    pdf = root / "guide.pdf"
    _make_pdf(pdf, "Frozen PDF reimbursement 1200")
    cid_pdf = root / "cid-guide.pdf"
    _make_cid_pdf(cid_pdf, "CID fallback 1200")
    rules_json = root / "rules.json"
    rules_json.write_text(json.dumps([{"title": "reimbursement_limit",
                                       "display_title": "报销上限",
                                       "content": "报销上限为 1200 元。",
                                       "rule_key": "reimbursement_limit"}],
                                      ensure_ascii=False), encoding="utf-8")
    descriptions_csv = root / "descriptions.csv"
    descriptions_csv.write_text("table,column,description\norders,amount,订单金额（人民币）\n",
                                encoding="utf-8")
    return csv, xlsx, md, docx, pdf, cid_pdf, rules_json, descriptions_csv


def _check_cid_fixture(path: Path):
    # Keep this source-side assertion close to the generated fixture.  In the
    # frozen run the same parser is bundled, so this also catches omitted
    # pypdfium2/pypdfium2_raw hidden imports before indexing starts.
    from rubik_engine.documents.parsing import _pdfium_text, parse_file
    recovered = _pdfium_text(path, 0)
    if "1200" not in recovered:
        raise RuntimeError(f"PDFium did not recover CID text: {recovered!r}")
    pages = parse_file(path)
    if not pages or "1200" not in pages[0].text:
        raise RuntimeError("CID PDF parser did not preserve recovered text")


def _preview(api: httpx.Client, base_path: str, path: Path, kind: str,
             *, force_model_conversion: bool = False, chat: dict | None = None, source_id=None):
    payload = {
        "kind": kind, "path": str(path),
        "force_model_conversion": force_model_conversion,
    }
    if source_id:
        payload["logical_source_id"] = source_id
    if chat is not None:
        payload["chat"] = chat
    response = api.post(base_path + "/knowledge/convert-preview", json=payload)
    if response.status_code >= 400:
        raise RuntimeError(f"preview start failed: {response.status_code} {response.text[:500]}")
    initial = response.json()
    preview_id = initial.get("preview_id") or initial.get("id")
    if not preview_id:
        raise RuntimeError(f"preview response has no id: {initial}")
    end = time.monotonic() + 180
    current = initial
    while time.monotonic() < end:
        if current.get("status") in {"ready", "completed", "failed", "needs_model_conversion"}:
            break
        current = api.get(base_path + "/knowledge/previews/" + preview_id).json()
        time.sleep(.1)
    if current.get("status") == "needs_model_conversion":
        raise RuntimeError(f"unexpected model conversion request: {current}")
    if current.get("status") == "failed":
        raise RuntimeError(f"preview failed: {current}")
    items = current.get("items") or initial.get("items") or []
    if not isinstance(items, list):
        raise RuntimeError(f"preview items are not a list: {current}")
    commit_id = "frozen-v4-" + secrets.token_hex(8)
    commit = api.post(base_path + "/knowledge/previews/" + preview_id + "/commit",
                      json={"commit_id": commit_id, "items": items})
    if commit.status_code >= 400:
        raise RuntimeError(f"preview commit failed: {commit.status_code} {commit.text[:500]}")
    again = api.post(base_path + "/knowledge/previews/" + preview_id + "/commit",
                     json={"commit_id": commit_id, "items": items})
    if again.status_code != commit.status_code or again.text != commit.text:
        raise RuntimeError("preview commit is not idempotent")
    return current, commit.json()


def _poll_ready(proc: subprocess.Popen, path: Path, ident: int, timeout: float = 240.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        row = _call(proc, ident, "data_status", {"source": path.name})
        file = row.get("file") if isinstance(row, dict) else None
        if file and file.get("state") == "ready":
            return file
        if file and file.get("state") == "failed":
            raise RuntimeError(f"frozen import failed: {file}")
        ident += 1
        time.sleep(0.25)
    raise TimeoutError(f"frozen import did not become ready: {path.name}")


def run(exe: Path, weights: Path):
    if not exe.is_file():
        raise FileNotFoundError(exe)
    if not weights.exists():
        raise FileNotFoundError(weights)
    root = Path(tempfile.mkdtemp(prefix="umeko-v4-frozen-", dir=os.environ.get("TEMP")))
    daemon = None
    try:
        chat_url, fake = None, None
        with fake_chat() as (chat_url, fake), document_chat() as (doc_url, doc_fake), \
                conversion_chat() as (conversion_url, conversion_fake):
            home = root / "home"
            admin = secrets.token_urlsafe(32)
            env = _env(root, home, weights, chat_url, "offline")
            daemon = subprocess.Popen(
                [str(exe), "daemon", "--host-managed", str(home)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, env=env, creationflags=CREATE_NO_WINDOW,
            )
            assert daemon.stdin is not None
            daemon.stdin.write((json.dumps({"admin_token": admin}) + "\n").encode())
            daemon.stdin.close()
            descriptor = _wait_descriptor(home, daemon)
            base = f"http://127.0.0.1:{descriptor['port']}"
            with httpx.Client(base_url=base, trust_env=False, timeout=180,
                              headers={"Authorization": "Bearer " + admin}) as api:
                health = api.get("/health").raise_for_status().json()
                capability_file = exe.parent / "capabilities.json"
                if not capability_file.is_file():
                    raise RuntimeError(f"missing frozen capabilities file: {capability_file}")
                capabilities = json.loads(capability_file.read_text("utf-8"))
                if capabilities.get("bridge_version") not in ("0.4.0", "0.5.0"):
                    raise RuntimeError("frozen capability bridge version mismatch")
                if not set(capabilities.get("capabilities", ())) >= _CAPABILITIES:
                    raise RuntimeError(f"frozen capability list mismatch: {capabilities}")
                if health.get("bridge_version") not in ("0.4.0", "0.5.0"):
                    raise RuntimeError("health bridge version mismatch")
                if not set(health.get("capabilities", ())) >= _CAPABILITIES:
                    raise RuntimeError("health capability list mismatch")
                if health.get("document_formats") != _DOCUMENT_FORMATS:
                    raise RuntimeError(f"health document formats mismatch: {health.get('document_formats')}")
                if capabilities.get("document_formats") != _DOCUMENT_FORMATS:
                    raise RuntimeError("frozen capability document formats mismatch")

                sid = secrets.token_hex(8)
                session_token = secrets.token_urlsafe(32)
                registered = _admin(api, "POST", "/admin/sessions",
                                    session_id=sid, token=session_token,
                                    read_scopes=[{"kind": "global", "id": "global"}])
                if registered.get("session_id") != sid:
                    raise RuntimeError("session registration failed")
                docs_sid = secrets.token_hex(8)
                docs_token = secrets.token_urlsafe(32)
                _admin(api, "POST", "/admin/sessions", session_id=docs_sid,
                       token=docs_token)
                csv, xlsx, md, docx, pdf, cid_pdf, rules_json, descriptions_csv = _make_inputs(root)
                _check_cid_fixture(cid_pdf)

                # Exercise the document-only path in a session that has no
                # table source yet.  This catches accidental table discovery
                # and checks the citation fields produced by the real parser.
                docs_env = _env(root, home, weights, doc_url, "offline", docs_token)
                with _stdio(exe, docs_env) as docs_pipe:
                    document_ids = []
                    for document in (md, docx, pdf, cid_pdf):
                        response = _admin(api, "POST", f"/admin/sessions/{docs_sid}/documents",
                                          path=str(document), display_name=document.name)
                        document_ids.append(response.get("id") or response.get("document_id"))
                    if not all(document_ids):
                        raise RuntimeError(f"document indexing returned no ids: {document_ids}")
                    doc_fake.doc_id = document_ids[0]
                    doc_fake.rule_id = _admin(api, "POST", f"/admin/sessions/{docs_sid}/rules",
                                              title="currency", content="Include amount")["id"]
                    document_answer = _call(docs_pipe, 3, "ask", {"question": "报销上限是多少？"})
                    if document_answer.get("sql") is not None or document_answer.get("csv") is not None:
                        raise RuntimeError(f"document-only ask unexpectedly returned SQL: {document_answer}")
                    if not document_answer.get("citations"):
                        raise RuntimeError(f"document-only ask returned no citation: {document_answer}")
                    citation = document_answer["citations"][0]
                    if not citation.get("verbatim") or "2026年 ¥1,200" not in citation.get("quote", ""):
                        raise RuntimeError(f"document citation is not verbatim: {citation}")

                child_env = _env(root, home, weights, chat_url, "offline", session_token)
                with _stdio(exe, child_env) as pipe:
                    _call(pipe, 3, "add_data_file", {"path": str(csv)})
                    _poll_ready(pipe, csv, 4)
                    listed = _call(pipe, 5, "list_data", {})
                    if not listed:
                        raise RuntimeError("frozen list_data returned no sources")
                    answer = _call(pipe, 6, "ask", {"question": "订单金额总共是多少？"})
                    if not isinstance(answer, dict) or not answer.get("csv"):
                        raise RuntimeError(f"frozen SQL ask did not return CSV: {answer}")

                    # A global XLSX source exercises admin source publication and
                    # scope visibility.  It is intentionally added without a
                    # model, keeping this part deterministic.
                    global_row = _admin(api, "POST", "/admin/scopes/global/sources",
                                        path=str(xlsx), name="frozen-global")
                    source_id = global_row.get("source_id")
                    if not source_id:
                        raise RuntimeError(f"global source missing id: {global_row}")
                    end = time.monotonic() + 240
                    while time.monotonic() < end:
                        current = _source(api, "/admin/scopes/global", source_id)
                        if current.get("state") == "ready":
                            break
                        if current.get("state") == "failed":
                            raise RuntimeError(f"global source failed: {current}")
                        time.sleep(.5)
                    else:
                        raise TimeoutError("global xlsx source did not become ready")

                    rule = _admin(api, "POST", "/admin/scopes/global/rules",
                                  title="global_reimbursement", content="amount is reported in yuan",
                                  logical_source_id=source_id)
                    if not rule.get("id"):
                        raise RuntimeError(f"global rule was not persisted: {rule}")
                    description = _admin(api, "PUT", "/admin/scopes/global/descriptions",
                                         items=[{"logical_source_id": source_id, "table_name": "orders",
                                                 "column_name": "amount", "content": "订单金额"}])
                    if not description:
                        raise RuntimeError("global description write returned no data")
                    # Register a second session and prove session-owned rule
                    # reads stay isolated while both sessions can see Global.
                    sid_b = secrets.token_hex(8)
                    token_b = secrets.token_urlsafe(32)
                    _admin(api, "POST", "/admin/sessions", session_id=sid_b,
                           token=token_b,
                           read_scopes=[{"kind": "global", "id": "global"}])
                    _admin(api, "POST", f"/admin/sessions/{sid}/rules",
                           title="session_a_rule", content="A-only")
                    _admin(api, "POST", f"/admin/sessions/{sid_b}/rules",
                           title="session_b_rule", content="B-only")
                    a_rules = _admin(api, "GET", f"/admin/sessions/{sid}/rules")
                    b_rules = _admin(api, "GET", f"/admin/sessions/{sid_b}/rules")
                    if not any(x.get("title") == "session_a_rule" for x in a_rules.get("rules", [])):
                        raise RuntimeError("session A rule missing")
                    if any(x.get("title") == "session_b_rule" for x in a_rules.get("rules", [])):
                        raise RuntimeError("session B rule leaked into session A")
                    if not any(x.get("title") == "session_b_rule" for x in b_rules.get("rules", [])):
                        raise RuntimeError("session B rule missing")
                    session_b_env = _env(root, home, weights, chat_url, "offline", token_b)
                    with _stdio(exe, session_b_env) as pipe_b:
                        ask_a = _call(pipe, 8, "ask", {"question": "Global sales total?",
                                                          "source": source_id})
                        ask_b = _call(pipe_b, 3, "ask", {"question": "Global sales total?",
                                                            "source": source_id})
                    for label, value in (("session A", ask_a), ("session B", ask_b)):
                        used = value.get("used_sources") or [] if isinstance(value, dict) else []
                        if not any(row.get("source_id") == current["engine_id"] for row in used):
                            raise RuntimeError(f"{label} could not ask Global source: {value}")
                    before_id = current["engine_id"]
                    rebuild = _admin(api, "POST",
                                     f"/admin/scopes/global/sources/{source_id}/rebuild",
                                     path=str(xlsx))
                    if rebuild.get("source_id") != source_id:
                        raise RuntimeError(f"global rebuild did not preserve source id: {rebuild}")
                    end = time.monotonic() + 300
                    while time.monotonic() < end:
                        current = _source(api, "/admin/scopes/global", source_id)
                        if current.get("state") == "ready" and not current.get("pending_rebuild"):
                            break
                        if current.get("state") == "failed":
                            raise RuntimeError(f"global rebuild failed: {current}")
                        time.sleep(.5)
                    else:
                        raise TimeoutError("global blue-green rebuild did not become ready")
                    descriptions = _admin(api, "GET", f"/admin/scopes/global/descriptions?source_id={source_id}")
                    description_rows = (descriptions.get("items", descriptions.get("descriptions"))
                                        if isinstance(descriptions, dict) else descriptions)
                    if current["engine_id"] == before_id:
                        raise RuntimeError("no physical swap")
                    start = len(fake.requests)
                    _call(pipe, 9, "ask", {"question": "Global orders total?", "source": source_id})
                    context = json.dumps(fake.requests[start:], ensure_ascii=False)
                    if not all(text in context for text in ("订单金额", "amount is reported in yuan", "A-only")) or "B-only" in context:
                        raise RuntimeError("incorrect knowledge after swap")
                    if not description_rows:
                        raise RuntimeError("global descriptions were lost during rebuild")

                    # Standard formats must remain deterministic.  Capture the
                    # fixture request count around each complete preview and
                    # commit, including the persisted idempotent second commit.
                    count = len(fake.requests)
                    _preview(api, f"/admin/sessions/{sid}", rules_json, "rules")
                    if len(fake.requests) != count:
                        raise RuntimeError("standard JSON rule preview contacted the model")
                    count = len(fake.requests)
                    _preview(api, "/admin/scopes/global", descriptions_csv, "descriptions", source_id=source_id)
                    if len(fake.requests) != count:
                        raise RuntimeError("standard CSV description preview contacted the model")
                    nonstandard = root / "nonstandard.json"
                    nonstandard.write_text('{"freeform": "convert me"}', encoding="utf-8")
                    count = len(fake.requests)
                    probe = api.post(f"/admin/sessions/{sid}/knowledge/convert-preview",
                                     json={"kind": "rules", "path": str(nonstandard)})
                    if probe.status_code >= 400:
                        raise RuntimeError(f"nonstandard preview was rejected: {probe.status_code}")
                    if probe.json().get("error_code") != "needs_model_conversion":
                        raise RuntimeError(f"nonstandard preview did not request conversion: {probe.text}")
                    if len(fake.requests) != count:
                        raise RuntimeError("nonstandard preview called model before force flag")
                    _preview(api, f"/admin/sessions/{sid}", docx, "rules",
                             force_model_conversion=True,
                             chat={"url": conversion_url, "key": "local", "model": "offline"})
                    if not conversion_fake.calls:
                        raise RuntimeError("forced DOCX conversion did not call the loopback converter")

                # Cold-readable admin state and MCP endpoint authorization are
                # part of the host-managed contract.
                _source(api, "/admin/scopes/global", source_id)
                mcp_admin = api.post("/mcp", json={"jsonrpc": "2.0", "id": 10,
                                                   "method": "tools/list", "params": {}})
                if mcp_admin.status_code != 403:
                    raise RuntimeError(f"admin MCP endpoint was not denied: {mcp_admin.status_code}")
    finally:
        if daemon is not None and daemon.poll() is None:
            try:
                httpx.post(base + "/retire", headers={"Authorization": "Bearer " + admin},
                           trust_env=False, timeout=5)
            except (httpx.HTTPError, UnboundLocalError):
                daemon.terminate()
            try:
                daemon.wait(timeout=15)
            except subprocess.TimeoutExpired:
                daemon.kill()
                daemon.wait(timeout=15)
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
    print("check_frozen_v4: PASS")
