"""Small standard-library MCP stdio adapter for host-managed sessions.

This module is intentionally independent from ``rubik``, MCP and HTTPX.  A
frozen stdio child only needs a JSON line codec and one loopback HTTP client,
so importing it does not load the engine, NumPy, OpenBLAS or the MCP SDK.
"""

import base64
import http.client
import json
import os
from pathlib import Path
import secrets
import sys
import threading
import time


BUSY = "正在准备数据功能，请稍候。"
CHAT_FIELDS = ("URL", "KEY", "MODEL")
POLL_SECONDS = 60.0
UNAUTHORIZED_GRACE = 2.5


def _home():
    value = os.environ.get("RUBIK_HOME", "").strip()
    if not value and len(sys.argv) > 1 and sys.argv[1] not in {
        "daemon", "launch-daemon", "engine", "embed"
    }:
        value = sys.argv[1]
    return Path(value).expanduser() if value else None


def _descriptor(root):
    if root is None:
        return None
    try:
        value = json.loads((root / "service.json").read_text("utf-8"))
        if (
            not value.get("shared")
            or "token" in value
            or "admin_token" in value
            or not isinstance(value.get("port"), int)
            or not 30000 <= value["port"] < 40000
            or not isinstance(value.get("pid"), int)
            or value["pid"] <= 0
            or not value.get("started")
        ):
            return None
        return value
    except (OSError, UnicodeError, ValueError, TypeError):
        return None


def _headers(info, call_id, *, export_dir=""):
    token = os.environ.get("RUBIK_SESSION_TOKEN", "")
    headers = {
        "Authorization": "Bearer " + token,
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "MCP-Protocol-Version": os.environ.get("MCP_PROTOCOL_VERSION", "2025-03-26"),
        "X-Rubik-Call-Id": call_id,
        "X-Rubik-Export-Dir": base64.b64encode(export_dir.encode("utf-8")).decode("ascii"),
    }
    for field in CHAT_FIELDS:
        value = os.environ.get("RUBIK_CHAT_" + field, "")
        headers["X-Rubik-" + field] = base64.b64encode(value.encode("utf-8")).decode("ascii")
    return headers


def _json_error(request_id, code, message):
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    }


class Adapter:
    def __init__(self, root):
        self.root = root
        self.output_lock = threading.Lock()
        self.cancel_lock = threading.Lock()
        self.cancelled = set()
        self.active = {}
        self.workers = set()
        self.worker_lock = threading.Lock()
        self.stopped = threading.Event()

    def write(self, value):
        raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        with self.output_lock:
            sys.stdout.write(raw + "\n")
            sys.stdout.flush()

    def progress(self, request_id, started):
        elapsed = int(time.monotonic() - started)
        self.write(
            {
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": {
                    "progressToken": request_id,
                    "progress": elapsed,
                    "total": 60,
                    "message": BUSY,
                },
            }
        )

    def is_cancelled(self, request_id):
        with self.cancel_lock:
            return request_id in self.cancelled

    def mark_cancelled(self, request_id):
        with self.cancel_lock:
            self.cancelled.add(request_id)

    def clear_cancelled(self, request_id):
        with self.cancel_lock:
            self.cancelled.discard(request_id)

    def poll_service(self, request_id):
        started = time.monotonic()
        unauthorized = None
        last_notice = 0.0
        while time.monotonic() - started < POLL_SECONDS:
            info = _descriptor(self.root)
            if info:
                try:
                    conn = http.client.HTTPConnection("127.0.0.1", info["port"], timeout=0.35)
                    headers = _headers(info, "health-" + secrets.token_hex(4))
                    conn.request("GET", "/health", headers=headers)
                    response = conn.getresponse()
                    raw_health = response.read()
                    conn.close()
                    if response.status == 401:
                        unauthorized = unauthorized or time.monotonic()
                        if time.monotonic() - unauthorized >= UNAUTHORIZED_GRACE:
                            return None, "session token rejected"
                    elif 200 <= response.status < 300:
                        try:
                            health = json.loads(raw_health.decode("utf-8"))
                        except (UnicodeError, ValueError):
                            health = None
                        if (isinstance(health, dict)
                                and health.get("pid") == info["pid"]
                                and health.get("started") == info["started"]):
                            return info, None
                    else:
                        unauthorized = None
                except (OSError, http.client.HTTPException):
                    unauthorized = None
            now = time.monotonic()
            if now - last_notice >= 0.5:
                self.progress(request_id, started)
                last_notice = now
            if self.is_cancelled(request_id):
                return None, "cancelled"
            time.sleep(0.1)
        return None, "daemon did not become ready"

    def cancel_remote(self, info, call_id):
        if not info:
            return
        try:
            conn = http.client.HTTPConnection("127.0.0.1", info["port"], timeout=1.0)
            body = b"{}"
            conn.request(
                "POST",
                "/cancel/" + call_id,
                body=body,
                headers={
                    **_headers(info, call_id),
                    "Content-Length": str(len(body)),
                },
            )
            response = conn.getresponse()
            response.read()
            conn.close()
        except (OSError, http.client.HTTPException):
            pass

    def request(self, message):
        request_id = message.get("id")
        call_id = secrets.token_urlsafe(24)
        self.clear_cancelled(request_id)
        info, reason = self.poll_service(request_id)
        if not info:
            if reason == "cancelled":
                return
            if request_id is not None:
                self.write(_json_error(request_id, -32001, reason or "daemon unavailable"))
            return
        export_dir = os.environ.get("RUBIK_EXPORT_DIR", "") if message.get("method") == "tools/call" else ""
        headers = _headers(info, call_id, export_dir=export_dir)
        body = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        conn = None
        self.active[request_id] = (info, call_id)
        try:
            conn = http.client.HTTPConnection("127.0.0.1", info["port"], timeout=None)
            conn.request(
                "POST",
                "/mcp",
                body=body,
                headers={**headers, "Content-Length": str(len(body))},
            )
            response = conn.getresponse()
            if response.status == 401:
                if request_id is not None:
                    self.write(_json_error(request_id, -32001, "session token rejected"))
                return
            if response.status >= 400:
                if request_id is not None:
                    self.write(_json_error(request_id, -32603, "daemon returned HTTP %d" % response.status))
                return
            content_type = response.getheader("Content-Type", "").lower()
            if "text/event-stream" in content_type:
                self._read_sse(response, request_id)
            else:
                data = self._read_body(response)
                if request_id is not None and data:
                    try:
                        self.write(json.loads(data.decode("utf-8")))
                    except (UnicodeError, ValueError):
                        self.write(_json_error(request_id, -32700, "invalid JSON response"))
        except (OSError, http.client.HTTPException):
            if request_id is not None and not self.is_cancelled(request_id):
                self.write(_json_error(request_id, -32002, "daemon connection failed"))
        finally:
            self.active.pop(request_id, None)
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
            self.clear_cancelled(request_id)

    @staticmethod
    def _read_body(response):
        chunks = []
        while True:
            try:
                chunk = response.read(65536)
                if chunk:
                    chunks.append(chunk)
                if not chunk:
                    return b"".join(chunks)
            except TimeoutError:
                continue

    def _read_sse(self, response, request_id):
        data_lines = []
        while True:
            if self.is_cancelled(request_id):
                return
            try:
                line = response.readline()
            except TimeoutError:
                continue
            if not line:
                if request_id is not None:
                    self.write(_json_error(request_id, -32002, "SSE stream ended"))
                return
            line = line.rstrip(b"\r\n")
            if line.startswith(b"data:"):
                data_lines.append(line[5:].lstrip())
            elif not line:
                if not data_lines:
                    continue
                payload = b"\n".join(data_lines)
                data_lines.clear()
                try:
                    value = json.loads(payload.decode("utf-8"))
                except (UnicodeError, ValueError):
                    if request_id is not None:
                        self.write(_json_error(request_id, -32700, "invalid SSE JSON"))
                    return
                self.write(value)
                if isinstance(value, dict) and ("result" in value or "error" in value):
                    return

    def handle(self, message):
        if not isinstance(message, dict):
            return
        if message.get("method") == "notifications/cancelled":
            params = message.get("params") or {}
            request_id = params.get("requestId", params.get("request_id"))
            self.mark_cancelled(request_id)
            active = self.active.get(request_id)
            if active:
                threading.Thread(target=self.cancel_remote, args=active, daemon=True).start()
            return
        worker = threading.Thread(target=self.request, args=(message,), daemon=True)
        with self.worker_lock:
            self.workers = {w for w in self.workers if w.is_alive()}
            self.workers.add(worker)
        worker.start()

    def run(self):
        for line in sys.stdin:
            if self.stopped.is_set():
                break
            try:
                message = json.loads(line)
            except (UnicodeError, ValueError):
                self.write(_json_error(None, -32700, "invalid JSON"))
                continue
            self.handle(message)
        self.stopped.set()
        while True:
            with self.worker_lock:
                workers = [worker for worker in self.workers if worker.is_alive()]
            if not workers:
                return
            for worker in workers:
                worker.join(0.1)


def main():
    if os.environ.get("RUBIK_SHARED_MODE") != "1" or not os.environ.get("RUBIK_SESSION_TOKEN"):
        return 2
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    adapter = Adapter(_home())
    adapter.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
