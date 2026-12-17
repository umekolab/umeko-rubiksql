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
import socket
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


class Call:
    def __init__(self, message):
        self.message = message
        self.id = message.get("id")
        self.call_id = secrets.token_urlsafe(24)
        self.cancelled = threading.Event()
        self.info = self.sock = None
        self.progress_token = ((message.get("params") or {}).get("_meta") or {}).get("progressToken")


class Adapter:
    def __init__(self, root):
        self.root = root
        self.lock = threading.RLock()
        self.discovery = threading.Lock()
        self.ready = None
        self.active = {}
        self.stopped = threading.Event()

    def is_cancelled(self, call):
        return self.stopped.is_set() or call.cancelled.is_set()

    def write(self, value, call=None):
        with self.lock:
            if self.stopped.is_set() or (call and self.is_cancelled(call)):
                return
            if value.get("method") == "notifications/progress":
                if not call or call.id is None or call.progress_token is None:
                    return
                value["params"]["progressToken"] = call.progress_token
            try:
                print(json.dumps(value, ensure_ascii=False, separators=(",", ":")), flush=True)
            except BrokenPipeError:
                self.stopped.set()

    def error(self, call, code, message):
        if call.id is not None:
            self.write(_json_error(call.id, code, message), call)

    def poll_service(self, call):
        started = time.monotonic()
        last_notice = unauthorized = None
        while not self.is_cancelled(call):
            now = time.monotonic()
            if now - started >= POLL_SECONDS:
                return None, "daemon did not become ready"
            info = _descriptor(self.root)
            if info:
                conn = http.client.HTTPConnection("127.0.0.1", info["port"], timeout=.25)
                try:
                    conn.connect()
                    conn.sock.settimeout(2.0)
                    conn.request("GET", "/health?live=1", headers={
                        "Authorization": "Bearer " + os.environ["RUBIK_SESSION_TOKEN"]})
                    response = conn.getresponse()
                    body = response.read()
                    if response.status == 401:
                        unauthorized = unauthorized or time.monotonic()
                        if time.monotonic() - unauthorized >= UNAUTHORIZED_GRACE:
                            return None, "session token rejected"
                    elif response.status == 200:
                        health = json.loads(body)
                        if (health.get("pid") == info["pid"] and health.get("started") == info["started"]
                                and not health.get("exiting")):
                            return {k: info[k] for k in ("port", "pid", "started")}, None
                except (OSError, http.client.HTTPException, ValueError):
                    pass
                finally:
                    conn.close()
            if call.id is not None and call.progress_token is not None and (
                    last_notice is None or now - last_notice >= .5):
                self.write(dict(jsonrpc="2.0", method="notifications/progress",
                                params=dict(progress=int(now-started), total=60, message=BUSY)), call)
                last_notice = now
            call.cancelled.wait(.1)
        return None, "cancelled"

    def discover(self, call):
        with self.discovery:
            if self.ready is None and not self.is_cancelled(call):
                self.ready, reason = self.poll_service(call)
                if self.ready is None:
                    self.error(call, -32001, reason)
            return self.ready

    def invalidate(self, info):
        with self.discovery:
            if self.ready is info:
                self.ready = None

    def cancel_remote(self, info, call_id):
        conn = http.client.HTTPConnection("127.0.0.1", info["port"], timeout=.45)
        try:
            conn.request("POST", "/cancel/" + call_id, body=b"{}", headers=_headers(info, call_id))
            conn.getresponse().read()
        except (OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()

    def cancel(self, call):
        with self.lock:
            if call.cancelled.is_set():
                return None
            call.cancelled.set()
            info, sock = call.info, call.sock
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()
        if info:
            worker = threading.Thread(target=self.cancel_remote, args=(info, call.call_id), daemon=True)
            worker.start()
            return worker

    def request(self, call):
        try:
            for attempt in range(2):
                info = self.discover(call)
                if not info or self.is_cancelled(call):
                    return
                conn = http.client.HTTPConnection("127.0.0.1", info["port"], timeout=.25)
                sent = False
                try:
                    conn.connect()
                    conn.sock.settimeout(None)
                    with self.lock:
                        if self.is_cancelled(call):
                            return
                        call.sock = conn.sock
                        call.info = info
                    folder = os.getenv("RUBIK_EXPORT_DIR", "") if call.message.get("method") == "tools/call" else ""
                    headers = _headers(info, call.call_id, export_dir=folder)
                    if self.is_cancelled(call):
                        return
                    # After transmission starts, a lost response must never replay a tool.
                    sent = True
                    conn.request("POST", "/mcp", body=json.dumps(call.message).encode(), headers=headers)
                    response = conn.getresponse()
                    if response.status in (401, 404):
                        self.invalidate(info)
                        if not attempt:
                            continue
                    if response.status >= 400:
                        self.error(call, -32603, "daemon returned HTTP %d" % response.status)
                    elif "text/event-stream" in response.getheader("Content-Type", "").lower():
                        self._read_sse(response, call)
                    else:
                        data = self._read_body(response, call)
                        if call.id is not None and data:
                            self.write(json.loads(data), call)
                    return
                except (OSError, http.client.HTTPException):
                    if self.is_cancelled(call):
                        return
                    self.invalidate(info)
                    if sent or attempt:
                        self.error(call, -32002, "daemon connection failed")
                        return
                except ValueError:
                    self.error(call, -32700, "invalid JSON response")
                    return
                finally:
                    conn.close()
        finally:
            with self.lock:
                if self.active.get(call.id) is call:
                    self.active.pop(call.id)
                self.active.pop(call, None)

    def _read_body(self, response, call):
        chunks = []
        while not self.is_cancelled(call):
            chunk = response.read(65536)
            if not chunk:
                return b"".join(chunks)
            chunks.append(chunk)

    def _read_sse(self, response, call):
        data = []
        while not self.is_cancelled(call):
            line = response.readline()
            if self.is_cancelled(call):
                return
            if not line:
                self.error(call, -32002, "SSE stream ended")
                return
            line = line.rstrip(b"\r\n")
            if line.startswith(b"data:"):
                data.append(line[5:].lstrip())
            elif not line and data:
                value = json.loads(b"\n".join(data))
                data.clear()
                self.write(value, call)
                if "result" in value or "error" in value:
                    return

    def handle(self, message):
        if not isinstance(message, dict):
            return
        if message.get("method") == "notifications/cancelled":
            with self.lock:
                call = self.active.get((message.get("params") or {}).get("requestId"))
                if call:
                    self.cancel(call)
            return
        call = Call(message)
        with self.lock:
            self.active[call.id if call.id is not None else call] = call
        threading.Thread(target=self.request, args=(call,), daemon=True).start()

    def run(self):
        try:
            for line in sys.stdin:
                if self.stopped.is_set():
                    break
                try:
                    self.handle(json.loads(line))
                except (UnicodeError, ValueError):
                    self.write(_json_error(None, -32700, "invalid JSON"))
        finally:
            self.stopped.set()
            with self.lock:
                calls = list(self.active.values())
            deadline = time.monotonic() + 1.0
            workers = [self.cancel(call) for call in calls]
            for worker in workers:
                if worker:
                    worker.join(max(0, deadline-time.monotonic()))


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
