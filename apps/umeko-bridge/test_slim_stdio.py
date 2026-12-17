"""Protocol tests for the standard-library host-managed stdio adapter."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import random


class _Handler(BaseHTTPRequestHandler):
    mode = "ok"
    requests = []

    def log_message(self, *_args):
        pass

    def do_GET(self):
        self.__class__.requests.append(("GET", self.path, dict(self.headers)))
        if self.mode == "unauthorized":
            self.send_response(401)
            self.end_headers()
            return
        if self.path != "/health":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({"pid": os.getpid(), "started": 1, "shared": True}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        self.__class__.requests.append(("POST", self.path, dict(self.headers), json.loads(body)))
        if self.path.startswith("/cancel/"):
            self.send_response(202)
            self.end_headers()
            return
        if self.mode == "unauthorized":
            self.send_response(401)
            self.end_headers()
            return
        message = json.loads(body)
        self.send_response(200)
        if message.get("method") == "tools/call":
            payload = json.dumps(
                {"jsonrpc": "2.0", "method": "notifications/progress",
                 "params": {"progress": 1, "message": "working"}}
            )
            result = json.dumps(
                {"jsonrpc": "2.0", "id": message.get("id"),
                 "result": {"content": [{"type": "text", "text": "ok"}]}}
            )
            raw = ("event: message\n\ndata: " + payload + "\n\n" +
                   "event: message\n\ndata: " + result + "\n\n").encode()
            self.send_header("Content-Type", "text/event-stream")
        else:
            raw = json.dumps(
                {"jsonrpc": "2.0", "id": message.get("id"),
                 "result": {"protocolVersion": "2025-03-26"}}
            ).encode()
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class SlimStdioTests(unittest.TestCase):
    def setUp(self):
        for _ in range(50):
            try:
                self.server = ThreadingHTTPServer(
                    ("127.0.0.1", random.randrange(30000, 40000)), _Handler
                )
                break
            except OSError:
                continue
        else:
            self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        _Handler.mode = "ok"
        _Handler.requests = []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "service.json").write_text(
            json.dumps({"port": self.server.server_port, "pid": os.getpid(),
                        "started": 1, "shared": True}), encoding="utf-8"
        )

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.temp.cleanup()

    def env(self):
        value = dict(os.environ)
        value.update(
            RUBIK_HOME=str(self.root), RUBIK_SHARED_MODE="1",
            RUBIK_SESSION_TOKEN="session-token-0123456789",
            RUBIK_CHAT_URL="http://127.0.0.1:9/v1", RUBIK_CHAT_KEY="key",
            RUBIK_CHAT_MODEL="model", PYTHONPATH=str(Path(__file__).parent),
        )
        return value

    def run_adapter(self, lines):
        command = [sys.executable, str(Path(__file__).with_name("slim_stdio.py"))]
        started = time.monotonic()
        result = subprocess.run(command, input="\n".join(lines) + "\n",
                                text=True, capture_output=True, env=self.env(),
                                timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return result, time.monotonic() - started

    def test_json_and_sse_forwarding_with_headers(self):
        result, _ = self.run_adapter([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {}}),
        ])
        self.assertEqual(result.returncode, 0, result.stderr)
        messages = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        self.assertTrue(any(value.get("id") == 1 and "result" in value for value in messages))
        self.assertTrue(any(value.get("id") == 2 and "result" in value for value in messages))
        posts = [item for item in _Handler.requests if item[0] == "POST" and item[1] == "/mcp"]
        self.assertTrue(posts)
        self.assertEqual(posts[0][2]["Authorization"], "Bearer session-token-0123456789")
        model_header = next(value for key, value in posts[0][2].items()
                            if key.lower() == "x-rubik-model")
        self.assertEqual(model_header, "bW9kZWw=")

    def test_revoked_token_fails_fast(self):
        _Handler.mode = "unauthorized"
        result, elapsed = self.run_adapter([
            json.dumps({"jsonrpc": "2.0", "id": 7, "method": "initialize", "params": {}})
        ])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLess(elapsed, 5)
        message = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(message["id"], 7)
        self.assertIn("error", message)

    def test_no_sdk_imports(self):
        script = ("import sys; import slim_stdio; "
                  "assert 'mcp' not in sys.modules; assert 'httpx' not in sys.modules; "
                  "assert 'rubik' not in sys.modules")
        result = subprocess.run([sys.executable, "-c", script], env=self.env(),
                                capture_output=True, text=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
