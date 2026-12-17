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
    post_seen = threading.Event()
    cancel_seen = threading.Event()

    def log_message(self, *_args):
        pass

    def do_GET(self):
        self.__class__.requests.append(("GET", self.path, dict(self.headers)))
        if self.mode == "unauthorized":
            self.send_response(401)
            self.end_headers()
            return
        if self.path.split("?", 1)[0] != "/health":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({"pid": os.getpid(), "started": 1, "shared": True,
                           "exiting": self.mode == "exiting"}).encode()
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
            self.__class__.cancel_seen.set()
            self.send_response(202)
            self.end_headers()
            return
        if self.mode == "unauthorized":
            self.send_response(401)
            self.end_headers()
            return
        message = json.loads(body)
        self.__class__.post_seen.set()
        self.send_response(200)
        if self.mode == "hold":
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b"event: message\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{}}\n\n")
            self.wfile.flush()
            self.__class__.cancel_seen.wait(5)
            result = json.dumps({"jsonrpc": "2.0", "id": message.get("id"),
                                 "result": {"content": [{"type": "text", "text": "cancelled"}]}})
            try:
                self.wfile.write(("event: message\ndata: " + result + "\n\n").encode())
                self.wfile.flush()
            except OSError:
                pass
            return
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
        _Handler.post_seen = threading.Event()
        _Handler.cancel_seen = threading.Event()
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

    def run_adapter(self, lines, *, hold=0.6):
        command = [sys.executable, str(Path(__file__).with_name("slim_stdio.py"))]
        started = time.monotonic()
        payload = "\n".join(lines) + ("\n" if lines else "")
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, env=self.env(),
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if payload:
            process.stdin.write(payload)
            process.stdin.flush()
        time.sleep(hold)
        process.stdin.close()
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        stdout = process.stdout.read()
        stderr = process.stderr.read()
        process.stdout.close()
        process.stderr.close()
        result = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
        return result, time.monotonic() - started

    def write_descriptor(self):
        (self.root / "service.json").write_text(
            json.dumps({"port": self.server.server_port, "pid": os.getpid(),
                        "started": 1, "shared": True}), encoding="utf-8"
        )

    def test_json_and_sse_forwarding_with_headers(self):
        result, _ = self.run_adapter([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {}}),
        ])
        self.assertEqual(result.returncode, 0, result.stderr)
        messages = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        self.assertTrue(any(value.get("id") == 1 and "result" in value for value in messages))
        self.assertTrue(any(value.get("id") == 2 and "result" in value for value in messages))
        self.assertFalse(any(value.get("method") == "notifications/progress" for value in messages))
        self.assertFalse(any(value.get("error", {}).get("code") in {-32001, -32002, -32003}
                             for value in messages))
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
        ], hold=3.2)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLess(elapsed, 5)
        message = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(message["id"], 7)
        self.assertIn("error", message)
        health = [item for item in _Handler.requests if item[0] == "GET"]
        self.assertTrue(health)
        self.assertEqual(health[0][1], "/health?live=1")

    def test_service_descriptor_cache_and_busy_progress(self):
        (self.root / "service.json").unlink()
        timer = threading.Timer(0.8, self.write_descriptor)
        timer.start()
        try:
            result, elapsed = self.run_adapter([
                json.dumps({"jsonrpc": "2.0", "id": 8, "method": "initialize",
                            "params": {"_meta": {"progressToken": "boot-8"}}})
            ], hold=1.5)
        finally:
            timer.cancel()
        self.assertEqual(result.returncode, 0, result.stderr)
        messages = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        self.assertTrue(any(value.get("method") == "notifications/progress"
                            and value.get("params", {}).get("message") for value in messages))
        self.assertTrue(any(value.get("id") == 8 and "result" in value for value in messages))
        self.assertGreaterEqual(elapsed, 0.6)

    def test_exiting_service_is_not_admitted_and_cancellation_stops_poll(self):
        _Handler.mode = "exiting"
        command = [sys.executable, str(Path(__file__).with_name("slim_stdio.py"))]
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, env=self.env(),
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 9,
                                        "method": "initialize", "params": {}}) + "\n")
        process.stdin.flush()
        time.sleep(0.6)
        process.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled",
                                        "params": {"requestId": 9}}) + "\n")
        process.stdin.close()
        process.wait(5)
        if process.poll() is None:
            process.kill()
        output = process.stdout.read()
        process.stdout.close()
        process.stderr.close()
        messages = [json.loads(line) for line in output.splitlines() if line.strip()]
        self.assertFalse(any(item[0] == "POST" and item[1] == "/mcp" for item in _Handler.requests))
        self.assertFalse(any(value.get("id") == 9 and "error" in value for value in messages))

    def test_eof_without_requests_is_clean(self):
        result, elapsed = self.run_adapter([])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertLess(elapsed, 2)

    def test_active_request_cancellation_reaches_daemon(self):
        _Handler.mode = "hold"
        command = [sys.executable, str(Path(__file__).with_name("slim_stdio.py"))]
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, env=self.env(),
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 10,
                                        "method": "tools/call", "params": {}}) + "\n")
        process.stdin.flush()
        self.assertTrue(_Handler.post_seen.wait(4))
        process.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled",
                                        "params": {"requestId": 10}}) + "\n")
        process.stdin.flush()
        self.assertTrue(_Handler.cancel_seen.wait(4))
        process.stdin.close()
        process.wait(5)
        if process.poll() is None:
            process.kill()
        self.assertEqual(process.returncode, 0)
        output = process.stdout.read()
        process.stdout.close()
        process.stderr.close()
        messages = [json.loads(line) for line in output.splitlines() if line.strip()]
        self.assertFalse(any(value.get("error", {}).get("code") in {-32001, -32002, -32003}
                             for value in messages))

    def test_eof_during_active_request_cancels_remote_call(self):
        _Handler.mode = "hold"
        command = [sys.executable, str(Path(__file__).with_name("slim_stdio.py"))]
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, env=self.env(),
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 11,
                                        "method": "tools/call", "params": {}}) + "\n")
        process.stdin.flush()
        self.assertTrue(_Handler.post_seen.wait(4))
        process.stdin.close()
        self.assertTrue(_Handler.cancel_seen.wait(4))
        process.wait(5)
        if process.poll() is None:
            process.kill()
        self.assertEqual(process.returncode, 0)
        output = process.stdout.read()
        process.stdout.close()
        process.stderr.close()
        messages = [json.loads(line) for line in output.splitlines() if line.strip()]
        self.assertFalse(any(value.get("error", {}).get("code") in {-32001, -32002, -32003}
                             for value in messages))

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
