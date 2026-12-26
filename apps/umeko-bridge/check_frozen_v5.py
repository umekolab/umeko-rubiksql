"""Frozen v0.5.0 acceptance check using only loopback model traffic.

This is intentionally a headless host-managed check.  It uses the v0.4
launcher helpers for process ownership and adds the v0.5 run snapshot, frame,
knowledge, SQLite snapshot and number-provenance checks.

Usage::

    py -3 check_frozen_v5.py path/to/dist/rubik/rubik.exe path/to/weights
"""
from __future__ import annotations

from contextlib import closing, contextmanager
import secrets
import shutil
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer

import httpx

import check_frozen_v4 as v4
from contract import CAPABILITIES, PROTOCOL_VERSION, VERSION
from test_wave_v5_real_data import V5LoopbackChat


CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)


@contextmanager
def fake_chat():
    server = ThreadingHTTPServer(("127.0.0.1", 0), V5LoopbackChat)
    server.calls = []
    server.source_ids = []
    server.sql_by_source = {}
    server.clarify = False
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", server
    finally:
        server.shutdown()
        server.server_close()


def _wait_source(api: httpx.Client, owner: str, source_id: str, timeout: float = 240.0) -> dict:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        rows = api.get(owner + "/sources").raise_for_status().json().get("sources", [])
        item = next((row for row in rows if row.get("source_id") == source_id), None)
        if item and item.get("state") in {"ready", "failed"}:
            if item["state"] == "failed":
                raise RuntimeError(f"frozen source failed: {item}")
            return item
        time.sleep(.25)
    raise TimeoutError(f"frozen source did not become ready: {source_id}")


def run(exe: Path, weights: Path):
    if not exe.is_file():
        raise FileNotFoundError(exe)
    if not weights.exists():
        raise FileNotFoundError(weights)
    root = Path(tempfile.mkdtemp(prefix="umeko-v5-frozen-", dir=os.environ.get("TEMP")))
    daemon = None
    try:
        with fake_chat() as (chat_url, fake):
            home = root / "home"
            admin = secrets.token_urlsafe(32)
            env = v4._env(root, home, weights, chat_url, "offline")
            daemon = subprocess.Popen(
                [str(exe), "daemon", "--host-managed", str(home)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, env=env, creationflags=CREATE_NO_WINDOW,
            )
            assert daemon.stdin is not None
            daemon.stdin.write((json.dumps({"admin_token": admin}) + "\n").encode())
            daemon.stdin.close()
            descriptor = v4._wait_descriptor(home, daemon)
            base = f"http://127.0.0.1:{descriptor['port']}"
            with httpx.Client(base_url=base, trust_env=False, timeout=240,
                              headers={"Authorization": "Bearer " + admin}) as api:
                health = api.get("/health").raise_for_status().json()
                if health.get("bridge_version") != VERSION or health.get("protocol_version") != PROTOCOL_VERSION:
                    raise RuntimeError(f"v5 health version mismatch: {health}")
                if set(health.get("capabilities", ())) != set(CAPABILITIES):
                    raise RuntimeError(f"v5 capability mismatch: {health}")
                capabilities_file = exe.parent / "capabilities.json"
                capabilities = json.loads(capabilities_file.read_text("utf-8"))
                if capabilities.get("bridge_version") != VERSION or \
                        set(capabilities.get("capabilities", ())) != set(CAPABILITIES):
                    raise RuntimeError(f"frozen capabilities mismatch: {capabilities}")

                sid = "a" * 12
                token = secrets.token_urlsafe(32)
                v4._admin(api, "POST", "/admin/sessions", session_id=sid, token=token,
                          read_scopes=[{"kind": "global", "id": "global"}])
                csv_path = root / "orders.csv"
                csv_path.write_text("name,amount\na,42\nb,68\n", encoding="utf-8")
                source = v4._admin(api, "POST", f"/admin/sessions/{sid}/sources",
                                   path=str(csv_path), name="v5-orders")
                source_id = source.get("source_id")
                if not source_id:
                    raise RuntimeError(f"source id missing: {source}")
                row = _wait_source(api, f"/admin/sessions/{sid}", source_id)
                engine_id = row.get("engine_id")
                fake.source_ids = [engine_id]
                fake.sql_by_source = {engine_id: 'SELECT SUM(amount) AS total FROM "orders"'}

                fake.answer = "The total amount of all orders in this table is 110."
                child_env = v4._env(root, home, weights, chat_url, "offline", token)
                with v4._stdio(exe, child_env) as pipe:
                    pipe.progress_messages = []
                    answer = v4._call(pipe, 5, "ask", {
                        "question": "订单金额总共是多少？",
                        "source": source_id,
                        "delivery": "progressive",
                        "request_id": "frozen-v5-request",
                    })
                    if "正在执行 SQL 查询" not in pipe.progress_messages:
                        raise RuntimeError(f"missing MCP SQL progress: {pipe.progress_messages}")
                rid = answer.get("run_id")
                if not rid:
                    raise RuntimeError(f"v5 ask had no run_id: {answer}")
                snapshot = v4._admin(api, "GET", f"/admin/sessions/{sid}/runs/{rid}")
                if snapshot.get("run_id") != rid or snapshot.get("session_id") != sid:
                    raise RuntimeError(f"run snapshot mismatch: {snapshot}")
                end = time.monotonic() + 90
                while snapshot.get("status") == "running" and time.monotonic() < end:
                    time.sleep(.25)
                    snapshot = v4._admin(api, "GET", f"/admin/sessions/{sid}/runs/{rid}")
                if snapshot.get("status") == "running":
                    raise TimeoutError(f"frozen v5 run did not finish: {snapshot}")
                active = v4._admin(api, "GET", f"/admin/sessions/{sid}/runs/active")
                if not any(item.get("run_id") == rid for item in active.get("runs", [])):
                    raise RuntimeError(f"active run missing: {active}")
                events_response = api.get(f"/admin/sessions/{sid}/runs/{rid}/events?after=0")
                events_response.raise_for_status()
                event_types = {line.removeprefix("event: ").strip()
                               for line in events_response.text.splitlines()
                               if line.startswith("event:")}
                if not {"run.started", "stage.changed", "answer.ready", "answer.updated"} <= event_types:
                    raise RuntimeError(f"frozen v5 event stream missing lifecycle events: {event_types}")
                if snapshot.get("status") == "done" and not ({"answer.ready", "answer.updated"} & event_types):
                    raise RuntimeError(f"frozen v5 event stream missing answer event: {event_types}")
                public_provenance = v4._admin(
                    api, "GET", f"/admin/sessions/{sid}/runs/{rid}/number-provenance")
                if not isinstance(public_provenance, dict):
                    raise RuntimeError(f"public number provenance response invalid: {public_provenance}")
                frame_id = snapshot.get("main_frame_id") or ((answer.get("sql_frames") or [{}])[0].get("frame_id"))
                if not frame_id:
                    raise RuntimeError(f"missing SQL frame: {answer}")
                if frame_id:
                    preview = v4._admin(api, "GET", f"/admin/sessions/{sid}/runs/{rid}/frames/{frame_id}")
                    if preview.get("rows") != [["110"]]:
                        raise RuntimeError(f"incorrect sum: {preview}")
                    if preview.get("frame_id") != frame_id or "payload_limit_reached" not in preview:
                        raise RuntimeError(f"frame preview mismatch: {preview}")
                    export = v4._admin(api, "POST", f"/admin/sessions/{sid}/runs/{rid}/frames/{frame_id}/export")
                    if export.get("status") != "ready" or export.get("frame_id") != frame_id:
                        raise RuntimeError(f"frame export did not start: {export}")
                diagnosis = v4._admin(api, "GET", f"/admin/sessions/{sid}/runs/{rid}/diagnosis")
                if not isinstance(diagnosis, dict):
                    raise RuntimeError(f"diagnosis response is not JSON object: {diagnosis}")

                synonym = v4._admin(api, "POST", f"/admin/sessions/{sid}/synonyms",
                                    logical_source_id=source_id, table_name="orders",
                                    column_name="amount", synonym="金额", canonical="amount")
                example = v4._admin(api, "POST", f"/admin/sessions/{sid}/examples",
                                    logical_source_id=source_id, question="订单总额",
                                    sql='SELECT SUM(amount) FROM "orders"',
                                    referenced_tables=["orders"], verified_by_user=True)
                library = v4._admin(api, "GET", f"/admin/sessions/{sid}/library")
                if not library.get("synonyms") or not library.get("examples"):
                    raise RuntimeError(f"knowledge overlays missing from library: {library}")
                fake.overlay = True
                fake.clarify = True
                with v4._stdio(exe, child_env) as pipe:
                    prompt = v4._call(pipe, 6, "ask", {"question": "按哪种日期统计？", "source": source_id})
                context = json.dumps(fake.calls, ensure_ascii=False)
                if "active_run_synonyms" not in context or "订单总额" not in context:
                    raise RuntimeError("missing frozen terminology or verified example")
                card = prompt["clarification"]
                if not card["evidence_preview"] or card["options"][0]["id"] != "opt_1":
                    raise RuntimeError(f"missing clarification evidence: {card}")
                fake.clarify = False
                resumed = v4._admin(api, "POST", f"/admin/sessions/{sid}/runs/{prompt['run_id']}/resume",
                                    choice=card["options"][0]["title"])
                if not resumed.get("main_frame_id"):
                    raise RuntimeError(f"resume failed: {resumed}")
                v4._admin(api, "DELETE", f"/admin/sessions/{sid}/synonyms/{synonym['id']}")
                v4._admin(api, "DELETE", f"/admin/sessions/{sid}/examples/{example['id']}")

                # The source file is retained after managed snapshot removal.
                original_db = root / "original.sqlite"
                with closing(sqlite3.connect(original_db)) as db:
                    db.execute("CREATE TABLE orders(id INTEGER PRIMARY KEY, amount REAL)")
                    db.execute("INSERT INTO orders(amount) VALUES (99.5)")
                    db.commit()
                original_bytes = original_db.read_bytes()
                sqlite_row = v4._admin(api, "POST", f"/admin/sessions/{sid}/sources",
                                       path=str(original_db), name="v5-sqlite")
                sqlite_source_id = sqlite_row.get("source_id")
                if not sqlite_source_id:
                    raise RuntimeError(f"SQLite source id missing: {sqlite_row}")
                _wait_source(api, f"/admin/sessions/{sid}", sqlite_source_id)
                v4._admin(api, "DELETE", f"/admin/sessions/{sid}/sources/{sqlite_source_id}")
                if original_db.read_bytes() != original_bytes:
                    raise RuntimeError("managed SQLite import modified the original DB")

                # Exercise the frozen child entry point against the completed
                # run.  It receives all data via hidden pipes and prints JSON.
                database = home / "data" / "engine.db"
                result = subprocess.run(
                    [str(exe), "number-provenance", "--database", str(database),
                     "--data-dir", str(home / "data"), "--run-id=" + rid],
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, env=env, creationflags=CREATE_NO_WINDOW,
                    timeout=180, check=True,
                )
                provenance = json.loads(result.stdout.decode("utf-8"))
                if not isinstance(provenance, dict) or not provenance.get("matcher_version"):
                    raise RuntimeError(f"frozen number provenance output invalid: {provenance}")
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
    import sys
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
    print("check_frozen_v5: PASS")
