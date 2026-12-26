"""v0.3 bridge acceptance tests.

All tests use a real ``Bridge`` with a deterministic engine API double.  No
model or engine process is started.  The API double exercises the same bridge
methods used by the host-managed daemon, including source CRUD, cross-scope
asks, export routing and history persistence.
"""

from contextlib import closing
import json
import os
from pathlib import Path
import secrets
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

from starlette.requests import Request

HERE = Path(__file__).resolve().parent
import sys
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from contract import FileInfo, Status, VERSION
from rubik import Bridge
from scope_admin import AdminError, read_sources
from shared import MISSING, Service, validate_owner


SESSION_A = "0123456789ab"
SESSION_B = "abcdefabcdef"
ADMIN = secrets.token_urlsafe()
TOKEN_A = secrets.token_urlsafe()


def request(path, method="GET", query="", headers=None):
    """Build the Starlette request consumed by ``Service.admin_request``."""
    scope = {
        "type": "http", "method": method, "path": path,
        "query_string": query.encode(), "scheme": "http",
        "server": ("127.0.0.1", 30123), "client": ("127.0.0.1", 1234),
        "root_path": "", "headers": [],
    }
    for key, value in (headers or {}).items():
        scope["headers"].append((key.lower().encode(), value.encode()))
    return Request(scope)


class FakeEngine:
    """HTTP API-shaped fake used through ``Bridge.api`` only."""

    def __init__(self):
        self.calls = []
        self.run_number = 0
        self.jobs = {}

    def __call__(self, path, body=None, method="POST"):
        self.calls.append((path, body, method))
        if path == "/projects":
            return {"id": "project-session"}
        if path == "/runs":
            self.run_number += 1
            rid = "run-%d" % self.run_number
            self.jobs[rid] = {"status": "done",
                              "result": {"answer_markdown": "42", "frames": []}}
            return {"run_id": rid}
        if path.startswith("/runs/") and "/frames/" not in path and "/exports/" not in path:
            return self.jobs[path.split("/")[2]]
        if path.startswith("/jobs/"):
            return {"status": "done", "progress": 100}
        if path.startswith("/sources/") and method == "DELETE":
            return {"deleted_source_id": path.split("/")[2], "purged_jobs": 0}
        if path.startswith("/projects/") and method == "DELETE":
            return {"purged_runs": 1, "purged_jobs": 0, "purged_diagnoses": 0}
        if path.startswith("/sources"):
            return {"source": {"id": "engine-source"}, "job_id": "job-source"}
        raise AssertionError("unexpected engine call %r" % (path, body, method))


class BridgeCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.home = self.root / "home"
        self.env = patch.dict(os.environ, {
            "PYTHON_DOTENV_DISABLED": "1", "RUBIK_HOME": str(self.home),
            "RUBIK_SHARED_MODE": "1", "RUBIK_STRICT_SOURCE_CHAT_MODEL": "0",
        }, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.bridge = Bridge()
        self.addCleanup(self.bridge.close)
        self.bridge.started.set()
        self.bridge.available.set()
        self.bridge.failed = None
        self.engine = FakeEngine()
        self.bridge.api = self.engine
        self.bridge.url = "http://127.0.0.1:39999/v1"
        self.bridge.headers = {}

    def session(self, sid=SESSION_A, *, read_scopes=None, project="project-session"):
        item = {"session_id": sid, "project_id": project, "files": {},
                "runs": {}, "run_sources": {}, "retired": []}
        if read_scopes is not None:
            item["read_scopes"] = read_scopes
        self.bridge.state.setdefault("sessions", {})[sid] = item
        return item

    @staticmethod
    def row(source_id, name, *, scope="session", scope_id=SESSION_A,
            engine_id=None, ready=True, chat_model_id="model"):
        return {"source_id": source_id, "source": source_id,
                "engine_id": engine_id or source_id, "name": name,
                "path": name, "db": source_id + ".sqlite", "ready": ready,
                "progress_pct": 100 if ready else 0, "progress": 100 if ready else 0,
                "converting": not ready, "suggested_questions": [],
                "scope": scope, "scope_id": scope_id,
                "chat_model_id": chat_model_id, "starter_done": True}


class Group1AuthAndValidation(BridgeCase):
    def test_contract_version_and_identifier_validation(self):
        self.assertEqual(VERSION, "0.5.0")
        self.assertIn("paused", str(FileInfo.model_fields["state"].annotation))
        self.assertIn("chat_model_required", str(FileInfo.model_fields["error_code"].annotation))
        self.assertIn("ambiguous_source", str(Status.model_fields["error_code"].annotation))
        validate_owner("global", "global")
        validate_owner("project", "abcdefabcdef")
        for kind, owner in (("global", "abcdefabcdef"), ("project", "global"),
                            ("project", "../global"), ("project", "a" * 33)):
            with self.assertRaises(ValueError):
                validate_owner(kind, owner)

    def test_registration_requires_token_then_updates_read_scopes_in_place(self):
        service = Service(host_managed=True, admin_token=ADMIN)
        service.bridge = self.bridge
        first = service.register_session(SESSION_A, TOKEN_A, str(self.root / "exports"),
                                         [{"id": "global", "kind": "global"}])
        self.assertEqual(first["read_scopes"], [{"id": "global", "kind": "global"}])
        second = service.register_session(SESSION_A, None, MISSING,
                                          [{"id": SESSION_B, "kind": "project"}])
        self.assertEqual(second["read_scopes"], [{"id": SESSION_B, "kind": "project"}])
        self.assertEqual(service.session_for_token(TOKEN_A), SESSION_A)
        self.assertEqual(self.bridge.state["sessions"][SESSION_A]["export_dir"],
                         str((self.root / "exports").resolve()))
        with self.assertRaises(ValueError):
            service.register_session(SESSION_A, ADMIN)
        with self.assertRaises(ValueError):
            service.register_session(SESSION_A, None, MISSING,
                                     [{"id": "global", "kind": "project"}])


    def test_registration_before_engine_start(self):
        service = Service(host_managed=True, admin_token=ADMIN)
        service.bridge = self.bridge
        self.bridge.started.clear()
        with patch.object(self.bridge.started, "wait", side_effect=AssertionError("blocked")):
            result, code = service.admin_request(self.home, request("/admin/sessions", "POST"),
                                                 dict(session_id=SESSION_A, token=TOKEN_A))
        self.assertEqual(code, 200)
        self.assertFalse(self.bridge.started.is_set())
        self.assertIsNone(result["project_id"])
        self.assertEqual(service.session_for_token(TOKEN_A), SESSION_A)
        self.assertFalse(self.engine.calls)

    def test_admin_nulls_and_error_details(self):
        import httpx
        from shared import admin_engine_error
        service = Service(host_managed=True)
        service.bridge = self.bridge
        base = "/admin/scopes/global/sources"
        body = dict(kind=None, chat=None, name=None, path=None)
        with patch.object(self.bridge, "admin_source", return_value={}) as submit:
            _, code = service.admin_request(self.home, request(base+"/old/rebuild", "POST"), body)
            self.assertEqual(code, 202)
            submit.assert_called_once_with("global", "global", "old", "rebuild", {}, None, False)
            for invalid in (body, dict(body, chat={}), dict(body, kind=False), dict(body, name=0)):
                with self.assertRaises(ValueError):
                    service.admin_request(self.home, request(base, "POST"), invalid)
        payload = {"error": {"code": "source_in_use", "detail": {"active_asks": 1}}}
        self.assertEqual(admin_engine_error(httpx.Response(409, json=payload)), dict(payload, error_code="source_in_use"))
        self.assertEqual(admin_engine_error(httpx.Response(503, text="invalid")), {"error":"engine_error"})

    def test_corrupt_history_paginates_valid_records(self):
        path = self.home/"history"/(SESSION_A+".jsonl")
        path.parent.mkdir()
        path.write_bytes(b'{"n":1}\n\n{"broken":\n{"n":2}\n\xff')
        service = Service(host_managed=True)
        result, code = service.admin_request(self.home, request(
            "/admin/sessions/"+SESSION_A+"/history", query="offset=1&limit=1"), {})
        self.assertEqual((code, result["total"], result["items"]), (200, 2, [{"n":1}]))

    def test_refresh_cancellation_and_failure(self):
        for phase in ("resume-state", "resume"):
            row = dict(job="j", retries=0, progress_pct=30)
            calls = []
            def api(path, *args):
                calls.append(path)
                if path.endswith("/"+phase):
                    row["cancelled"] = True
                return dict(status="failed", resumable=True)
            self.bridge.api = api
            self.bridge.refresh(row)
            self.assertEqual(calls[-1], "/jobs/j/"+phase)
            self.assertNotIn("resumed", row)
            self.assertNotIn("phase", row)
        row = dict(job="j", retries=3, progress_pct=30)
        self.bridge.refresh(row)
        self.assertEqual(row["error_code"], "build_error")

    def test_legacy_schema_and_retired_assist(self):
        row = dict(source_id=None, source="old", tables=[{"name":"t"}], ready=True, starter_done=True)
        self.bridge.state["scopes"] = {"global": dict(files={"old":row}, retired=[dict(engine_id="prev")])}
        schema = read_sources(self.home, self.bridge.state, "global", "global", "old")
        self.assertEqual(schema["tables"], row["tables"])
        with patch.object(self.bridge, "api", return_value={"assist":{"generation":{"status":"running"}}}) as api:
            self.assertTrue(self.bridge.background())
            api.assert_called_once_with("/sources/prev")

    @unittest.skipUnless(os.name == "nt", "Windows flags")
    def test_headless_daemon_and_build(self):
        import shared, subprocess
        from rubik_engine.knowledge import generation
        with patch.object(subprocess, "Popen") as spawn:
            shared.launch("daemon", self.bridge.homes)
            self.assertEqual(spawn.call_args.kwargs["creationflags"],
                             subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP)
        with patch.object(subprocess, "run") as run:
            with patch.object(sys, "frozen", True, create=True):
                generation.engine_build.__wrapped__()
            run.assert_not_called()
            run.return_value.returncode = 0
            run.return_value.stdout = "build"
            self.assertEqual(generation.engine_build.__wrapped__(), "build")
            self.assertEqual(run.call_args.kwargs["creationflags"], subprocess.CREATE_NO_WINDOW)


class Group2AdminCrud(BridgeCase):
    def setUp(self):
        super().setUp()
        # Import scheduling is tested through the persisted row and schema
        # paths here.  The conversion worker has its own end-to-end coverage.
        self.scheduled = []
        self.bridge.schedule = lambda *args, **kwargs: self.scheduled.append((args, kwargs))
        self.csv = self.root / "orders.csv"
        self.csv.write_text("name,amount\na,1\nb,2\n", encoding="utf8")
        self.session()

    def test_add_duplicate_schema_rebuild_and_delete(self):
        added = self.bridge.admin_source("global", "global", None, "add",
                                         {"path": str(self.csv), "name": "orders.csv"}, None, False)
        sid = added["source_id"]
        self.assertRegex(sid, r"^src_[0-9a-f]{16}$")
        scheduled_file, scheduled_row = self.scheduled.pop(0)[0][:2]
        self.bridge.import_file(scheduled_file, scheduled_row)
        self.bridge.monitor_admin_scopes()
        self.assertTrue(self.bridge.state["scopes"]["global"]["files"][sid]["ready"])
        with self.assertRaises(AdminError) as duplicate:
            self.bridge.admin_source("global", "global", None, "add", {"path": str(self.csv)}, None, False)
        self.assertEqual(duplicate.exception.status, 409)
        schema = read_sources(self.home, self.bridge.state, "global", "global", sid)
        self.assertEqual(schema["tables"][0]["row_count"], 2)
        rebuilt = self.bridge.admin_source("global", "global", sid, "rebuild",
                                           {"path": str(self.csv), "name": "orders-v2.csv"}, None, False)
        self.assertIn("pending_rebuild", rebuilt)
        scheduled_file, scheduled_row = self.scheduled.pop(0)[0][:2]
        self.bridge.import_file(scheduled_file, scheduled_row)
        self.bridge.monitor_admin_scopes()
        self.assertEqual(self.bridge.state["scopes"]["global"]["files"][sid]["name"], "orders-v2.csv")
        deleted = self.bridge.admin_source("global", "global", sid, "delete", {}, None, True)
        self.assertEqual(deleted["deleted_source_id"], sid)
        self.assertNotIn(sid, self.bridge.state["scopes"]["global"]["files"])

    def test_session_and_scope_admin_routes_share_source_schema(self):
        service = Service(host_managed=True, admin_token=ADMIN)
        service.bridge = self.bridge
        payload, status = service.admin_request(
            self.home, request("/admin/sessions/" + SESSION_A + "/sources", "POST"),
            {"path": str(self.csv)})
        self.assertEqual(status, 202)
        self.assertEqual(payload["scope_id"], SESSION_A)
        read, status = service.admin_request(
            self.home, request("/admin/sessions/" + SESSION_A + "/sources"), {})
        self.assertEqual(status, 200)
        self.assertEqual(len(read["sources"]), 1)


    def test_local_and_profiled_restart_and_transient_settings(self):
        from contract import status, Status
        from shared import admin_chat
        import base64
        headers = {"X-Rubik-"+k:base64.b64encode(v.encode()).decode()
                   for k,v in zip(("URL","KEY","MODEL"), ("http://localhost/v1","local","x"))}
        self.assertEqual(admin_chat(headers, {"chat": {}})[2], "x")
        with self.assertRaises(ValueError):
            admin_chat({}, {"chat": {"url": "http://localhost"}})
        for kind, owner, model in (("global","global",None), ("project",SESSION_B,"x")):
            self.bridge.admin_source(kind, owner, None, "add", {"path":str(self.csv)}, model, False)
        self.scheduled.clear()
        self.bridge.recover_admin_scopes()
        self.assertEqual(len(self.scheduled), 1)
        self.bridge.import_file(*self.scheduled[0][0])
        options = next(body["options"] for path,body,_ in self.engine.calls if path == "/sources")
        self.assertFalse(options["profile_columns"])
        self.assertIsNone(options["chat_model_id"])
        self.session(read_scopes=[dict(kind="project", id=SESSION_B)])
        with self.bridge.session_scope(SESSION_A):
            result = Status.model_validate(status(self.bridge,scope="project").structured_content)
            self.assertEqual(result.file.state, "paused")
            self.assertEqual(result.file.error_code, "chat_model_required")

    def test_delete_while_submitting_cleans_late_source(self):
        sid = self.bridge.admin_source("global", "global", None, "add",
                                       {"path":str(self.csv)}, None, False)["source_id"]
        def submit(*args):
            self.bridge.admin_source("global", "global", sid, "delete", {}, None, False)
            return {"source":{"id":"late"}, "job_id":"late-job"}
        self.bridge.submit_build = submit
        self.bridge.import_file(*self.scheduled[0][0])
        self.assertFalse(list(self.home.glob("*.sqlite")))
        self.assertIn(("/sources/late?purge=true&force=true",None,"DELETE"),self.engine.calls)


class Group3LazyHandshake(unittest.TestCase):
    def test_lazy_stdio_local_handshake_and_exact_tools(self):
        from slim_stdio import Adapter
        with patch.dict(os.environ, {"RUBIK_LAZY_DAEMON": "1"}, clear=False):
            adapter = Adapter(None)
            messages = []
            adapter.write = lambda value, call=None: messages.append(value)
            adapter.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            adapter.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        names = {tool["name"] for message in messages
                 for tool in message.get("result", {}).get("tools", [])}
        self.assertEqual(names, {"add_data_file", "data_status", "list_data", "ask"})


class Group4VisibilityAndSchema(BridgeCase):
    def setUp(self):
        super().setUp()
        self.session(SESSION_A, read_scopes=[{"id": "global", "kind": "global"},
                                             {"id": SESSION_B, "kind": "project"}])
        self.bridge.state["scopes"] = {
            "global": {"scope_id": "global", "kind": "global", "files": {
                "g": self.row("src_aaaaaaaaaaaaaaaa", "same.csv", scope="global", scope_id="global")}},
            SESSION_B: {"scope_id": SESSION_B, "kind": "project", "files": {
                "p": self.row("src_bbbbbbbbbbbbbbbb", "same.csv", scope="project", scope_id=SESSION_B)}},
        }

    def test_listing_includes_session_and_registered_scopes(self):
        self.bridge.state["sessions"][SESSION_A]["files"]["s"] = self.row(
            "src_cccccccccccccccc", "session.csv")
        with self.bridge.session_scope(SESSION_A):
            rows = self.bridge.listing()
        self.assertEqual({r["scope"] for r in rows}, {"session", "global", "project"})
        self.assertTrue(all({"source_id", "scope_id", "state", "progress", "tables", "updated_at"} <= set(r)
                            for r in rows))

    def test_duplicate_filename_returns_structured_ambiguity(self):
        with self.bridge.session_scope(SESSION_A):
            result = self.bridge.ask("which?", source="same.csv")
        self.assertEqual(result["error_code"], "ambiguous_source")
        self.assertEqual({item["scope"] for item in result["candidates"]}, {"global", "project"})


class Group5ConcurrentCrossScope(BridgeCase):
    def setUp(self):
        super().setUp()
        self.session(SESSION_A, read_scopes=[{"id": "global", "kind": "global"}])
        self.session(SESSION_B, read_scopes=[{"id": "global", "kind": "global"}])
        self.bridge.state["scopes"] = {"global": {"scope_id": "global", "kind": "global", "files": {
            "g": self.row("src_aaaaaaaaaaaaaaaa", "global.csv", scope="global", scope_id="global")}}}

    def test_cross_scope_ask_uses_active_model_and_session_project(self):
        results = []
        def ask(sid, model):
            with self.bridge.session_scope(sid), self.bridge.chat_model_scope(model):
                results.append(self.bridge.ask("count", source="src_aaaaaaaaaaaaaaaa"))
        threads = [threading.Thread(target=ask, args=(SESSION_A, "model-x")),
                   threading.Thread(target=ask, args=(SESSION_B, "model-y"))]
        for thread in threads: thread.start()
        for thread in threads: thread.join()
        self.assertEqual(len(results), 2)
        calls = [body for path, body, method in self.engine.calls if path == "/runs"]
        self.assertEqual({body["chat_model_id"] for body in calls}, {"model-x", "model-y"})
        self.assertTrue(all(body["allow_cross_project_sources"] for body in calls))
        self.assertEqual({body["project_id"] for body in calls}, {"project-session"})

    def test_clarification_cannot_cross_swap_or_revoke(self):
        from rubik import CLARIFY_ERROR
        with self.bridge.session_scope(SESSION_A), self.bridge.chat_model_scope("x"):
            self.bridge.wait = lambda *_: dict(status="suspended", clarification="choose")
            first = self.bridge.ask("count", scope="global")
            self.assertEqual(first["clarification"], "choose")
            row = self.bridge.state["scopes"]["global"]["files"]["g"]
            old = row["engine_id"]
            row["engine_id"] = "next"
            self.assertEqual(self.bridge.ask("yes",run_id=first["run_id"])["status"],CLARIFY_ERROR)
            row["engine_id"] = old
            self.bridge.state["sessions"][SESSION_A]["read_scopes"] = []
            self.assertEqual(self.bridge.ask("yes",run_id=first["run_id"])["status"],CLARIFY_ERROR)

    def test_zero_row_count_is_taken_from_main_frame(self):
        from contextlib import nullcontext
        class Download:
            def raise_for_status(self):
                return None
            def iter_bytes(self):
                return iter((b"",))

        def api(path, body=None, method="POST"):
            if path == "/runs":
                self.engine.jobs["run-zero"] = {"status": "done", "result": {
                    "answer_markdown": "none", "frames": [{"frame_id": "f", "sql": "select 1", "row_count": 0}],
                    "main_frame_id": "f"}}
                return {"run_id": "run-zero"}
            if path == "/runs/run-zero": return self.engine.jobs["run-zero"]
            if path.endswith("/frames/f/export"): return {"export_id": "e"}
            if path.endswith("/exports/e"): return {"status": "success", "result": {"row_count": 0}}
            return self.engine(path, body, method)
        self.bridge.api = api
        self.bridge.http.stream = lambda *args, **kwargs: nullcontext(Download())
        with self.bridge.session_scope(SESSION_A), self.bridge.chat_model_scope("model-x"):
            result = self.bridge.ask("count", source="src_aaaaaaaaaaaaaaaa")
        self.assertEqual(result["row_count"], 0, result)


class Group6DeleteAndPurge(BridgeCase):
    def test_force_false_rejects_pinned_source_and_force_true_deletes_only_one(self):
        source = self.row("src_aaaaaaaaaaaaaaaa", "a.csv")
        other = self.row("src_bbbbbbbbbbbbbbbb", "b.csv")
        self.bridge.state["scopes"] = {"global": {"scope_id": "global", "kind": "global",
                                                     "files": {"a": source, "b": other}}}
        self.bridge.pins[source["engine_id"]] = 1
        with self.assertRaises(AdminError) as blocked:
            self.bridge.admin_source("global", "global", source["source_id"], "delete", {}, None, False)
        self.assertEqual(blocked.exception.status, 409)
        removed = self.bridge.admin_source("global", "global", source["source_id"], "delete", {}, None, True)
        self.assertEqual(removed["deleted_source_id"], source["source_id"])
        self.assertIn("b", self.bridge.state["scopes"]["global"]["files"])

    def test_session_purge_removes_history_exports_and_runs(self):
        session = self.session()
        session["runs"]["run-a"] = {"source": "src_aaaaaaaaaaaaaaaa"}
        db = self.home / "source.sqlite"
        db.touch()
        session["files"]["a"] = self.row("src_aaaaaaaaaaaaaaaa", "a.csv") | {"db": db.name}
        history = self.home / "history" / (SESSION_A + ".jsonl")
        history.parent.mkdir(parents=True)
        history.write_text("{}\n", encoding="utf8")
        export = self.home / "exports" / SESSION_A
        export.mkdir(parents=True)
        self.bridge.state["project"] = "project-session"
        result = self.bridge.delete_session(SESSION_A)
        self.assertFalse(history.exists())
        self.assertFalse(export.exists())
        self.assertFalse(db.exists())
        self.assertNotIn(SESSION_A, self.bridge.state["sessions"])
        self.assertEqual(result["purged_runs"], 1)


class Group7History(BridgeCase):
    def setUp(self):
        super().setUp()
        self.session()
        self.bridge.state["sessions"][SESSION_A]["files"]["a"] = self.row(
            "src_aaaaaaaaaaaaaaaa", "a.csv")

    def test_history_rotation_and_newest_first_admin_read(self):
        with self.bridge.session_scope(SESSION_A):
            for number in range(501):
                self.bridge._record_history("q%d" % number, self.bridge.state["files"]["a"],
                                            {"status": "ok", "run_id": str(number), "answer": "x"})
        path = self.home / "history" / (SESSION_A + ".jsonl")
        self.assertEqual(len(path.read_text("utf8").splitlines()), 500)
        service = Service(host_managed=True, admin_token=ADMIN)
        service.bridge = self.bridge
        payload, status = service.admin_request(
            self.home, request("/admin/sessions/" + SESSION_A + "/history", query="limit=2&offset=0"), {})
        self.assertEqual(status, 200)
        self.assertEqual(payload["total"], 500)
        self.assertEqual(payload["items"][0]["run_id"], "500")
        self.assertEqual(payload["items"][1]["run_id"], "499")

    def test_history_distinguishes_clarify_cancelled_error(self):
        with self.bridge.session_scope(SESSION_A):
            self.bridge._record_history("clarify", None, {"status": "clarify", "clarification": "choose"})
            self.bridge._record_history("cancel", None, {"status": "cancelled"})
            self.bridge._record_history("error", None, {"status": "error"}, error=RuntimeError("x"))
        statuses = [json.loads(line)["status"] for line in
                    (self.home / "history" / (SESSION_A + ".jsonl")).read_text("utf8").splitlines()]
        self.assertEqual(statuses, ["clarify", "cancelled", "error"])


class Group8MigrationAndZeroRam(BridgeCase):
    def test_v020_state_migrates_and_disk_admin_reads_without_bridge(self):
        legacy = {"secret": "A" * 44, "files": {}, "runs": {}, "ports": {}}
        self.bridge.close()
        (self.home / "bridge.json").write_text(json.dumps(legacy), encoding="utf8")
        migrated = Bridge()
        self.addCleanup(migrated.close)
        self.assertIn("sessions", migrated.state)
        self.assertIn("delete_retries", migrated.state)
        state = {"scopes": {"global": {"scope_id": "global", "kind": "global", "files": {}}}}
        (self.home / "bridge.json").write_text(json.dumps(state), encoding="utf8")
        service = Service(host_managed=True, admin_token=ADMIN)
        service.bridge = None
        payload, status = service.admin_request(
            self.home, request("/admin/scopes/global/sources"), {})
        self.assertEqual(status, 200)
        self.assertEqual(payload, {"scope_id": "global", "kind": "global", "sources": []})
        self.assertIsNone(service.bridge)


if __name__ == "__main__":
    unittest.main()
