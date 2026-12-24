"""Fast deterministic E6 multi-source bridge contract tests."""
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from scope_query import QueryMixin


class _Bridge(QueryMixin):
    def __init__(self, case, rows):
        self.root = Path(tempfile.mkdtemp())
        case.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        sid = "a" * 12
        self._session = {"session_id": sid, "files": {}, "read_scopes": []}
        self.state = {"sessions": {sid: self._session}, "files": {},
                      "scopes": {}, "runs": {}, "secret": "test"}
        for row in rows:
            self._session["files"][row["source_id"]] = dict(row)
        self.mutex = threading.RLock(); self.pins = {}
        self.started = threading.Event(); self.started.set()
        self.available = threading.Event(); self.available.set()
        self.closing = threading.Event(); self.failed = False; self.relay = None
        self.strict_source_chat_model = False; self.chat_model_id = "offline"
        self.run_calls = []

    def _active_session(self): return self._session
    def persist(self): pass
    def line(self, row): return "ready" if row.get("ready") else "learning"
    def _session_lock(self, sid): return threading.RLock()
    def run_question(self, question, row, run_id, export_dir=None, call=None, **kwargs):
        self.run_calls.append((question, row, kwargs))
        selected = kwargs.get("selected_rows") or [row]
        return {"status": "ok", "answer": "offline", "source_ids":
                [r.get("source_id") for r in selected]}

def _row(source, tables=None):
    return {"source_id": source, "source": source, "name": source,
            "engine_id": "eng_" + source, "ready": True,
            "scope": "session", "scope_id": "a" * 12,
            "tables": tables or ["sales"]}


class MultiSourceSelection(unittest.TestCase):
    def test_invalid_selection_combinations(self):
        b = _Bridge(self, [_row("src_a"), _row("src_b")])
        for kwargs in ({"source": "src_a", "sources": ["src_b"]},
                       {"source": "src_a", "selection": "all_ready"},
                       {"sources": ["src_a"], "selection": "all_ready"},
                       {"sources": []}):
            rows, error = b._resolve_many(**kwargs)
            self.assertEqual(rows, []); self.assertEqual(error["error_code"], "invalid_selection")

    def test_explicit_sources_deduplicate_in_order(self):
        b = _Bridge(self, [_row("src_a"), _row("src_b")])
        rows, error = b._resolve_many(sources=["src_b", "src_a", "src_b"])
        self.assertIsNone(error); self.assertEqual([r["source_id"] for r in rows], ["src_b", "src_a"])

    def test_all_ready_budgets(self):
        b = _Bridge(self, [_row("src_%02d" % i) for i in range(9)])
        rows, error = b._resolve_many(selection="all_ready")
        self.assertEqual(rows, []); self.assertEqual(error["error_code"], "too_many_sources")
        self.assertEqual((error["source_count"], error["table_count"]), (9, 9))
        b = _Bridge(self, [_row("src_a", [str(i) for i in range(201)])])
        rows, error = b._resolve_many(selection="all_ready")
        self.assertEqual(rows, []); self.assertEqual(error["table_count"], 201)

    def test_rules_keep_source_identity(self):
        b = _Bridge(self, [_row("src_a"), _row("src_b")])
        rows, _ = b._resolve_many(sources=["src_a", "src_b"])
        from knowledge_store import create_rule
        for row in rows:
            create_rule(b.root, "session", "a"*12, dict(title="订单", content="说明",
                        rule_key="same", logical_source_id=row["source_id"]))
        rules = b._resolved_rules_for_rows(rows)
        self.assertEqual({r["logical_source_id"] for r in rules}, {"src_a", "src_b"})

    def test_ask_pins_and_releases_all_engines(self):
        b = _Bridge(self, [_row("src_a"), _row("src_b")])
        result = b.ask("q", sources=["src_a", "src_b"])
        self.assertEqual(result["status"], "ok"); self.assertEqual(result["source_ids"], ["src_a", "src_b"])
        self.assertEqual(b.pins, {}); self.assertEqual(len(b.run_calls), 1)

    def test_unready_is_explicit(self):
        b = _Bridge(self, [dict(_row("src_a"), ready=False)])
        rows, error = b._resolve_many(sources=["src_a"])
        self.assertEqual(rows, []); self.assertEqual(error["error_code"], "source_not_ready")

    def test_implicit_indexing_progress(self):
        bridge = _Bridge(self, [dict(_row("sales"), ready=False)])
        result = bridge.ask("q")
        self.assertEqual((result["data"], result["status"]), ("sales", "learning"))
        self.assertNotIn("error_code", result)
        self.assertEqual(bridge.ask("q", sources=["sales"])["error_code"], "source_not_ready")

    def test_failed_sql_falls_back_to_documents(self):
        bridge = _Bridge(self, [dict(_row("sales"), ready=False, error="failed")])
        bridge._visible_document_rows = lambda scope: [dict(is_document=True, ready=True,
            logical_source_id=None, name="policy", container_id="c", collection_id="d")]
        self.assertEqual(bridge.ask("q")["answer"], "offline")
        self.assertEqual(bridge.run_calls[0][2]["mode"], "documents")
