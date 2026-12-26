"""Deterministic tests for v0.5 run-level knowledge overlays."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rubik_engine.hb import main_tools
from rubik_engine.hb.main_runtime import bind_source
from rubik_engine.runs.service import RunService


class _Source:
    id = "source-a"
    kind = "sqlite"
    spec = SimpleNamespace(connection={})
    meta = SimpleNamespace(dimension=1)

    def __init__(self):
        self.visible_tables = [SimpleNamespace(name="orders", schema=None)]

    @staticmethod
    def relation_name(table):
        return table.name

    def match_visible(self, ref):
        return [table for table in self.visible_tables if table.name.casefold() == str(ref).casefold()]


class _Scope:
    def __init__(self):
        self.sources = [_Source()]


class RunKnowledgeOverlayTests(unittest.TestCase):
    def test_resume_rejects_removing_last_overlay(self):
        import json
        from unittest.mock import Mock
        from rubik_engine.errors import Conflict
        service = object.__new__(RunService)
        service.db = Mock()
        service.models = Mock()
        empty = dict(run_synonyms=[], run_examples=[], synonym_revisions={}, example_revisions={})
        for key in empty:
            with self.subTest(key=key):
                stored = {"id": 1} if key.endswith("revisions") else [{"id": "old"}]
                service.db.one.return_value = dict(status="suspended", transcript_json="[]",
                    clarification_json="{}", chat_model_id="local", scope_json=json.dumps({key: stored}))
                with self.assertRaises(Conflict) as error:
                    service._resume(dict(resume_run_id="parent", answer={"text": "yes"}, **empty))
                self.assertEqual(error.exception.code, "snapshot_changed")

    def test_examples_require_explicit_user_confirmation(self):
        sample = dict(id="e1", question="count", sql="select count(*) from orders",
                      referenced_tables=["orders"])
        for unconfirmed in (sample, dict(sample, verified_by_user=False), dict(sample, verified_by_user="false")):
            self.assertEqual(RunService._bounded_examples([unconfirmed]), [])

    def test_filter_rejects_denied_and_unbounded_examples(self):
        scope = _Scope()
        synonyms, examples = RunService._filter_run_knowledge(
            scope,
            [
                {"id": "syn-ok", "logical_source_id": "source-a", "table_name": "orders", "synonym": "订单", "canonical": "orders"},
                {"id": "syn-denied", "logical_source_id": "source-a", "table_name": "secret", "synonym": "秘密", "canonical": "secret"},
            ],
            [
                {"id": "ex-ok", "logical_source_id": "source-a", "question": "订单数", "sql": "select count(*) from orders", "referenced_tables": ["orders"]},
                {"id": "ex-hidden", "source_id": "source-a", "sql": "SELECT * FROM secret", "referenced_tables": ["orders"]},
                {"id": "ex-empty", "logical_source_id": "source-a", "question": "无边界", "sql": "select 1", "referenced_tables": []},
                {"id": "ex-denied", "logical_source_id": "source-a", "question": "秘密", "sql": "select * from secret", "referenced_tables": ["secret"]},
            ],
        )
        self.assertEqual(["syn-ok"], [row["id"] for row in synonyms])
        self.assertEqual(["ex-ok"], [row["id"] for row in examples])

    def test_verified_overlay_is_retained_and_expandable(self):
        source = _Source()
        session_id = "overlay-test"
        overlay = [{"id": "ex-1", "logical_source_id": source.id, "question": "订单数", "sql": "select count(*) from orders", "referenced_tables": ["orders"]}]
        try:
            with patch.object(main_tools, "read_examples", return_value=[]), patch.object(main_tools, "_ws_for", return_value=object()), \
                    bind_source(source, lambda text: [0.0], "", [], [], overlay):
                menu = main_tools.get_examples(source.id, "订单", session_id=session_id)
                self.assertEqual("订单数", menu[0]["question"])
                expanded = main_tools.expand_examples(source.id, [menu[0]["virtual_id"]], session_id=session_id)
            self.assertEqual("select count(*) from orders", expanded[0]["sql"])
        finally:
            main_tools.knowledge_sessions.close(session_id)


if __name__ == "__main__":
    unittest.main()
