import sqlite3
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from pathlib import Path

from knowledge_store import (
    RevisionConflict,
    create_example,
    create_synonym,
    initialize,
    library,
    list_examples,
    list_synonyms,
    purge_owner,
    update_example,
    update_synonym,
)


class KnowledgeOverlayStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        initialize(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_example_accepts_explicit_null_source(self):
        item = create_example(self.root, "session", "sid", dict(
            logical_source_id=None, verified_by_user=True, question="count",
            referenced_tables=["orders"], sql="select count(*) from orders"))
        self.assertIsNone(item["logical_source_id"])

    def test_synonym_crud_and_optimistic_revision(self):
        item = create_synonym(self.root, "session", "sid", {
            "logical_source_id": "orders",
            "table_name": "orders",
            "column_name": "amount",
            "synonym": "销售额",
            "canonical": "amount",
        })
        self.assertEqual(item["revision"], 1)
        self.assertTrue(item["enabled"])
        self.assertEqual(list_synonyms(self.root, "session", "sid")[0]["id"], item["id"])
        changed = update_synonym(self.root, "session", "sid", item["id"], {
            "revision": 1, "canonical": "total_amount", "enabled": False,
        })
        self.assertEqual(changed["revision"], 2)
        self.assertFalse(changed["enabled"])
        with self.assertRaises(RevisionConflict):
            update_synonym(self.root, "session", "sid", item["id"], {
                "revision": 1, "canonical": "stale",
            })

    def test_example_round_trip_preserves_structured_fields(self):
        item = create_example(self.root, "project", "proj", {
            "logical_source_id": "orders",
            "question": "总销售额是多少？",
            "sql": "SELECT SUM(amount) FROM orders",
            "referenced_tables": ["orders"],
            "notes": "人工核验",
            "origin_run_id": "run1",
            "origin_frame_id": "f1",
            "verified_by_user": True,
        })
        self.assertEqual(item["referenced_tables"], ["orders"])
        got = list_examples(self.root, "project", "proj")[0]
        self.assertTrue(got["verified_by_user"])
        self.assertEqual(got["referenced_tables"], ["orders"])
        changed = update_example(self.root, "project", "proj", item["id"], {
            "revision": 1, "notes": "更新",
        })
        self.assertEqual(changed["revision"], 2)
        self.assertEqual(changed["sql"], item["sql"])

    def test_old_v04_database_is_migrated_on_first_write(self):
        path = self.root / "knowledge.sqlite3"
        path.unlink()
        db = sqlite3.connect(path)
        db.executescript("""
            CREATE TABLE knowledge_items(
              id TEXT PRIMARY KEY, kind TEXT NOT NULL, owner_kind TEXT NOT NULL,
              owner_id TEXT NOT NULL, logical_source_id TEXT, table_name TEXT,
              column_name TEXT, title TEXT NOT NULL, rule_key TEXT,
              content TEXT NOT NULL, triggers_json TEXT, enabled INTEGER NOT NULL,
              revision INTEGER NOT NULL, origin TEXT NOT NULL, created_at REAL NOT NULL,
              updated_at REAL NOT NULL);
        """)
        db.execute("INSERT INTO knowledge_items VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            "rule_old", "rule", "session", "sid", None, None, None,
            "旧规则", "legacy", "保持兼容", "[]", 1, 1, "hand", 1.0, 1.0,
        ))
        db.commit()
        db.close()
        create_synonym(self.root, "session", "sid", {
            "synonym": "销售额", "canonical": "amount",
        })
        self.assertEqual(len(list_synonyms(self.root, "session", "sid")), 1)
        db = sqlite3.connect(path)
        self.assertEqual(db.execute("SELECT content FROM knowledge_items WHERE id='rule_old'").fetchone()[0], "保持兼容")
        self.assertIsNotNone(db.execute("SELECT 1 FROM sqlite_master WHERE name='knowledge_examples'").fetchone())
        db.close()

    def test_library_and_purge_include_overlays(self):
        create_synonym(self.root, "global", "global", {"synonym": "客户", "canonical": "customer"})
        create_example(self.root, "global", "global", {
            "question": "客户数？", "sql": "SELECT COUNT(*) FROM customer",
            "referenced_tables": ["customer"], "verified_by_user": True,
        })
        fake_scope_admin = types.ModuleType("scope_admin")
        fake_scope_admin.read_sources = lambda root, state, kind, owner: {"sources": []}
        with patch.dict(sys.modules, {"scope_admin": fake_scope_admin}):
            result = library(self.root, "global", "global")
        self.assertEqual(len(result["synonyms"]), 1)
        self.assertEqual(len(result["examples"]), 1)
        purge_owner(self.root, "global", "global")
        self.assertEqual(list_synonyms(self.root, "global", "global"), [])
        self.assertEqual(list_examples(self.root, "global", "global"), [])


if __name__ == "__main__":
    unittest.main()
