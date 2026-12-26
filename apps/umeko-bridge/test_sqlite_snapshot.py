"""Safety and import contracts for managed SQLite source snapshots."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from test_scopes_v3 import BridgeCase, AdminError


class ManagedSqliteSnapshot(BridgeCase):
    def setUp(self):
        super().setUp()
        self.scheduled = []
        self.bridge.schedule = lambda *args, **kwargs: self.scheduled.append((args, kwargs))
        self.session()

    def _database(self, suffix='.db'):
        path = self.root / ('original' + suffix)
        with closing(sqlite3.connect(path)) as db:
            db.execute('CREATE TABLE orders (id INTEGER PRIMARY KEY, amount INTEGER)')
            db.executemany('INSERT INTO orders(amount) VALUES (?)', [(7,), (11,)])
            db.commit()
        return path

    def test_import_uses_online_backup_snapshot_and_purge_keeps_original(self):
        original = self._database()
        original_bytes = original.read_bytes()
        result = self.bridge.admin_source(
            'global', 'global', None, 'add', {'path': str(original)}, None, False)
        sid = result['source_id']
        row = self.bridge.state['scopes']['global']['files'][sid]
        snapshot = self.home / row['snapshot_path']
        self.assertTrue(snapshot.is_file())
        self.assertEqual(Path(row['path']).resolve(), original.resolve())
        self.assertNotEqual(Path(row['db']).name, original.name)
        self.assertTrue(snapshot.is_relative_to(self.home / 'snapshots'))
        with closing(sqlite3.connect(snapshot)) as db:
            self.assertEqual(db.execute('SELECT SUM(amount) FROM orders').fetchone()[0], 18)
        scheduled_file, scheduled_row = self.scheduled.pop(0)[0][:2]
        self.bridge.import_file(scheduled_file, scheduled_row)
        managed_db = self.home / row['db']
        self.assertTrue(managed_db.exists())
        deleted = self.bridge.admin_source('global', 'global', sid, 'delete', {}, None, True)
        self.assertEqual(deleted['deleted_source_id'], sid)
        self.assertFalse(managed_db.exists())
        self.assertFalse(snapshot.exists())
        self.assertTrue(original.is_file())
        self.assertEqual(original.read_bytes(), original_bytes)

    def test_rebuild_retains_original_and_removes_both_managed_versions(self):
        original = self._database('.sqlite3')
        original_bytes = original.read_bytes()
        first = self.bridge.admin_source(
            'global', 'global', None, 'add', {'path': str(original)}, None, False)
        sid = first['source_id']
        first_snapshot = self.home / self.bridge.state['scopes']['global']['files'][sid]['snapshot_path']
        self.bridge.state['scopes']['global']['files'][sid]['ready'] = True
        self.bridge.state['scopes']['global']['files'][sid]['converting'] = False
        rebuilt = self.bridge.admin_source(
            'global', 'global', sid, 'rebuild', {'path': str(original)}, None, False)
        second_snapshot = self.home / self.bridge.state['scopes']['global']['files'][sid][
            'pending_rebuild']['snapshot_path']
        self.assertNotEqual(first_snapshot, second_snapshot)
        self.assertTrue(first_snapshot.exists())
        self.assertTrue(second_snapshot.exists())
        self.bridge.admin_source('global', 'global', sid, 'delete', {}, None, True)
        self.assertFalse(first_snapshot.exists())
        self.assertFalse(second_snapshot.exists())
        self.assertTrue(original.exists())
        self.assertEqual(original.read_bytes(), original_bytes)

    def test_replacing_legacy_source_retires_managed_snapshot(self):
        from scope_admin import _copy_sqlite_snapshot
        original = self._database()
        snapshot = _copy_sqlite_snapshot(self.home, original)
        self.bridge.state["project"] = "project"
        self.bridge.state["files"]["old"] = dict(path=str(original), db="old.sqlite",
            ready=True, snapshot_path=str(snapshot.relative_to(self.home)))
        self.bridge.add(str(original))
        self.bridge.state["files"]["old"]["ready"] = True
        self.bridge.collect_old()
        self.assertFalse(snapshot.exists())
        self.assertTrue(original.exists())

    def test_managed_input_is_reused_and_cancel_removes_only_snapshot(self):
        original = self._database()
        from scope_admin import _copy_sqlite_snapshot
        snapshot = _copy_sqlite_snapshot(self.home, original)
        self.bridge.admin_source("global", "global", None, "add", {"path": str(snapshot)}, None, False)
        path, row = self.scheduled.pop()[0][:2]
        self.assertEqual(path, snapshot)
        def cancel(*args):
            row["cancelled"] = True
            return dict(source=dict(id="late"), job_id="job")
        self.bridge.submit_build = cancel
        self.bridge.import_file(path, row)
        self.assertFalse(snapshot.exists())
        self.assertTrue(original.exists())

    def test_rejects_corrupt_and_empty_sqlite_without_creating_snapshot(self):
        bad = self.root / 'bad.sqlite'
        bad.write_bytes(b'SQLite format 3\x00not-a-database')
        with self.assertRaises(AdminError) as invalid:
            self.bridge.admin_source('global', 'global', None, 'add', {'path': str(bad)}, None, False)
        self.assertEqual(invalid.exception.payload['error'], 'invalid_sqlite')
        empty = self.root / 'empty.db'
        with closing(sqlite3.connect(empty)) as db:
            db.execute('CREATE TABLE no_rows (id INTEGER)')
        with self.assertRaises(AdminError) as no_rows:
            self.bridge.admin_source('global', 'global', None, 'add', {'path': str(empty)}, None, False)
        self.assertEqual(no_rows.exception.payload['error'], 'empty_sqlite')
        self.assertFalse((self.home / 'snapshots').exists())
