"""Request-scoped description overlays across all schema/knowledge tools.

The six public tool entry points are called directly under ``bind_source``.
The tiny in-memory adapter stands in for HeavenBase's query backend, keeping
this regression test deterministic and free of model or embedding requests.
"""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rubiksql_hb.schema import ColumnEntity, TableEntity

from rubik_engine.hb import main_tools
from rubik_engine.hb.main_runtime import bind_source


class _Frame:
    def __init__(self, rows):
        self._rows = rows

    def rows(self):
        return [dict(row) for row in self._rows]


class _Query:
    def __init__(self, rows):
        self._rows = [dict(row) for row in rows]
        self._where = []
        self._fields = None

    def where(self, condition):
        self._where.append(condition)
        return self

    def select(self, *fields):
        self._fields = fields
        return self

    def limit(self, value):
        self._rows = self._rows[: int(value)]
        return self

    def execute(self):
        rows = self._rows
        for condition in self._where:
            rows = [row for row in rows if _matches(row, condition)]
        if self._fields:
            rows = [{field: row.get(field) for field in self._fields} for row in rows]
        return _Frame(rows)


def _matches(row, condition):
    if not condition:
        return True
    if "$and" in condition:
        return all(_matches(row, part) for part in condition["$and"])
    for field, expected in condition.items():
        if isinstance(expected, dict) and "$eq" in expected:
            if row.get(field) != expected["$eq"]:
                return False
        elif isinstance(expected, dict) and "$in" in expected:
            if row.get(field) not in expected["$in"]:
                return False
        elif row.get(field) != expected:
            return False
    return True


class _Entities:
    Table = TableEntity
    Column = ColumnEntity

    @staticmethod
    def resolve(entity):
        if entity in (TableEntity, "table", "TableEntity"):
            return TableEntity
        if entity in (ColumnEntity, "column", "ColumnEntity"):
            return ColumnEntity
        return entity


class _RawWorkspace:
    def __init__(self, rows):
        self.entities = _Entities()
        self._rows = rows

    def query(self, entity):
        entity = self.entities.resolve(entity)
        return _Query(self._rows[entity])


class _Source:
    id = "source-a"
    kind = "sqlite"
    effective_denied = ()
    meta = SimpleNamespace(dimension=1)

    def __init__(self):
        self.visible_tables = [SimpleNamespace(name="orders", schema=None)]
        self.ws = SimpleNamespace()
        rows = {
            TableEntity: [{"object_id": "orders", "db_id": self.id, "name": "orders",
                          "desc": "public table", "profile_desc": ""}],
            ColumnEntity: [{"object_id": "orders:id", "db_id": self.id, "table_name": "orders",
                            "name": "id", "datatype_orig": "INTEGER", "desc": "public column",
                            "profile_desc": ""}],
        }
        self.ws._ws = _RawWorkspace(rows)
        self.ws._ws.backends = {}
        self.ws.rows = lambda entity, where, select: self.ws._ws.query(entity).where(
            where).select(*select).execute().rows()
        self.ws.entities = self.ws._ws.entities


def _table_rows(ws, db_id):
    return ws.query(TableEntity).where({"db_id": {"$eq": db_id}}).select("object_id", "db_id", "name", "desc").execute().rows()


def _column_rows(ws, db_id, table="orders"):
    return ws.query(ColumnEntity).where({"db_id": {"$eq": db_id}, "table_name": {"$eq": table}}).select(
        "object_id", "db_id", "table_name", "name", "datatype_orig", "desc", "profile_desc").execute().rows()


def _db_info(ws, db_id):
    return {"db_id": db_id, "tables": _table_rows(ws, db_id), "columns": {"orders": _column_rows(ws, db_id)}}


def _tab_info(ws, db_id, table_name):
    return {"table": table_name, "columns": _column_rows(ws, db_id, table_name)}


def _col_info(ws, db_id, table_name, col_name, **kwargs):
    rows = _column_rows(ws, db_id, table_name)
    if col_name:
        rows = [row for row in rows if row["name"] == col_name]
    return {"table": table_name, "columns": rows}


def _search(ws, db_id, keyword, **kwargs):
    return _column_rows(ws, db_id)


def _query_knowledge(ws, db_id, entity, **kwargs):
    rows = _table_rows(ws, db_id) if entity == "table" else _column_rows(ws, db_id)
    return {"rows": rows, "returned": len(rows), "truncated": False, "complete": True}


def _query_frame(ws, entities, entity, *, spec=None, scope=None):
    rows = _table_rows(ws, scope[1]) if entity == "table" else _column_rows(ws, scope[1])
    fields = list((spec or {}).get("select") or (rows[0].keys() if rows else []))
    return {"columns": fields, "rows": [{field: row.get(field) for field in fields} for row in rows], "n": len(rows), "truncated": False}


class RunDescriptionOverlayTests(unittest.TestCase):
    def test_query_spec_desc_only_raw_table(self):
        source = _Source()
        descriptions = [dict(logical_source_id="logical", source_id=source.id,
                             table_name="orders", column_name="id", content="PRIVATE")]
        def project(ws, entities, entity, *, spec, scope):
            rows = ws.query(ColumnEntity).where({"db_id": {"$eq": scope[1]}}).select(
                "object_id", "desc").execute().rows()
            return dict(columns=["desc"], rows=[{"desc": r["desc"]} for r in rows],
                        n=len(rows), truncated=False)
        with patch.object(main_tools, "_query_frame", side_effect=project), bind_source(
                source, lambda text: [0.0], "", descriptions):
            result = main_tools.query_spec(source.id, "column", {"select": ["desc"]})
        self.assertIn("PRIVATE", str(result))

    def test_all_six_tools_are_scoped_to_the_bound_session(self):
        source = _Source()
        descriptions = [{"logical_source_id": "logical", "source_id": source.id, "table_name": "orders", "column_name": "",
                         "content": "A table meaning", "origin": "run"},
                        {"logical_source_id": source.id, "table_name": "orders", "column_name": "id",
                         "content": "A column meaning", "origin": "run"}]
        calls = {
            "get_db_info": lambda: main_tools.get_db_info(source.id),
            "get_tab_info": lambda: main_tools.get_tab_info(source.id, "orders"),
            "get_col_info": lambda: main_tools.get_col_info(source.id, "orders", "id"),
            "search_columns": lambda: main_tools.search_columns(source.id, "id"),
            "query_knowledge": lambda: main_tools.query_knowledge(source.id, "column"),
            "query_spec": lambda: main_tools.query_spec(source.id, "column", {"select": ["name", "desc"]}),
        }
        with patch.object(main_tools._SOURCE_REGISTRY, "get", return_value=None), \
             patch.object(main_tools, "_active_profile_for", return_value=None), \
             patch.object(main_tools, "db_info", side_effect=_db_info), \
             patch.object(main_tools, "tab_info", side_effect=_tab_info), \
             patch.object(main_tools, "col_info", side_effect=_col_info), \
             patch.object(main_tools, "fuzzy_enum", side_effect=_search), \
             patch.object(main_tools, "_query_knowledge", side_effect=_query_knowledge), \
             patch.object(main_tools, "_query_frame", side_effect=_query_frame):
            # Empty owner is intentional. Run overlays must work for host
            # sessions that do not have personal rule ownership.
            with bind_source(source, lambda text: [0.0], "", descriptions):
                scoped = {name: call() for name, call in calls.items()}
            with bind_source(source, lambda text: [0.0], "", []):
                clean = {name: call() for name, call in calls.items()}

        for name, result in scoped.items():
            text = json.dumps(result, ensure_ascii=False)
            self.assertIn("A ", text, name)
        for name, result in clean.items():
            text = json.dumps(result, ensure_ascii=False)
            self.assertNotIn("A table meaning", text, name)
            self.assertNotIn("A column meaning", text, name)
            self.assertIn("public", text, name)


if __name__ == "__main__":
    unittest.main()
