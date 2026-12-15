"""Engine-owned, immutable rule/example indexes and scalar knowledge reads.

HB is authoritative. Entity-only generations export its existing vectors without
embedding or normalization; ranking reuses ExactVectorIndex's HB cosine formula.
Schema/value reads reuse the phase-2 SQLite projection. Unsupported query shapes
return None so the caller retains HB's validation and execution behavior.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from functools import partial
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import threading
from types import SimpleNamespace
from typing import Any
import uuid

import numpy as np
from .sidecar_generations import (claim_generation, collect_generations as _collect_generations,
                                  disk_guard as _disk_guard)

from .value_sidecar import (PAGE, JSON_FIELDS, SidecarUnavailable, _decoded,
                            _encoded, _fields, _identity, _metadata_pages,
                            _quote, _readonly, _create_entity)
from .vector_index import ExactVectorIndex

log = logging.getLogger(__name__)
FORMAT_VERSION = 1
ENTITIES = {"Rule": "rules", "RuleEntity": "rules", "rule": "rules", "rules": "rules",
            "Example": "examples", "ExampleEntity": "examples", "example": "examples", "examples": "examples",
            "Table": "tables", "TableEntity": "tables", "table": "tables", "tables": "tables",
            "Column": "columns", "ColumnEntity": "columns", "column": "columns", "columns": "columns",
            "EnumValue": "enums", "EnumValueEntity": "enums", "enum_value": "enums", "enums": "enums"}
VECTORS = {"rules": ("title_vec", "desc_vec"), "examples": ("question_vec",)}
ATTRS = {"rules": "Rule", "examples": "Example", "tables": "Table", "columns": "Column", "enums": "EnumValue"}


class _Unsupported(Exception):
    pass


class _NotReady(_Unsupported):
    pass


class _NeedsGrammar(_Unsupported):
    pass


def _logical_scalar(dtype, value):
    if value is None or dtype is None:
        return value
    # Boolean.decode is intentionally a passthrough in HB; its SQL backend
    # receives bool from SQLAlchemy, whereas this sidecar stores INTEGER.
    identifier = getattr(type(dtype), "identifier", None)
    if identifier == "boolean":
        return bool(value)
    if identifier == "float":
        return float(value)
    return dtype.decode(value)


def _logical_row(entity, row):
    return {field: _logical_scalar(entity.schema().get(field).dtype, value)
            for field, value in _decoded(row).items()}


def _sqlite_value(value):
    # HB integers are arbitrary precision; SQLite bindings/JSON integers are
    # signed 64-bit. Other operands stay in HB's exact portable predicate.
    if isinstance(value, float):
        # sqlite3 binds NaN as NULL; JSON membership can also reinterpret
        # nonfinite numbers. Keep HB's original floating-point predicates.
        return math.isfinite(value)
    return (value is None or isinstance(value, (str, bool))
            or isinstance(value, int) and -(2**63) <= value < 2**63)


def _name(entity: str | type) -> str | None:
    return ENTITIES.get(entity if isinstance(entity, str) else entity.__name__)


def _owner(row: dict) -> str | None:
    from rubiksql_hb.tools.knowledge import rule_owner
    return rule_owner(row.get("tags"))


def _expr_where(expr):
    """Lower HB's normalized expression nodes into the SQL filter vocabulary."""
    from heavenbase.filters.spec import And, Filter, Not, Or
    if expr is None:
        return None
    if isinstance(expr, Filter):
        return {expr.field: {"$" + expr.op: expr.value}}
    if isinstance(expr, (And, Or)):
        return {"$and" if isinstance(expr, And) else "$or": [_expr_where(item) for item in expr.clauses]}
    if isinstance(expr, Not):
        return {"$not": _expr_where(expr.inner)}
    raise TypeError(f"Unsupported expression {type(expr).__name__}")


def _resident_size(value, seen=None):
    """Count retained scalar containers and raw array bytes without materializing."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if isinstance(value, np.ndarray):
        return size + (int(value.nbytes) if not value.flags.owndata else 0)
    if isinstance(value, dict):
        return size + sum(_resident_size(key, seen) + _resident_size(item, seen) for key, item in value.items())
    if isinstance(value, (list, tuple, set, frozenset)):
        return size + sum(_resident_size(item, seen) for item in value)
    if isinstance(value, ExactVectorIndex):
        return size + _resident_size(vars(value), seen)
    return size


def _build_entity(workspace, name: str, directory: Path, dimension: int, check) -> None:
    """Copy bounded scalar/vector pages; rules have both vectors inline in main."""
    entity = getattr(workspace.entities, ATTRS[name])
    fields, vector_fields = _fields(entity), VECTORS[name]
    connection = sqlite3.connect(directory / "metadata.sqlite")
    matrices = {}
    try:
        _create_entity(connection, name, fields, extra=("vector_row INTEGER UNIQUE",))
        selected = fields + ["vector_row"]
        insert = f"INSERT INTO {_quote(name)} ({','.join(map(_quote, selected))}) VALUES ({','.join('?' for _ in selected)})"
        # A raw inline vector occupies only the bounded current page. The rule
        # collection itself holds one primary embedding, so it cannot supply
        # the two independent title/description branches.
        if name == "rules":
            count = 0
            for page in _metadata_pages(workspace, entity, ["object_id"], check=check):
                count += len(page)
            for field in vector_fields:
                target = directory / (field + ".npy")
                if count:
                    matrices[field] = np.lib.format.open_memmap(target, mode="w+", dtype=np.float32, shape=(count, dimension))
                else:
                    np.save(target, np.zeros((0, dimension), dtype=np.float32))
            offset = 0
            for page in _metadata_pages(workspace, entity, fields + list(vector_fields), check=check):
                for field, matrix in matrices.items():
                    values = np.asarray([row[field] for row in page], dtype=np.float32)
                    if values.shape != (len(page), dimension) or offset + len(page) > count:
                        raise SidecarUnavailable("rule vector dimensions/count differ from scalar records")
                    matrix[offset:offset + len(page)] = values
                connection.executemany(insert, [tuple(_encoded(field, row.get(field)) for field in fields) + (offset + i,)
                                                for i, row in enumerate(page)])
                offset += len(page)
                connection.commit()
            if offset != count:
                raise SidecarUnavailable("rules changed during sidecar export")
        else:
            for page in _metadata_pages(workspace, entity, fields, check=check):
                connection.executemany(insert, [tuple(_encoded(field, row.get(field)) for field in fields) + (None,)
                                                for row in page])
                connection.commit()
            count = connection.execute(f"SELECT COUNT(*) FROM {_quote(name)}").fetchone()[0]
            target = directory / "question_vec.npy"
            matrix = np.lib.format.open_memmap(target, mode="w+", dtype=np.float32, shape=(count, dimension)) if count else None
            if matrix is None:
                np.save(target, np.zeros((0, dimension), dtype=np.float32))
            else:
                matrices["question_vec"] = matrix
            collection = workspace.vec_backend()._collection(entity.schema().entity_id)
            offset = 0
            while True:
                check()
                got = collection.get(limit=PAGE, offset=offset, include=["embeddings"])
                ids = list(got.get("ids") or [])
                if not ids:
                    break
                values = np.asarray(got["embeddings"], dtype=np.float32)
                if values.shape != (len(ids), dimension) or offset + len(ids) > count or matrix is None:
                    raise SidecarUnavailable("example vector dimensions/count differ from scalar records")
                matrix[offset:offset + len(ids)] = values
                before = connection.total_changes
                connection.executemany(f"UPDATE {_quote(name)} SET vector_row=? WHERE object_id=? AND vector_row IS NULL",
                                       [(offset + i, str(oid)) for i, oid in enumerate(ids)])
                if connection.total_changes - before != len(ids):
                    raise SidecarUnavailable("example vector IDs differ from scalar records")
                connection.commit()
                offset += len(ids)
                if len(ids) < PAGE:
                    break
            if offset != count:
                raise SidecarUnavailable("example scalar/vector counts differ")
        for matrix in matrices.values():
            matrix.flush()
        connection.execute(f"CREATE INDEX db_scope ON {_quote(name)}(db_id,object_id)")
        connection.commit()
    finally:
        # A failed export's traceback can retain both this dictionary and the
        # loop-local matrix. Release Windows mappings explicitly before the
        # caller removes the failed generation, even if Python objects survive.
        for matrix in matrices.values():
            matrix._mmap.close()
        matrices.clear()
        connection.close()


class _Filter:
    """SQL boolean tree with HB's portable predicates for nontrivial field ops."""

    def __init__(self, entity, fields, *, resolver=None, config=None, dtypes=None, having=False):
        self.entity, self.fields = entity, set(fields)
        self.resolver, self.config = resolver, config
        self.dtypes, self.having = dtypes, having
        self.args: list[Any] = []
        self.functions: list[tuple[str, Any]] = []

    def field(self, name):
        if not isinstance(name, str) or name not in self.fields:
            raise _Unsupported()
        return _quote(name)

    def compile(self, node):
        try:
            return self._compile(node)
        except _NeedsGrammar:
            # The common canonical tree remains on the direct compiler path.
            # Dotted Json fields, empty logical clauses and authored aliases
            # use HB's own grammar rather than a second alias implementation.
            from heavenbase.query.json import query_expr
            self.args.clear()
            self.functions.clear()
            try:
                expression = query_expr(node, None if self.having else self.entity.schema(), resolver=self.resolver)
                return self._compile(_expr_where(expression))
            except (LookupError, TypeError, ValueError, AttributeError, _NeedsGrammar):
                raise _Unsupported() from None

    def _compile(self, node):
        if node is None or node == {}:
            return "1"
        if not isinstance(node, dict):
            raise _Unsupported()
        expressions = []
        for name, condition in node.items():
            if name in {"$and", "$or"}:
                if isinstance(condition, list) and (not condition or any(item is None or item == {} for item in condition)):
                    raise _NeedsGrammar()
                if not isinstance(condition, list):
                    raise _Unsupported()
                expressions.append("(" + (" AND " if name == "$and" else " OR ").join(self._compile(item) for item in condition) + ")")
            elif name == "$not":
                if condition is None or condition == {}:
                    raise _NeedsGrammar()
                expressions.append("NOT (" + self._compile(condition) + ")")
            else:
                if name not in self.fields:
                    raise _NeedsGrammar()
                column = self.field(name)
                operators = condition if isinstance(condition, dict) else {"$eq": condition}
                if not operators:
                    raise _NeedsGrammar()
                for operator, value in operators.items():
                    from heavenbase.execution.handlers.filters import normalize_filter_value
                    from heavenbase.filters.ops import normalize_op
                    try:
                        dtype = self.dtypes[name] if self.dtypes is not None else self.entity.schema().get(name).dtype
                        try:
                            op = normalize_op(str(operator), resolver=self.resolver)
                        except LookupError:
                            raise _NeedsGrammar() from None
                        if op == "contains" and type(dtype).identifier == "array":
                            op = "array_contains"
                        if self.having:
                            from heavenbase.query.aggregate import _normalize_having_value
                            value = _normalize_having_value(dtype, op, value, self.resolver)
                        else:
                            value = normalize_filter_value(dtype, op, value, resolver=self.resolver)
                    except (LookupError, TypeError, ValueError, AttributeError):
                        raise _Unsupported() from None
                    # Scalar binary equality and membership map exactly and
                    # preserve SQLite's database/object-id scope indexes.
                    if op in {"eq", "ne"} and _sqlite_value(value) and name not in JSON_FIELDS:
                        self.args.append(value)
                        expressions.append(f"{column} IS {'NOT ' if op == 'ne' else ''}?")
                    elif op == "in" and isinstance(value, (list, tuple)) and name not in JSON_FIELDS and all(_sqlite_value(x) for x in value):
                        self.args.append(json.dumps(value, ensure_ascii=False))
                        # Keep the outer column outside the json_each scope
                        # (the entity itself may have a field named "value").
                        # Null membership is explicit and every leaf is 0/1.
                        null_member = f" OR {column} IS NULL" if None in value else ""
                        expressions.append(f"(COALESCE({column} IN (SELECT value FROM json_each(?)),0){null_member})")
                    elif op in {"gt", "gte", "lt", "lte"} and value is not None and _sqlite_value(value) and name not in JSON_FIELDS:
                        self.args.append(value)
                        comparison = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}[op]
                        expressions.append(f"COALESCE({column} {comparison} ?,0)")
                    else:
                        # Reuse HB's exact Unicode/array/typed comparison
                        # semantics rather than approximating contains with LIKE.
                        from heavenbase.execution.handlers.predicates import Predicate
                        try:
                            predicate = Predicate.load(op, dtype, resolver=self.resolver)
                            prepared = predicate.compile(value, resolver=self.resolver, config=self.config)
                        except (LookupError, TypeError, ValueError, AttributeError):
                            raise _Unsupported() from None
                        function = "knowledge_predicate_" + str(len(self.functions))
                        def match(raw, predicate=predicate, prepared=prepared, dtype=dtype, field=name):
                            if raw is not None and field in JSON_FIELDS:
                                raw = json.loads(raw)
                            return int(bool(predicate.match(dtype.decode(raw) if raw is not None else None, prepared)))
                        self.functions.append((function, match))
                        expressions.append(f"{function}({column})")
        return "(" + " AND ".join(expressions) + ")" if expressions else "1"

    @contextmanager
    def bound(self, connection):
        for name, function in self.functions:
            connection.create_function(name, 1, function)
        try:
            yield
        finally:
            for name, _ in self.functions:
                connection.create_function(name, 1, None)


class KnowledgeIndex:
    """One version's immutable rule/example generations, each loaded once."""

    def __init__(self, workspace, root: Path, pointer: dict):
        self.workspace, self.root, self.identity = workspace, root, pointer["identity"]
        self.generations = {name: pointer[name] for name in VECTORS}
        self._lock = threading.RLock()
        self._leases, self._connections = [], {}
        with _disk_guard(root):
            try:
                for name, generation in self.generations.items():
                    if generation is not None:
                        lease = claim_generation(root, generation)
                        self._leases.append(lease)
                        self._connections[name] = _readonly(root / generation / "metadata.sqlite")
            except BaseException:
                for connection in self._connections.values():
                    connection.close()
                for lease in self._leases:
                    lease.release()
                raise
        self._fields = {name: [row["name"] for row in connection.execute(f"PRAGMA table_info({_quote(name)})")
                              if row["name"] != "vector_row"] for name, connection in self._connections.items()}
        self._indexes: dict[tuple[str, str], ExactVectorIndex] = {}
        self._records: dict[str, dict[str, dict]] = {}
        self._owners: dict[tuple[str, str], tuple[str, ...]] = {}
        self._triggers: dict[str, tuple[str, ...]] = {}
        self._trigger_programs: dict[str, tuple[Any, ...]] = {}
        self._catalog_generation = None
        self._catalog = {}
        self._closed = self._retiring = False
        self._readers = 0
        self._local = threading.local()

    def _check(self):
        if self._closed or (self._retiring and not getattr(self._local, "depth", 0)):
            raise SidecarUnavailable("knowledge generation is retired")

    @property
    def complete(self):
        return all(self.generations.values())

    @contextmanager
    def reading(self):
        with self._lock:
            self._check()
            self._readers += 1
            self._local.depth = getattr(self._local, "depth", 0) + 1
        try:
            yield self
        finally:
            with self._lock:
                self._readers -= 1
                self._local.depth -= 1
                if self._retiring and not self._readers:
                    self._close_handles()
            if self._closed:
                _collect_generations(self.root)

    @contextmanager
    def _source(self, name):
        self._check()
        entity = getattr(self.workspace.entities, ATTRS[name])
        if name in VECTORS:
            if name not in self._connections:
                raise _NotReady()
            with self._lock:
                yield self._connections[name], self._fields[name], entity
        else:
            sidecar = self.workspace.value_sidecar()
            if sidecar is None or any(self.identity.get(key) != value for key, value in sidecar.identity.items()):
                raise _NotReady()
            with sidecar.reading(), sidecar._lock:
                connection = sidecar._enums if name == "enums" else sidecar._metadata
                yield connection, [f for f in sidecar._fields[name] if f in entity.schema().fields], entity

    def rows(self, entity, *, where=None, fields=None, order=None, limit=None, offset=0):
        from .main_runtime import _application_where
        where = _application_where(where)
        name = _name(entity)
        if name is None:
            return None
        try:
            with self._source(name) as (connection, available, cls):
                compiler = self._compiler(cls, available)
                selected = list(available) if fields is None else list(fields)
                if not selected:
                    raise _Unsupported()
                columns = ",".join(compiler.field(field) for field in selected)
                condition = compiler.compile(where)
                ordering = self._order(order, compiler, default="object_id")
                if int(offset or 0) < 0 or (limit is not None and int(limit) < 0):
                    raise _Unsupported()
                sql = f"SELECT {columns} FROM {_quote(name)} WHERE {condition} ORDER BY {ordering} LIMIT ? OFFSET ?"
                with compiler.bound(connection):
                    return [_logical_row(cls, row) for row in connection.execute(sql, [*compiler.args, -1 if limit is None else int(limit), int(offset or 0)])]
        except _Unsupported:
            return None

    def _compiler(self, entity, fields):
        raw = self.workspace._ws
        return _Filter(entity, fields, resolver=getattr(raw, "module_resolver", None),
                       config=getattr(getattr(raw, "context", None), "config", None))

    @staticmethod
    def _order(order, compiler, *, default):
        if order is None or order == []:
            return default
        if not isinstance(order, list) or any(not isinstance(item, str) for item in order):
            raise _Unsupported()
        # HB's stable frame order keeps nulls last in both directions.
        expressions = []
        for item in order:
            column = compiler.field(item[1:] if item.startswith("-") else item)
            expressions.extend([column + " IS NULL ASC", column + (" DESC" if item.startswith("-") else " ASC")])
        # ResultFrame.sort is stable: ties retain the original object/group
        # encounter order, including when the requested keys are all equal.
        return ",".join([*expressions, default])

    def frame(self, entity, spec):
        """Execute scalar query grammar without falling back to vector hydration.

        The usual filter/projection/reducer pages stay in SQLite. JSON payload
        groups and other portable operations reuse HB's pure frame/reducer
        helpers over only their needed scalar columns from that same SQLite.
        """
        name = _name(entity)
        if name is None:
            return None
        cls = getattr(self.workspace.entities, ATTRS[name])
        from heavenbase import DEFAULT_CONTEXT
        from heavenbase.query.json import load
        from heavenbase.query.aggregate import validate_aggregate, validate_having
        raw = self.workspace._ws
        authority = getattr(raw, "context", DEFAULT_CONTEXT)
        resolver = getattr(raw, "module_resolver", None)
        resolver = authority.modules() if resolver is None else resolver
        query = load(SimpleNamespace(module_resolver=resolver), cls, spec).spec
        query.require_executable()
        if query.near is not None or query.traverse is not None:
            return None  # These are explicitly vector/graph requests, not scalar reads.
        if name in VECTORS and name not in self._connections:
            return None
        if query.aggregate is not None:
            validate_aggregate(cls.schema(), query.aggregate, resolver=resolver)
            validate_having(cls.schema(), query.aggregate, query.having, resolver=resolver, config=authority.config)
        body = {key: value for key, value in spec.items() if key not in {"unsafe", "available"}}
        if query.filter is not None:
            body["filter"] = _expr_where(query.filter)
        if query.select:
            selected = [field for field in query.select if not field.endswith(("_vec", "_vector"))]
            body["select"] = ["object_id", *[field for field in selected if field != "object_id"]]
        # SUM/AVG use HB's Python reducers (including arbitrary-size integers),
        # and payload ordering/groups keep HB's typed value semantics.
        portable = (bool(query.aggregate and any(metric.op in {"sum", "avg"} for metric in query.aggregate.metrics.values()))
                    or any(order.field in JSON_FIELDS or "." in order.field for order in query.order)
                    or len(set(query.select)) != len(query.select))
        result = None if portable else self._sql_frame(entity, body)
        if result is not None:
            return result
        return self._portable_frame(name, cls, query, resolver, authority.config)

    def _portable_frame(self, name, cls, query, resolver, config):
        from heavenbase.execution.frame.aggregate import aggregate_frame, filter_frame
        from heavenbase.execution.frame.json_path import derive_json_path_columns
        from heavenbase.execution.frame.result import ResultFrame
        from heavenbase.query.aggregate import having_predicate, reducer_for
        from heavenbase.query.json_path import json_path_columns
        try:
            with self._source(name) as (connection, available, _):
                if query.aggregate is not None:
                    names = [*query.aggregate.group_by, *(metric.field for metric in query.aggregate.metrics.values())]
                elif query.select:
                    names = [field for field in query.select if not field.endswith(("_vec", "_vector"))]
                else:
                    names = list(available)
                names += [order.field for order in query.order] if query.aggregate is None else []
                paths = json_path_columns(cls.schema(), names)
                required = {"object_id", *(paths[field][0] if field in paths else field for field in names)}
                selected = [field for field in available if field in required]
                compiler = self._compiler(cls, available)
                condition = compiler.compile(_expr_where(query.filter))
                sql = f"SELECT {','.join(map(_quote, selected))} FROM {_quote(name)} WHERE {condition} ORDER BY object_id"
                with compiler.bound(connection):
                    rows = [_logical_row(cls, row) for row in connection.execute(sql, compiler.args)]
            frame = ResultFrame.from_rows(rows, cols=selected)
            frame = derive_json_path_columns(cls.schema(), frame, paths)
            if query.aggregate is not None:
                metrics = {output: (metric.field, partial(reducer_for(metric.op, resolver=resolver).reduce,
                                                         options=metric.options, config=config))
                           for output, metric in query.aggregate.metrics.items()}
                frame = aggregate_frame(frame, group_by=query.aggregate.group_by, metrics=metrics)
                if query.having is not None:
                    frame = filter_frame(frame, having_predicate(cls.schema(), query.aggregate, query.having,
                                                                  resolver=resolver, config=config))
            for order in reversed(query.order):
                frame = frame.sort(order.field, order.desc)
            frame = frame.limit(query.limit, query.offset)
            if query.aggregate is None:
                fields = ([field for field in query.select if not field.endswith(("_vec", "_vector"))]
                          if query.select else list(available))
                # Entity projections always retain identity, including a
                # request which selected only subsequently stripped vectors.
                frame = frame.project(fields or ["object_id"])
            return {"columns": frame.col_names(), "rows": frame.rows()}
        except _NotReady:
            return None
        except _Unsupported:
            # Unsupported *scalar* grammar must not re-enter HB row hydration.
            raise ValueError("query requires an unavailable scalar sidecar field") from None

    def _sql_frame(self, entity, spec):
        """Push supported projection/filter/group/reducer pages into SQLite."""
        name = _name(entity)
        if name is None or not isinstance(spec, dict) or set(spec) - {"filter", "select", "group_by", "aggregate", "having", "order", "limit", "offset"}:
            return None
        try:
            with self._source(name) as (connection, available, cls):
                compiler = self._compiler(cls, available)
                condition = compiler.compile(spec.get("filter"))
                groups, metrics = spec.get("group_by") or [], spec.get("aggregate") or {}
                if not isinstance(groups, list) or not isinstance(metrics, dict):
                    raise _Unsupported()
                grouped = bool(groups or metrics)
                if grouped and "select" in spec:
                    raise _Unsupported()
                columns = []
                expressions = []
                dtypes = {}
                if grouped:
                    for field in groups:
                        if field in JSON_FIELDS:
                            raise _Unsupported()
                        expressions.append(compiler.field(field))
                        columns.append(field)
                        dtypes[field] = cls.schema().get(field).dtype
                    for alias, metric in metrics.items():
                        if not isinstance(alias, str) or not isinstance(metric, dict) or len(metric) != 1:
                            raise _Unsupported()
                        op, options = next(iter(metric.items()))
                        if op not in {"count", "min", "max", "sum", "avg"} or not isinstance(options, dict) or set(options) - {"field", "distinct"}:
                            raise _Unsupported()
                        field = options.get("field")
                        if field in JSON_FIELDS or options.get("distinct") not in {None, False, True}:
                            raise _Unsupported()
                        source = compiler.field(field)
                        # SUM/AVG follow HB's numeric input contract. The
                        # scalar sidecar stores only n_rows as a numeric metric.
                        if op in {"sum", "avg"} and field != "n_rows":
                            raise _Unsupported()
                        if options.get("distinct") and op != "count":
                            raise _Unsupported()
                        expressions.append(f"{op.upper()}({'DISTINCT ' if options.get('distinct') else ''}{source}) AS {_quote(alias)}")
                        columns.append(alias)
                        from heavenbase.query.aggregate import reducer_for
                        dtypes[alias] = reducer_for(op, resolver=compiler.resolver).result_dtype(
                            cls.schema().get(field).dtype, {key: value for key, value in options.items() if key != "field"}, resolver=compiler.resolver)
                    if not expressions:
                        raise _Unsupported()
                else:
                    selected = spec.get("select", available)
                    if not isinstance(selected, list) or not selected:
                        raise _Unsupported()
                    columns = list(selected)
                    expressions = [compiler.field(field) for field in columns]
                sql = f"SELECT {','.join(expressions)} FROM {_quote(name)} WHERE {condition}"
                if groups:
                    sql += " GROUP BY " + ",".join(compiler.field(field) for field in groups)
                if spec.get("having"):
                    # SQLite resolves a colliding HAVING name to the source
                    # column. HB resolves it to the reducer output instead.
                    if set(metrics).intersection(available):
                        raise _Unsupported()
                    # Native scalar HAVING aliases are safe; portable typed
                    # predicates use the row type, so decline those shapes.
                    having = self._compiler(cls, columns)
                    having.dtypes, having.having = dtypes, True
                    clause = having.compile(spec["having"])
                    if having.functions:
                        raise _Unsupported()
                    sql += " HAVING " + clause
                    compiler.args.extend(having.args)
                ordering = self._compiler(cls, columns if grouped else available)
                # HB's aggregate execution keeps the first object's lexical
                # order for groups that have no explicit output ordering.
                default = 'MIN("object_id")' if groups else "1" if metrics else '"object_id"'
                sql += " ORDER BY " + self._order(spec.get("order"), ordering, default=default)
                limit, offset = spec.get("limit"), int(spec.get("offset") or 0)
                if offset < 0 or (limit is not None and int(limit) < 0):
                    raise _Unsupported()
                sql += " LIMIT ? OFFSET ?"
                args = [*compiler.args, -1 if limit is None else int(limit), offset]
                with compiler.bound(connection):
                    rows = [_logical_row(cls, row) if not grouped else {
                        field: _logical_scalar(dtypes[field], value)
                        for field, value in dict(row).items()} for row in connection.execute(sql, args)]
                return {"columns": columns, "rows": rows}
        except _Unsupported:
            return None

    def _load_entity(self, name):
        with self._lock:
            self._check()
            if name not in self._connections:
                return False
            if name in self._records:
                return True
            rows = tuple(_logical_row(getattr(self.workspace.entities, ATTRS[name]), row) for row in self._connections[name].execute(
                f"SELECT {','.join(map(_quote, self._fields[name]))} FROM {_quote(name)} ORDER BY vector_row"))
            records = {str(row["object_id"]): row for row in rows}
            indexes = {}
            for field in VECTORS[name]:
                matrix = np.load(self.root / self.generations[name] / (field + ".npy"), mmap_mode="r", allow_pickle=False)
                if matrix.shape != (len(rows), self.identity["dimension"]):
                    raise SidecarUnavailable("knowledge vector shape differs from scalar records")
                indexes[(name, field)] = ExactVectorIndex([row["object_id"] for row in rows], [row["db_id"] for row in rows],
                                                         [row["object_id"] for row in rows], matrix)
            if name == "rules":
                from rubiksql_hb.tools.knowledge import _normalize_rule_text
                owners, triggers = {}, {}
                for row in rows:
                    owner = _owner(row)
                    if owner:
                        owners.setdefault((row["db_id"], owner), []).append(str(row["object_id"]))
                    if row.get("triggers"):
                        triggers.setdefault(row["db_id"], []).append(str(row["object_id"]))
                        programs = []
                        for trigger in row["triggers"]:
                            needle = _normalize_rule_text(trigger)
                            if needle:
                                programs.append(needle if re.search(r"[\u3400-\u9fff]", needle) else
                                                re.compile(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])"))
                        self._trigger_programs[str(row["object_id"])] = tuple(programs)
                self._owners = {key: tuple(sorted(ids)) for key, ids in owners.items()}
                self._triggers = {key: tuple(sorted(ids)) for key, ids in triggers.items()}
            self._indexes.update(indexes)
            self._records[name] = records
            return True

    def search(self, entity, field, vector, top_k, *, db_id, where=None):
        from .main_runtime import _application_where
        where = _application_where(where)
        name = _name(entity)
        if name not in VECTORS or field not in VECTORS[name]:
            return None
        if not self._load_entity(name):
            return None
        ids = None
        if where:
            selected = self.rows(entity, where={"$and": [{"db_id": {"$eq": db_id}}, where]}, fields=["object_id"])
            if selected is None:
                return None
            ids = {row["object_id"] for row in selected}
        with self._lock:
            self._check()
            index, records = self._indexes[(name, field)], self._records[name]
        hits = index.search(vector, top_k, db_id=db_id, tables=ids)
        return [{**deepcopy(records[oid]), "score": score} for oid, score in hits]

    def own_rules(self, db_id, owner):
        if not self._load_entity("rules"):
            return None
        with self._lock:
            return [deepcopy(self._records["rules"][oid]) for oid in self._owners.get((db_id, owner), ())]

    def trigger_rules(self, db_id):
        if not self._load_entity("rules"):
            return None
        with self._lock:
            return [deepcopy(self._records["rules"][oid]) for oid in self._triggers.get(db_id, ())]

    def match_triggers(self, db_id, text, exclude_ids=None):
        """Compile stored literal triggers once, preserving the core matcher."""
        from rubiksql_hb.tools.knowledge import _normalize_rule_text
        haystack = _normalize_rule_text(text)
        excluded = set(exclude_ids or [])
        if not self._load_entity("rules"):
            return None
        with self._lock:
            rows = [deepcopy(self._records["rules"][oid]) for oid in self._triggers.get(db_id, ())
                    if oid not in excluded and haystack and any(
                        program in haystack if isinstance(program, str) else program.search(haystack) is not None
                        for program in self._trigger_programs.get(oid, ()))]
        return sorted(rows, key=lambda row: (str(row.get("title") or ""), str(row.get("object_id") or "")))

    def _catalog_for(self, db_id):
        sidecar = self.workspace.value_sidecar()
        if sidecar is None or any(self.identity.get(key) != value for key, value in sidecar.identity.items()):
            return None
        with sidecar.reading(), sidecar._lock, self._lock:
            self._check()
            generation = sidecar.schema_directory.name
            if self._catalog_generation != generation:
                self._catalog_generation, self._catalog = generation, {}
            if db_id not in self._catalog:
                from rubiksql_hb.knowledge_provenance import table_row_count
                tables = sidecar.rows("tables", db_id=db_id, fields=["name", "n_rows", "knowledge_metadata"])
                columns = sidecar.rows("columns", db_id=db_id, fields=["table_name", "name", "knowledge_metadata", "profile_metrics"])
                sampled = set()
                for row in columns:
                    metadata, metrics = row.get("knowledge_metadata") or {}, row.get("profile_metrics") or {}
                    if metadata.get("enum_from_sample") or metrics.get("from_sample") or (metrics.get("sampling") or {}).get("sampled"):
                        sampled.add((row.get("table_name"), row.get("name")))
                self._catalog[db_id] = {"table_counts": {row["name"]: table_row_count(row) for row in tables},
                                        "sampled_columns": sampled, "table_names": {row["name"] for row in tables},
                                        "column_names": {(row["table_name"], row["name"]) for row in columns}}
            return self._catalog[db_id]

    def table_counts(self, db_id):
        catalog = self._catalog_for(db_id)
        return None if catalog is None else deepcopy(catalog["table_counts"])

    def sampled_columns(self, db_id):
        catalog = self._catalog_for(db_id)
        return None if catalog is None else set(catalog["sampled_columns"])

    def table_names(self, db_id):
        catalog = self._catalog_for(db_id)
        return None if catalog is None else set(catalog["table_names"])

    def column_names(self, db_id):
        catalog = self._catalog_for(db_id)
        return None if catalog is None else set(catalog["column_names"])

    @property
    def resident_nbytes(self):
        with self._lock:
            return _resident_size((self._fields, self._indexes, self._records, self._owners,
                                   self._triggers, self._trigger_programs, self._catalog))

    @property
    def nbytes(self):
        return self.resident_nbytes

    def _close_handles(self):
        if not self._closed:
            self._closed = True
            for connection in self._connections.values():
                connection.close()
            self._indexes.clear()
            self._records.clear()
            self._catalog.clear()
            self._owners.clear()
            self._triggers.clear()
            self._trigger_programs.clear()
            for lease in self._leases:
                lease.release()
            self._leases.clear()

    def close(self):
        with self._lock:
            self._retiring = True
            if not self._readers:
                self._close_handles()
        if self._closed:
            _collect_generations(self.root)


class KnowledgeIndexManager:
    """One lazy builder with per-entity refresh and atomic ready publication."""

    def __init__(self, workspace):
        self.workspace = workspace
        self.root = Path(workspace.directory) / "engine_knowledge_sidecar"
        self._condition = threading.Condition(threading.RLock())
        self._ready = None
        self._closed = self._building = False
        self._revision = 0
        self._attempted = self._pointer_generation = None
        self._thread = None
        self._builder_ident = None
        self._retained = {}
        self._retained_catalog = None

    def _retain_ready(self, changed=None):
        """Keep unaffected immutable mappings/mmap handles across entity writes."""
        ready = self._ready
        if ready is None:
            return
        with ready._lock:
            for name, generation in ready.generations.items():
                if name != changed and name in ready._records:
                    self._retained[name] = {"generation": generation, "records": ready._records[name],
                                            "indexes": {key: index for key, index in ready._indexes.items() if key[0] == name},
                                            "owners": dict(ready._owners) if name == "rules" else {},
                                            "triggers": dict(ready._triggers) if name == "rules" else {},
                                            "programs": dict(ready._trigger_programs) if name == "rules" else {}}
            self._retained_catalog = (ready._catalog_generation, dict(ready._catalog))

    def _new_index(self, pointer):
        ready = KnowledgeIndex(self.workspace, self.root, pointer)
        for name, state in self._retained.items():
            if pointer.get(name) == state["generation"]:
                ready._records[name] = state["records"]
                ready._indexes.update(state["indexes"])
                if name == "rules":
                    ready._owners, ready._triggers, ready._trigger_programs = state["owners"], state["triggers"], state["programs"]
        if self._retained_catalog:
            ready._catalog_generation, ready._catalog = self._retained_catalog
        self._retained.clear()
        self._retained_catalog = None
        return ready

    def _identity(self):
        return {**_identity(self.workspace), "knowledge_format_version": FORMAT_VERSION}

    @property
    def resident_nbytes(self):
        with self._condition:
            return self._ready.resident_nbytes if self._ready is not None else _resident_size((self._retained, self._retained_catalog))

    def _pointer(self):
        try:
            pointer = json.loads((self.root / "ready.json").read_text(encoding="utf-8"))
            for key in VECTORS:
                value = pointer.get(key)
                if value is not None and (not isinstance(value, str) or Path(value).name != value):
                    return None
            return pointer
        except (OSError, ValueError, TypeError):
            return None

    def _write_pointer(self, pointer):
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.root / (".ready-" + uuid.uuid4().hex + ".json")
        temporary.write_text(json.dumps(pointer, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(temporary, self.root / "ready.json")

    def _load_ready(self, identity):
        with _disk_guard(self.root):
            return self._load_ready_locked(identity)

    def _load_ready_locked(self, identity):
        from .persisted_generation import read_generations
        pointer = self._pointer()
        epochs = read_generations(self.workspace.directory)
        if pointer:
            pointer = dict(pointer)
            recorded = pointer.get("source_generations", {})
            for name in VECTORS:
                if recorded.get(name) != epochs.get(name):
                    pointer[name] = None
        generation = tuple(pointer.get(name) for name in VECTORS) if pointer and pointer.get("identity") == identity else None
        if generation != self._pointer_generation:
            self._pointer_generation, self._attempted = generation, None
        if self._ready is not None:
            if self._ready.identity == identity and tuple(self._ready.generations.values()) == generation:
                return self._ready
            self._retain_ready()
            self._ready.close()
            self._ready = None
        if not generation:
            return None
        try:
            self._ready = self._new_index(pointer)
        except (OSError, ValueError, sqlite3.Error):
            log.warning("cannot open knowledge sidecar workspace=%s", identity["workspace_id"])
            return None
        return self._ready

    def get_ready(self):
        """Open an existing generation without exporting unrelated vectors."""
        with self._condition:
            if self._closed:
                return None
            try:
                identity = self._identity()
            except (OSError, ValueError):
                return None
            return self._load_ready(identity)

    def get_or_start(self):
        with self._condition:
            if self._closed:
                return None
            try:
                identity = self._identity()
            except (OSError, ValueError):
                return None
            ready = self._load_ready(identity)
            if ready is not None and ready.complete:
                return ready
            from .persisted_generation import generation_token
            attempt = (identity, self._revision, generation_token(self.workspace.directory, VECTORS))
            if not self._building and self._attempted != attempt:
                self._attempted, self._building = attempt, True
                self._thread = threading.Thread(target=self._background, args=(identity, self._revision),
                                                name=f"knowledge-sidecar-{self.workspace.id}", daemon=True)
                self._thread.start()
            return ready

    def _build(self, identity, revision):
        # Export serialization is separate from the short pointer/handle lock;
        # readers can open the partial generation or fall back while exporting.
        leases = []
        with _disk_guard(self.root, ".exports.lock"):
            try:
                return self._build_locked(identity, revision, leases)
            finally:
                with _disk_guard(self.root):
                    for lease in leases:
                        lease.release()
                        Path(lease.lock_file).unlink(missing_ok=True)
                _collect_generations(self.root)

    def _build_locked(self, identity, revision, leases):
        from .persisted_generation import read_generations
        def check():
            with self._condition:
                if self._closed or revision != self._revision:
                    raise SidecarUnavailable("workspace closed or changed during knowledge export")
        check()
        self.root.mkdir(parents=True, exist_ok=True)
        epochs = read_generations(self.workspace.directory)
        pointer = {"identity": identity, "source_generations": {name: epochs.get(name) for name in VECTORS}}
        def claim(generation):
            lease = claim_generation(self.root, generation)
            leases.append(lease)
        with _disk_guard(self.root):
            old = self._pointer()
            for name in VECTORS:
                existing = old.get(name) if old and old.get("identity") == identity and old.get("source_generations", {}).get(name) == epochs.get(name) else None
                if existing:
                    claim(existing)
        for name in VECTORS:
            existing = old.get(name) if old and old.get("identity") == identity and old.get("source_generations", {}).get(name) == epochs.get(name) else None
            if existing:
                pointer[name] = existing
                continue
            generation = name + "-" + uuid.uuid4().hex
            temporary = self.root / (".building-" + generation)
            with _disk_guard(self.root):
                temporary.mkdir()
                claim(temporary.name)
            try:
                _build_entity(self.workspace, name, temporary, int(identity["dimension"]), check)
                check()
                with _disk_guard(self.root):
                    os.replace(temporary, self.root / generation)
                    claim(generation)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
            pointer[name] = generation
        with self._condition, _disk_guard(self.root):
            check()
            if self._identity() != identity:
                raise SidecarUnavailable("workspace identity changed during knowledge export")
            current = read_generations(self.workspace.directory)
            if any(current.get(name) != epochs.get(name) for name in VECTORS):
                raise SidecarUnavailable("knowledge source changed during export")
            self._write_pointer(pointer)
            if self._ready is not None:
                self._retain_ready()
                self._ready.close()
            self._ready = self._new_index(pointer)
            return self._ready

    def _background(self, identity, revision):
        with self._condition:
            self._builder_ident = threading.get_ident()
        try:
            self._build(identity, revision)
        except Exception as exc:
            log.warning("knowledge sidecar unavailable workspace=%s error=%s", self.workspace.id, type(exc).__name__)
        finally:
            with self._condition:
                self._building, self._builder_ident = False, None
                self._condition.notify_all()

    def build_now(self):
        with self._condition:
            self._condition.wait_for(lambda: not self._building or self._closed)
            if self._closed:
                raise SidecarUnavailable("knowledge sidecar manager is closed")
            identity = self._identity()
            ready = self._load_ready(identity)
            if ready is not None and ready.complete:
                return ready
            self._building, self._builder_ident = True, threading.get_ident()
            revision = self._revision
        try:
            return self._build(identity, revision)
        finally:
            with self._condition:
                self._building, self._builder_ident = False, None
                self._condition.notify_all()

    def invalidate(self, entity):
        name = _name(entity)
        if name not in VECTORS and name not in {"tables", "columns"}:
            return
        with self._condition, _disk_guard(self.root):
            if name not in VECTORS:
                if self._ready is not None:
                    with self._ready._lock:
                        self._ready._catalog_generation, self._ready._catalog = None, {}
                return
            self._revision += 1
            if self._ready is not None:
                self._retain_ready(changed=name)
                self._ready.close()
                self._ready = None
            self._retained.pop(name, None)
            pointer = self._pointer()
            if pointer:
                pointer[name] = None
                self._write_pointer(pointer)
            _collect_generations(self.root)
            self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            self._revision += 1
            if self._ready is not None:
                self._ready.close()
                self._ready = None
            self._retained.clear()
            self._retained_catalog = None
            owns_build = self._builder_ident == threading.get_ident()
            background = self._thread
            self._condition.notify_all()
        if owns_build:
            return
        with self._condition:
            self._condition.wait_for(lambda: not self._building)
        if background is not None and background is not threading.current_thread():
            background.join()
        _collect_generations(self.root)
