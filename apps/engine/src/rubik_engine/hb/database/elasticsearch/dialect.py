"""SQLAlchemy 只读方言：``elasticsearch+rubiksql``（双引号，xpack）与 ``elasticsearch+rubiksqlbt``（反引号，opendistro / nlpcn）。

两者的方言名都是 ``elasticsearch``（知识核心的 ``DialectTraits`` 按它挂），只是引号不同；``connect()`` 只认
``connect_args.rubik_ref``。反射走 ``mapping``：schema 只有伪 schema ``es``，表是索引 / 模式，视图是别名与数据流。

编译上的三处改写，都是为了让核心经 SQLAlchemy 拼出的画像语句在 ES 上能跑：

- ``COUNT(CASE WHEN x IS NOT NULL THEN 1 END)`` → ``COUNT(x)``（nlpcn 不支持 CASE；xpack 两种都对，后者更省）；
- ``substr`` → ``SUBSTRING``（ES SQL 没有 SUBSTR）；
- 反引号方言（nlpcn 只认别名）下，``ORDER BY`` 里与 SELECT 某个带别名的聚合相同的表达式改写成那个别名。
"""

from __future__ import annotations

import functools
from typing import Any

import sqlalchemy as sa
from sqlalchemy.engine import default
from sqlalchemy.sql import compiler, elements, operators

from . import dbapi
from .errors import EsError
from .mapping import explain_no_fields, list_relations, read_document_count, read_table
from .runtime import PSEUDO_SCHEMA

__all__ = ["EsBacktickDialect", "EsDialect"]


class _Preparer(compiler.IdentifierPreparer):
    def __init__(self, dialect: Any, **kw: Any) -> None:
        super().__init__(dialect, initial_quote='"', escape_quote='"', **kw)
        # 参数由驱动按 %(name)s 渲染，字面量里的 % 不必加倍
        self._double_percents = False


class _BacktickPreparer(compiler.IdentifierPreparer):
    def __init__(self, dialect: Any, **kw: Any) -> None:
        super().__init__(dialect, initial_quote="`", escape_quote="`", **kw)
        self._double_percents = False


def _not_null_case(arg: Any) -> Any | None:
    """``CASE WHEN x IS NOT NULL THEN 1 END`` 里的 x；不是这个形状返回 None。"""
    if not isinstance(arg, elements.Case) or arg.else_ is not None or len(arg.whens) != 1:
        return None
    condition, result = arg.whens[0]
    while isinstance(condition, elements.Grouping):
        condition = condition.element
    if not isinstance(condition, elements.BinaryExpression) or condition.operator is not operators.is_not:
        return None
    if not isinstance(condition.right, elements.Null):
        return None
    value = getattr(result, "value", None)
    if value != 1:
        return None
    return condition.left


class EsCompiler(compiler.SQLCompiler):
    def visit_count_func(self, fn: Any, **kw: Any) -> str:
        clauses = list(fn.clauses)
        if len(clauses) == 1 and (column := _not_null_case(clauses[0])) is not None:
            return f"COUNT({self.process(column, **kw)})"
        return "COUNT" + self.function_argspec(fn, **kw)

    def visit_substr_func(self, fn: Any, **kw: Any) -> str:
        return "SUBSTRING" + self.function_argspec(fn, **kw)

    def order_by_clause(self, select: Any, **kw: Any) -> str:
        if not self.dialect.order_by_alias:
            return super().order_by_clause(select, **kw)
        labels: dict[str, str] = {}
        for column in select.selected_columns:
            if isinstance(column, elements.Label) and isinstance(column.element, sa.sql.functions.FunctionElement):
                labels[str(column.element.compile(dialect=self.dialect))] = column.name
        if not labels:
            return super().order_by_clause(select, **kw)
        parts: list[str] = []
        for clause in select._order_by_clauses:
            element, modifier = clause, ""
            if isinstance(clause, elements.UnaryExpression) and clause.modifier in (operators.desc_op, operators.asc_op):
                element = clause.element
                modifier = " DESC" if clause.modifier is operators.desc_op else " ASC"
            if isinstance(element, sa.sql.functions.FunctionElement):
                name = labels.get(str(element.compile(dialect=self.dialect)))
                if name is not None:
                    parts.append(self.preparer.quote(name) + modifier)
                    continue
            parts.append(self.process(clause, **kw))
        return " ORDER BY " + ", ".join(parts) if parts else ""


def _reflection_cache(fn: Any) -> Any:
    """按 info_cache 缓存一次反射的结果，键 = 函数名 + 位置参数 + 其余关键字参数。

    与 sqlalchemy.engine.reflection.cache 同义；不用它是因为它只接受纯 Python 函数，
    发布版把本模块编译成扩展后方法是 cyfunction，导入即报 "not a decoratable function"。
    """
    @functools.wraps(fn)
    def wrapper(self: Any, connection: Any, *args: Any, **kw: Any) -> Any:
        info_cache = kw.get("info_cache")
        if info_cache is None:
            return fn(self, connection, *args, **kw)
        key = (fn.__name__, args, tuple((k, v) for k, v in kw.items() if k not in ("info_cache", "unreflectable")))
        found = info_cache.get(key)
        if found is None:
            found = fn(self, connection, *args, **kw)
            info_cache[key] = found
        return found
    return wrapper


def _driver_connection(connection: Any) -> dbapi.Connection:
    raw = connection.connection
    driver = getattr(raw, "driver_connection", None) or getattr(raw, "dbapi_connection", None) or raw
    if not isinstance(driver, dbapi.Connection):
        raise dbapi.InterfaceError("不是 Elasticsearch 连接")
    return driver


class EsDialect(default.DefaultDialect):
    name = "elasticsearch"
    driver = "rubiksql"
    preparer = _Preparer
    statement_compiler = EsCompiler
    paramstyle = "pyformat"
    default_paramstyle = "pyformat"
    supports_statement_cache = True
    supports_native_boolean = True
    supports_native_decimal = False
    supports_alter = False
    supports_sequences = False
    supports_comments = True
    inline_comments = False
    postfetch_lastrowid = False
    supports_default_values = False
    supports_empty_insert = False
    supports_multivalues_insert = False
    requires_name_normalize = False
    default_schema_name = PSEUDO_SCHEMA
    #: nlpcn 只认别名排序（反引号方言打开）
    order_by_alias = False

    @classmethod
    def import_dbapi(cls) -> Any:
        return dbapi

    @classmethod
    def dbapi(cls) -> Any:  # SQLAlchemy 1.x 兼容入口
        return dbapi

    def create_connect_args(self, url: Any) -> tuple[list[Any], dict[str, Any]]:
        return [], {}

    def connect(self, *cargs: Any, **cparams: Any) -> dbapi.Connection:
        ref = cparams.get("rubik_ref")
        if not ref:
            raise dbapi.InterfaceError("Elasticsearch 方言需要 rubik_ref")
        return dbapi.connect(rubik_ref=str(ref))

    def _get_default_schema_name(self, connection: Any) -> str:
        return PSEUDO_SCHEMA

    def _get_server_version_info(self, connection: Any) -> tuple[int, ...] | None:
        version = str(_driver_connection(connection).runtime.server.get("version") or "")
        parts = tuple(int(p) for p in version.split(".") if p.isdigit())
        return parts or None

    def get_isolation_level(self, dbapi_connection: Any) -> str:
        return "AUTOCOMMIT"

    def get_isolation_level_values(self, dbapi_connection: Any) -> list[str]:
        return ["AUTOCOMMIT"]

    def set_isolation_level(self, dbapi_connection: Any, level: str) -> None:
        return None

    def do_rollback(self, dbapi_connection: Any) -> None:
        return None

    def do_commit(self, dbapi_connection: Any) -> None:
        return None

    def do_begin(self, dbapi_connection: Any) -> None:
        return None

    def do_ping(self, dbapi_connection: Any) -> bool:
        return not getattr(dbapi_connection, "closed", False) and not getattr(dbapi_connection, "broken", False)

    def is_disconnect(self, e: Any, connection: Any, cursor: Any) -> bool:
        if connection is not None and getattr(connection, "broken", False):
            return True
        return isinstance(e, dbapi.OperationalError) and str(e).startswith("连不上 Elasticsearch")

    # ---- 反射 ----

    @_reflection_cache
    def _read_relations(self, connection: Any, rules: tuple[tuple[str, bool], ...], **kw: Any) -> Any:
        return list_relations(_driver_connection(connection).client, rules)

    def _relations(self, connection: Any, rules: Any, info_cache: Any = None) -> Any:
        key = tuple((str(p), bool(lit)) for p, lit in (rules or (("*", False),)))
        return self._read_relations(connection, key, info_cache=info_cache)

    def _check_schema(self, schema: str | None) -> None:
        if schema not in (None, PSEUDO_SCHEMA):
            raise sa.exc.NoSuchTableError(f"Elasticsearch 只有 schema {PSEUDO_SCHEMA}")

    def get_schema_names(self, connection: Any, **kw: Any) -> list[str]:
        return [PSEUDO_SCHEMA]

    def get_table_names(self, connection: Any, schema: str | None = None, es_rules: Any = None, **kw: Any) -> list[str]:
        self._check_schema(schema)
        return list(self._relations(connection, es_rules, kw.get("info_cache")).tables)

    def get_view_names(self, connection: Any, schema: str | None = None, es_rules: Any = None, **kw: Any) -> list[str]:
        self._check_schema(schema)
        return list(self._relations(connection, es_rules, kw.get("info_cache")).views)

    def has_table(self, connection: Any, table_name: str, schema: str | None = None, **kw: Any) -> bool:
        self._check_schema(schema)
        found = self._relations(connection, ((table_name, "*" in table_name),))
        return table_name in found.tables or table_name in found.views

    @_reflection_cache
    def _read_shape(self, connection: Any, table_name: str, *, for_build: bool = False, **kw: Any) -> Any:
        driver = _driver_connection(connection)
        shape = read_table(driver.client, table_name, flavor=driver.runtime.flavor_name, for_build=for_build)
        if for_build and shape.visibility_unverified and (progress := getattr(driver.runtime, "build_progress", None)):
            progress({"event": "field_visibility_unverified", "index": table_name,
                      "message": f"Elasticsearch 索引 {table_name}。{shape.visibility_unverified}。已列出本次确认可读的字段。"})
        return shape

    def _shape(self, connection: Any, table_name: str, kw: dict[str, Any]) -> Any:
        return self._read_shape(connection, table_name, for_build=bool(kw.get("es_check_read")),
                                info_cache=kw.get("info_cache"))

    def get_columns(self, connection: Any, table_name: str, schema: str | None = None, **kw: Any) -> list[dict[str, Any]]:
        self._check_schema(schema)
        shape = self._shape(connection, table_name, kw)
        driver = _driver_connection(connection)
        if not shape.columns:
            raise explain_no_fields(driver.client, table_name, shape)
        if kw.get("es_check_read"):
            try:
                read_document_count(driver.client, table_name, flavor=driver.runtime.flavor_name)
            except EsError as error:
                if shape.columns_source in (None, "field_caps") or error.status not in (401, 403):
                    raise
        return [dict(column) for column in shape.columns]

    def get_table_comment(self, connection: Any, table_name: str, schema: str | None = None, **kw: Any) -> dict[str, Any]:
        self._check_schema(schema)
        return {"text": self._shape(connection, table_name, kw).comment}

    def get_pk_constraint(self, connection: Any, table_name: str, schema: str | None = None, **kw: Any) -> dict[str, Any]:
        return {"constrained_columns": [], "name": None}

    def get_foreign_keys(self, connection: Any, table_name: str, schema: str | None = None, **kw: Any) -> list[Any]:
        return []

    def get_indexes(self, connection: Any, table_name: str, schema: str | None = None, **kw: Any) -> list[Any]:
        return []

    def get_unique_constraints(self, connection: Any, table_name: str, schema: str | None = None, **kw: Any) -> list[Any]:
        return []

    def get_check_constraints(self, connection: Any, table_name: str, schema: str | None = None, **kw: Any) -> list[Any]:
        return []


class EsBacktickDialect(EsDialect):
    driver = "rubiksqlbt"
    supports_statement_cache = True
    preparer = _BacktickPreparer
    order_by_alias = True
