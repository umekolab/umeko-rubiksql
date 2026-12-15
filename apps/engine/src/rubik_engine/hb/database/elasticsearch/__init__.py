"""Elasticsearch 适配器：只走 HTTP(S) 的 SQL REST 接口，自写只读 DB-API 与 SQLAlchemy 方言。

``ensure_registered()`` 幂等地注册三样东西：sqlglot 方言（``sources.sql_dialects``，import 即注册）、SQLAlchemy 方言
``elasticsearch.rubiksql`` / ``elasticsearch.rubiksqlbt``、HB 的非内置方言规格 ``elasticsearch``（会落盘到
hb-home，规格变了要 ``replace=True``，所以一律带上），以及知识核心的 ``DialectTraits``（``hb/core_traits``）。
"""

from __future__ import annotations

import threading

__all__ = ["ensure_registered"]

_LOCK = threading.Lock()
_DONE = False


def ensure_registered() -> None:
    global _DONE
    with _LOCK:
        if _DONE:
            return
        import sqlalchemy as sa
        from sqlalchemy.dialects import registry

        from ....sources import sql_dialects  # noqa: F401 —— 先注册 sqlglot 方言，HB 规格引用它的名字

        for driver, cls in (("rubiksql", "EsDialect"), ("rubiksqlbt", "EsBacktickDialect")):
            name = f"elasticsearch.{driver}"
            try:
                loaded = registry.load(name)
            except sa.exc.NoSuchModuleError:
                registry.register(name, f"{__name__}.dialect", cls)
                continue
            if loaded.__name__ != cls:
                raise RuntimeError(f"SQLAlchemy 的 {name} 驱动名已被其他扩展占用")
        from ...context import ensure_context

        ensure_context()
        from heavenbase.database.dialect import DatabaseDialectSpec, database_dialects

        database_dialects.register(
            DatabaseDialectSpec("elasticsearch", sqlglot_dialect=sql_dialects.ES_ANY_QUOTE, identifier_quote_style="double",
                                scope_style="database", requires_host=True),
            replace=True,
        )
        from ...core_traits import install

        install()
        _DONE = True
