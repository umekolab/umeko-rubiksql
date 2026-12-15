"""PostgreSQL 与 MySQL：HB 的 SQLAlchemy 路由字段 + 连接参数里的语句超时与只读。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from ..config import port_of, text
from .base import BaseConnector, LoadProbe, OpenContext, Prepared

__all__ = ["MYSQL", "POSTGRESQL"]


class _SqlFamily(BaseConnector):
    build_comment = True
    provider = ""

    def _connect_args(self, connect_timeout: int, timeout_ms: int) -> dict[str, Any]:
        raise NotImplementedError

    def hb_config(self, ctx: OpenContext, p: Prepared) -> dict[str, Any]:
        c = ctx.connection
        config: dict[str, Any] = {
            "provider": self.provider,
            "autocreate": False,
            "host": text(c, "host", required=True) or "",
            "port": port_of(ctx.kd, c),
            "database": text(c, "database", required=True),
            "args": {"connect_args": self._connect_args(max(1, math.ceil(ctx.timeout_s)), max(1, math.ceil(ctx.timeout_s * 1000)))},
        }
        for key in ("username", "password"):
            value = text(c, key, required=False)
            if value is not None:
                config[key] = value
        return config


class PostgresConnector(_SqlFamily):
    kind = "postgresql"
    source_info_sql = "SELECT version()"

    def parse_source_info(self, row: Sequence[Any]) -> dict[str, Any]:
        version = str(row[0])[:1000]
        return {"product": version.split()[0], "version": version}
    provider = "postgres"  # HB 里叫 postgres；postgresql 只是别名
    error_codes = {"auth": r"28P01", "permission": r"42501", "database": r"\b3D000\b",
                   "timeout": r"statement_timeout|canceling statement due to"}

    def _connect_args(self, connect_timeout: int, timeout_ms: int) -> dict[str, Any]:
        return {"connect_timeout": connect_timeout, "options": f"-c statement_timeout={timeout_ms} -c default_transaction_read_only=on"}

    def tag_build(self, config: dict[str, Any]) -> None:
        config["args"]["connect_args"]["options"] += " -c application_name=rubiksql-build"

    def load_probe(self) -> LoadProbe:
        return LoadProbe()

    def list_relations(self, inspector: Any, schema: str, rules: list[Any]) -> tuple[list[str], list[str]]:
        """PostgreSQL separately enumerates foreign tables and materialized views."""
        tables, views = super().list_relations(inspector, schema, rules)
        tables.extend(inspector.get_foreign_table_names(schema=schema))
        views.extend(inspector.get_materialized_view_names(schema=schema))
        return list(dict.fromkeys(tables)), list(dict.fromkeys(views))

    def change_signals(self, reader: Any, name: str, schema: str | None) -> None:
        reader.record("table_counters", """SELECT s.n_tup_ins, s.n_tup_upd, s.n_tup_del, s.n_live_tup,
            s.last_vacuum, s.last_autovacuum, s.last_analyze, s.last_autoanalyze,
            d.stats_reset, c.oid AS object_id, c.relfilenode FROM pg_catalog.pg_stat_all_tables s
            JOIN pg_catalog.pg_class c ON c.oid=s.relid
            LEFT JOIN pg_catalog.pg_stat_database d ON d.datname=current_database()
            WHERE s.schemaname=:schema AND s.relname=:name""",
                      {"schema": schema or "public", "name": name},
                      ("n_tup_ins", "n_tup_upd", "n_tup_del", "n_live_tup", "last_vacuum", "last_autovacuum",
                       "last_analyze", "last_autoanalyze", "stats_reset", "object_id", "relfilenode"))


class MysqlConnector(_SqlFamily):
    kind = "mysql"
    source_info_sql = "SELECT VERSION(), @@version_comment, @@GLOBAL.sql_mode, @@SESSION.sql_mode, @@lower_case_table_names"

    def parse_source_info(self, row: Sequence[Any]) -> dict[str, Any]:
        """兼容 MySQL 协议的服务端（MariaDB、TiDB、OceanBase…）按版本与注释认出产品；SQL mode 只是观测。"""
        version = str(row[0])[:1000]
        detail = str(row[1] or "")[:1000]
        native = (version + " " + detail).casefold()
        product = next((name for name in ("MariaDB", "TiDB", "OceanBase", "StarRocks", "Doris", "MySQL")
                        if name.casefold() in native), "MySQL-compatible")
        modes = {key: None if value is None else [mode.strip() for mode in str(value).split(",") if mode.strip()]
                 for key, value in (("server", row[2]), ("session", row[3]))}
        setting = row[4] if len(row) > 4 else None
        setting = int(setting) if str(setting) in {"0", "1", "2"} else None
        return {"product": product, "version": version, "product_detail": detail, "sql_modes": modes,
                "lower_case_table_names": setting}
    provider = "mysql"
    error_codes = {"database": r"\b1049\b", "timeout": r"max_execution_time"}

    def _connect_args(self, connect_timeout: int, timeout_ms: int) -> dict[str, Any]:
        return {"connect_timeout": connect_timeout, "read_timeout": connect_timeout,
                # Request the unsigned 64-bit maximum; MySQL-family servers
                # clamp it to their platform/version's supported maximum.
                "init_command": "SET SESSION group_concat_max_len=18446744073709551615"}

    def install_guard(self, engine: Any, timeout_s: float, p: Prepared) -> None:
        from sqlalchemy import event

        def timeout(connection, _record):
            with connection.cursor() as cursor:
                try:
                    cursor.execute(f"SET SESSION MAX_EXECUTION_TIME={max(1, math.ceil(timeout_s * 1000))}")
                except Exception as exc:
                    if not exc.args or exc.args[0] != 1193:
                        raise
                    # MariaDB uses seconds and a different session variable.
                    cursor.execute(f"SET SESSION max_statement_time={float(timeout_s)}")

        event.listen(engine, "connect", timeout)

    def tag_build(self, config: dict[str, Any]) -> None:
        config["args"]["connect_args"]["init_command"] += " /* RubikSQL build */"

    def load_probe(self) -> LoadProbe:
        # 构建期另看服务端在跑的语句数（扣掉本构建自己的在途语句）
        return LoadProbe(threads_sql="SHOW GLOBAL STATUS LIKE 'Threads_running'", connection_ceiling=True)

    def introspect_schema(self, engine, spec, **kwargs):
        """Read this database's structure in durable catalog pages."""
        from ....sources.mysql_metadata import introspect_mysql

        return introspect_mysql(engine, spec, **kwargs)

    def change_signals(self, reader: Any, name: str, schema: str | None) -> None:
        reader.record("table_metadata", """SELECT UPDATE_TIME AS update_time, CREATE_TIME AS create_time,
            TABLE_ROWS AS table_rows, DATA_LENGTH AS data_length, INDEX_LENGTH AS index_length, ENGINE AS engine
            FROM information_schema.tables WHERE TABLE_SCHEMA=:schema AND TABLE_NAME=:name""",
                      {"schema": schema, "name": name},
                      ("update_time", "create_time", "table_rows", "data_length", "index_length", "engine"))


POSTGRESQL = PostgresConnector()
MYSQL = MysqlConnector()
