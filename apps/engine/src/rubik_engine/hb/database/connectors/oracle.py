"""Oracle：TCP / TCPS 服务名连接；缺省 TCPS，TLS 始终校验服务器身份；超时靠 call_timeout。"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import sqlalchemy as sa

from ..config import DatabaseOpenError, bracket_host, port_of, text
from ..guard import attach_call_timeout, install_guard
from .base import BaseConnector, LoadProbe, OpenContext, Prepared

__all__ = ["CONNECTOR"]


class OracleConnector(BaseConnector):
    kind = "oracle"
    source_info_sql = "SELECT banner FROM v$version WHERE ROWNUM = 1"
    source_product = "Oracle"
    build_comment = True
    error_codes = {"auth": r"ORA-01017", "permission": r"ORA-01031", "network": r"ORA-12541|ORA-12170|ORA-12514"}

    def hb_config(self, ctx: OpenContext, p: Prepared) -> dict[str, Any]:
        c = ctx.connection
        protocol = c.get("protocol", "tcps")
        if protocol not in ("tcp", "tcps"):
            raise DatabaseOpenError("Oracle protocol 必须为 tcp 或 tcps")
        host = text(c, "host", required=True) or ""
        service = text(c, "service_name", required=True) or ""
        if any(ch in service for ch in "()=/@") or service.upper().startswith("(DESCRIPTION"):
            raise DatabaseOpenError("Oracle 只接受 service_name，不接受 SID、TNS 别名或描述符")
        config: dict[str, Any] = {
            "provider": "oracle",
            "autocreate": False,
            "dsn": f"{protocol}://{bracket_host(host)}:{port_of(ctx.kd, c)}/{quote(service, safe='._-$')}",
            # python-oracledb 不按通用真值判断，"1" 会变成 False；保留驱动认识的拼法。
            "params": {"ssl_server_dn_match": "true"} if protocol == "tcps" else {},
            "args": {"connect_args": {"tcp_connect_timeout": ctx.timeout_s}},
        }
        for key in ("username", "password"):
            value = text(c, key, required=False)
            if value is not None:
                config[key] = value
        return config

    def tag_build(self, config: dict[str, Any]) -> None:
        # python-oracledb validates program at ConnectParams creation;
        # spaces are illegal (DPY-3029), unlike the SQL comment tag.
        config["args"]["connect_args"]["program"] = "rubiksql-build"

    def install_guard(self, engine: Any, timeout_s: float, p: Prepared) -> Any:
        return install_guard(engine, timeout_s, attach_call_timeout)

    def list_relations(self, inspector: Any, schema: str, rules: list[Any]) -> tuple[list[str], list[str]]:
        tables, views = super().list_relations(inspector, schema, rules)
        views.extend(inspector.get_materialized_view_names(schema=schema))
        # Local catalog only. Resolve and read a synonym after its name matches the allowlist.
        dialect = inspector.dialect
        with inspector.bind.connect() as connection:
            synonyms = connection.scalars(
                sa.text("SELECT SYNONYM_NAME FROM SYS.ALL_SYNONYMS WHERE OWNER = :owner"),
                {"owner": dialect.denormalize_schema_name(schema)},
            )
            tables.extend(dialect.normalize_name(name) for name in synonyms)
        return list(dict.fromkeys(tables)), list(dict.fromkeys(views))

    def load_probe(self) -> LoadProbe:
        return LoadProbe(sql="SELECT 1 FROM DUAL", call_timeout=True)

    def change_signals(self, reader: Any, name: str, schema: str | None) -> None:
        owner = reader.table_info.schema or reader.connection.get("username")
        reader.record("table_metadata", """SELECT t.NUM_ROWS AS num_rows, t.LAST_ANALYZED AS last_analyzed,
            o.LAST_DDL_TIME AS last_ddl_time, o.OBJECT_ID AS object_id, o.CREATED AS created
            FROM ALL_TABLES t LEFT JOIN ALL_OBJECTS o
            ON o.OWNER=t.OWNER AND o.OBJECT_NAME=t.TABLE_NAME AND o.OBJECT_TYPE='TABLE'
            WHERE t.OWNER=:schema AND t.TABLE_NAME=:name""", {"schema": owner, "name": name},
                      ("num_rows", "last_analyzed", "last_ddl_time", "object_id", "created"))
        reader.record("table_modifications", """SELECT SUM(INSERTS) AS inserts, SUM(UPDATES) AS updates,
            SUM(DELETES) AS deletes, MAX(TIMESTAMP) AS modification_time FROM ALL_TAB_MODIFICATIONS
            WHERE TABLE_OWNER=:schema AND TABLE_NAME=:name""", {"schema": owner, "name": name},
                      ("inserts", "updates", "deletes", "modification_time"))

CONNECTOR = OracleConnector()
