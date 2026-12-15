"""ClickHouse：clickhouse-connect 的 HTTP(S) 接口（不是 9000 原生协议）。

只读与超时都是请求级设置，随每条查询下发：``readonly=2`` 拒绝一切写与 DDL、但仍允许本连接调整查询设置，
``max_execution_time`` 让服务端到点中止。账号本身已是 ``readonly=1`` 时这两项改不动，驱动按
``invalid_setting_action=drop`` 丢掉它们（服务端照样只读），超时只剩客户端的 ``send_receive_timeout``。
不开会话：ClickHouse Cloud 前面有负载均衡，同一会话的请求可能落到别的副本。驱动不支持只校验 CA，校验只有两档。
"""

from __future__ import annotations

import math
from typing import Any

from ..config import bracket_host, port_of, text
from ..net.tls import TlsOptions
from .base import BaseConnector, LoadProbe, OpenContext, Prepared

__all__ = ["CONNECTOR"]


class ClickHouseConnector(BaseConnector):
    kind = "clickhouse"
    source_info_sql = "SELECT version()"
    source_product = "ClickHouse"
    build_comment = True

    def prepare(self, ctx: OpenContext) -> Prepared:
        p = super().prepare(ctx)
        p.tls = TlsOptions.from_connection(ctx.kd, ctx.connection, source_key=ctx.source_key)
        return p

    def hb_config(self, ctx: OpenContext, p: Prepared) -> dict[str, Any]:
        from clickhouse_connect import common

        common.set_setting("invalid_setting_action", "drop")
        c = ctx.connection
        tls = p.tls or TlsOptions(enabled=False)
        budget = max(1, math.ceil(ctx.timeout_s))
        connect_args: dict[str, Any] = {
            "secure": tls.enabled,
            "connect_timeout": min(budget, 15),
            # 服务端先到点（max_execution_time）报 159，再留 5 秒给结果与错误回传；服务端改不了超时时这是唯一的上限
            "send_receive_timeout": budget + 5,
            "autogenerate_session_id": False,
            "client_name": "RubikSQL",
            "readonly": 2,
            "max_execution_time": budget,
        }
        if tls.enabled:
            connect_args["verify"] = tls.verify != "off"
            if tls.ca_file:
                connect_args["ca_cert"] = tls.ca_file
        return {
            "provider": "clickhouse",
            "autocreate": False,
            "host": bracket_host(text(c, "host", required=True) or ""),
            "port": port_of(ctx.kd, c),
            "database": text(c, "database", required=True),
            "username": text(c, "username", required=True),
            "password": str(c.get("password") or ""),
            "args": {"connect_args": connect_args},
        }

    def tag_build(self, config: dict[str, Any]) -> None:
        config["args"]["connect_args"]["client_name"] = "RubikSQL build"


    def load_probe(self) -> LoadProbe:
        return LoadProbe()

    def is_internal_relation(self, name: str) -> bool:
        """Recognize materialized-view storage names without hiding catalog entries."""
        return name.startswith((".inner_id.", ".inner."))

    def change_signals(self, reader: Any, name: str, schema: str | None) -> None:
        reader.record("table_metadata", """SELECT metadata_modification_time, total_rows, total_bytes, uuid, engine
            FROM system.tables WHERE database=:schema AND name=:name""",
                      {"schema": schema, "name": name}, ("metadata_modification_time", "total_rows", "total_bytes", "uuid", "engine"))

CONNECTOR = ClickHouseConnector()
