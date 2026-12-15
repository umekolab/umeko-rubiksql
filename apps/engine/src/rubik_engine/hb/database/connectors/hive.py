"""Hive：协议实现在 ``hb/database/hive/``（Thrift、SASL、HttpTransport、ZK 发现、游标、方言）；这里只做装配。

``HiveRuntime`` 登记进 ``refs.RUNTIMES``，HB 配置里只有 ``rubik_ref``；连接自己分步记录（发现 → … → 数据库）。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ..config import port_of, text
from ..guard import attach_bounded_transport, install_guard
from ..net.tls import TlsOptions
from ..refs import RUNTIMES
from .base import BaseConnector, LoadProbe, OpenContext, Prepared, ProbeResult

if TYPE_CHECKING:
    from ..handle import DatabaseHandle
    from ..query_pool import QueryLease

__all__ = ["CONNECTOR"]


def _hive_like(rules: list[Any]) -> list[str] | None:
    """这个库的白名单只含 ``*`` 通配或精确名时下推为 SHOW TABLES LIKE；含 ``?`` 则列全表。"""
    patterns: list[str] = []
    for rule in rules:
        pattern = str(rule.pattern or "")
        if not pattern or "?" in pattern:
            return None
        patterns.append(pattern.casefold())
    return patterns or None


#: SHOW TBLPROPERTIES 里当作变化信号的键
_SIGNAL_PROPERTIES = frozenset({"transient_lastddltime", "numrows", "totalsize", "numfiles", "rawdatasize", "column_stats_accurate",
                                "transactional", "transactional_properties", "storage_handler", "inputformat", "outputformat",
                                "serialization.lib", "bucketing_version"})


def _probe_connection(connection: Mapping[str, Any], timeout_s: float) -> dict[str, Any]:
    """探测连接：查询与建连都以探测上限为准；取数走 fetch task，不起作业。"""
    config = dict(connection)
    config["query_timeout_s"] = timeout_s
    config["connect_timeout_s"] = timeout_s
    config["session_conf"] = dict(config.get("session_conf") or {}) | {"hive.fetch.task.conversion": "more"}
    return config


class HiveConnector(BaseConnector):
    kind = "hive"
    source_info_sql = "SELECT version()"
    source_product = "Hive"
    error_names = frozenset({"TTransportException", "HiveServer2Error"})

    def prepare(self, ctx: OpenContext) -> Prepared:
        from ..hive import HiveRuntime, ensure_dialect_registered

        p = super().prepare(ctx)
        connection = dict(ctx.connection)
        if ctx.build:
            # 构建会话用 hive.query.name 标记：HiveServer2 的解析器不认 SET 与老版本 EXPLAIN / SHOW 前面的注释
            connection["session_conf"] = dict(connection.get("session_conf") or {}) | {"hive.query.name": "RubikSQL build"}
        timeout_s = ctx.timeout_s
        if connection.get("query_timeout_s") not in (None, ""):
            timeout_s = float(int(connection["query_timeout_s"]))
        p.tls = TlsOptions.from_connection(ctx.kd, connection, source_key=ctx.source_key)
        ensure_dialect_registered()
        p.runtime = HiveRuntime(connection=connection, timeout_s=timeout_s, source_key=ctx.source_key, tls_options=p.tls, recorder=ctx.steps)
        p.runtime_ref = RUNTIMES.register(p.runtime)
        p.timeout_s = timeout_s
        return p

    def hb_config(self, ctx: OpenContext, p: Prepared) -> dict[str, Any]:
        """HB 只拿到方言覆盖与占位 host / port；真正的连接参数在运行时注册表里。"""
        from heavenbase.database.config import DBEngine

        c = ctx.connection
        database = text(c, "database", required=True) or "default"
        if str(c.get("endpoint") or "direct") == "zookeeper":
            first = str(c.get("zk_quorum") or "zk").replace("\n", ",").split(",")[0].strip()
            host, _, port_text = first.rpartition(":")
            host, port = (host or first).strip("[]"), int(port_text) if port_text.isdigit() else 2181
        else:
            host, port = text(c, "host", required=True) or "", port_of(ctx.kd, c)
        return {
            "provider": "hive",
            "autocreate": False,
            "config_engine": DBEngine(config={"providers": {"hive": {"dialect": "hive", "driver": "rubiksql"}}}),
            "host": host,
            "port": port,
            "username": str(c.get("username") or "hive"),
            "database": database,
            "schema": database,
            "args": {"connect_args": {"rubik_ref": p.runtime_ref}},
        }

    def install_guard(self, engine: Any, timeout_s: float, p: Prepared) -> Any:
        return install_guard(engine, timeout_s, attach_bounded_transport)

    def probe(self, handle: DatabaseHandle) -> ProbeResult:
        """真分步建连一次（发现 → 解析 → 取票 → TCP → TLS → 握手 → 会话 → 数据库），连接留在池里给内省复用。"""
        with handle.engine.connect():
            pass
        recorder = getattr(handle.runtime, "recorder", None)
        return ProbeResult(server=dict(getattr(recorder, "discovered", None) or {}))

    def borrow(self, connection: Mapping[str, Any], **kwargs: Any) -> QueryLease:
        from ..hive.pool import QUERY_POOL

        return QUERY_POOL.borrow(kwargs.pop("source_id"), connection, **kwargs)

    def close_pools(self) -> None:
        from ..hive.pool import QUERY_POOL

        QUERY_POOL.close()

    def list_relations(self, inspector: Any, schema: str, rules: list[Any]) -> tuple[list[str], list[str]]:
        like = _hive_like(rules)
        return self._list(inspector, schema, {"hive_like": like} if like else {})

    def runtime_facts(self, source_id: str, connection: Mapping[str, Any]) -> dict[str, Any] | None:
        from ..hive import discovery

        out = super().runtime_facts(source_id, connection) or {}
        if connection.get("endpoint") == "zookeeper":
            found = discovery.last(source_id)
            if found:
                out["discovered"] = found
            attempt = discovery.last_attempt(source_id)
            if attempt:
                out["zookeeper"] = attempt
        return out or None


    def load_probe(self) -> LoadProbe:
        return LoadProbe(connection=_probe_connection)

    def change_signals(self, reader: Any, name: str, schema: str | None) -> None:
        qualified = ".".join(reader.quote(str(part)) for part in (schema, name) if part is not None)
        rows = reader.query("table_properties", f"SHOW TBLPROPERTIES {qualified}", max_rows=256)
        for row in rows:
            parts = list(row.values())
            if len(parts) >= 2 and str(parts[0]).casefold() in _SIGNAL_PROPERTIES:
                reader.values[str(parts[0]).casefold()] = parts[1]
        for key in sorted(_SIGNAL_PROPERTIES):
            if reader.values.get(key) is None:
                reader.missing.append(key)

    def execution_handle(self, source: Any) -> Any:
        """问答每条 SQL 借还会话（等模型时不占物理连接），句柄自己能取消在途游标。"""
        from ..hive.query import HiveExecutionHandle

        return HiveExecutionHandle(source)

    def before_check(self, connection: Mapping[str, Any]) -> None:
        """管理员点「检查」测的就是 ZooKeeper 此刻通不通：不吃 60 秒共享缓存。"""
        from ....sources.kinds.hive import zk_quorum
        from ....sources.kinds.model import SourceSpecError
        from ..hive import discovery

        if connection.get("endpoint") != "zookeeper":
            return
        try:
            discovery.invalidate(zk_quorum(connection.get("zk_quorum")), str(connection.get("zk_namespace") or "hiveserver2").strip())
        except SourceSpecError:
            pass

    def forget_source(self, source_id: str) -> None:
        from ..hive import discovery

        super().forget_source(source_id)
        discovery.forget(source_id)

CONNECTOR = HiveConnector()
