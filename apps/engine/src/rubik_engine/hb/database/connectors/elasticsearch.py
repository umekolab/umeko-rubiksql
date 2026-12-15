"""Elasticsearch：协议实现在 ``hb/database/elasticsearch/``（HTTP 客户端、风味、DB-API、SQLAlchemy 方言、内省）；这里只做装配。

``EsRuntime`` 登记进 ``refs.RUNTIMES``，HB 配置里只有 ``rubik_ref``。连接测试、构建与 doctor 在 ``prepare`` 里就分步建连
（解析 → 取票 → TCP → TLS → 登录 → SQL 接口），因为 SQLAlchemy 方言的引号要按判出的风味选，必须在 ``hb.Database`` 之前知道；
问答期用连接里存下的风味，不建连。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ..net.errors import FailureKind
from ..net.tls import TlsOptions
from ..refs import RUNTIMES
from .base import BaseConnector, OpenContext, Prepared, ProbeResult, _chain

if TYPE_CHECKING:
    from ....sources import SourceSpec
    from ..elasticsearch.scope import IndexCheck
    from ..handle import DatabaseHandle

__all__ = ["CONNECTOR"]


class ElasticsearchConnector(BaseConnector):
    kind = "elasticsearch"
    skip_unavailable_relations = True
    column_reflection_options = {"es_check_read": True}
    error_names = frozenset({"EsError", "EsTimeout"})
    error_codes = {
        "permission": r"security_exception|is unauthorized for user",
        "auth": r"unable to authenticate user|missing authentication credentials",
    }

    def prepare(self, ctx: OpenContext) -> Prepared:
        from ..elasticsearch import ensure_registered
        from ..elasticsearch.runtime import EsRuntime

        ensure_registered()
        p = super().prepare(ctx)
        connection = ctx.connection
        timeout_s = ctx.timeout_s
        if connection.get("query_timeout_s") not in (None, ""):
            timeout_s = float(int(connection["query_timeout_s"]))
        p.tls = TlsOptions.from_connection(ctx.kd, connection, source_key=ctx.source_key)
        runtime = EsRuntime(connection=connection, kd=ctx.kd, timeout_s=timeout_s, source_key=ctx.source_key, tls=p.tls,
                            recorder=ctx.steps, build=ctx.build, source_allowlist=ctx.source_allowlist)
        if ctx.recording or ctx.build or runtime.needs_detection:
            runtime.establish()
        p.runtime = runtime
        p.runtime_ref = RUNTIMES.register(runtime)
        p.timeout_s = timeout_s
        return p

    def hb_config(self, ctx: OpenContext, p: Prepared) -> dict[str, Any]:
        from heavenbase.database.config import DBEngine

        runtime = p.runtime
        host, port = runtime.nodes.nodes[0]
        driver = "rubiksql" if runtime.flavor_name == "xpack" else "rubiksqlbt"
        schema = ctx.kd.caps.pseudo_schema or "es"
        return {
            "provider": "elasticsearch",
            "autocreate": False,
            "config_engine": DBEngine(config={"providers": {"elasticsearch": {"dialect": "elasticsearch", "driver": driver}}}),
            "host": host,
            "port": port,
            "username": "rubiksql",
            "database": schema,
            "schema": schema,
            "args": {"connect_args": {"rubik_ref": p.runtime_ref}},
        }

    def probe(self, handle: DatabaseHandle) -> ProbeResult:
        """建连在 ``prepare`` 里已经分步做完；这里再从池里真借一个 DB-API 连接，回显服务端事实与要写回的键。"""
        with handle.engine.connect():
            pass
        runtime = handle.runtime
        return ProbeResult(server=runtime.facts(), connection_updates=dict(runtime.connection_updates))

    def classify_error(self, exc: BaseException) -> FailureKind:
        from ..elasticsearch.errors import EsError, classify

        for error in _chain(exc):
            if isinstance(error, EsError):
                return classify(error)
        return super().classify_error(exc)

    def list_relations(self, inspector: Any, schema: str, rules: list[Any]) -> tuple[list[str], list[str]]:
        """白名单下推：``_resolve/index`` 只按规则里的名字与模式展开；加引号的规则原样当一张表。"""
        key = tuple((str(rule.pattern), bool(getattr(rule, "literal", False))) for rule in rules)
        return self._list(inspector, schema, {"es_rules": key} if key else {})

    def check_indices(self, handle: DatabaseHandle, spec: SourceSpec) -> list[IndexCheck]:
        """连接测试逐索引检查读取权限与字段，并保留不可用项的具体原因。"""
        from ..elasticsearch.scope import check_indices

        return check_indices(handle.runtime, spec)

    def change_signals(self, reader: Any, name: str, schema: str | None) -> None:
        """文档数与最大 ``_seq_no``（一次 size=0 的搜索，任何写入、更新、删除都会推高它），外加 mapping 的摘要（字段与 ``_meta``）。

        不用 ``_stats``：它要索引级 monitor 权限，只读角色（read + view_index_metadata）读不到。
        """
        import hashlib
        import json

        from ..elasticsearch.client import Op
        from ..elasticsearch.errors import EsError
        from ..elasticsearch.mapping import read_document_count
        from ..net.errors import ConnectError

        client = reader.handle.runtime.client()
        try:
            try:
                body = client.call(Op.SEARCH_SIGNALS, index=name).body or {}
                total = (body.get("hits") or {}).get("total")
                if body.get("timed_out") or body.get("_shards", {}).get("failed"):
                    raise ValueError("Elasticsearch 搜索变化信号结果不完整")
                if isinstance(total, Mapping):
                    if total.get("relation") != "eq":
                        raise ValueError("Elasticsearch 搜索未返回精确文档数")
                    total = total["value"]
                reader.values["doc_count"] = total
                aggregations = body.get("aggregations")
                seq_no = aggregations.get("seq_no") if isinstance(aggregations, Mapping) else None
                reader.values["max_seq_no"] = seq_no.get("value") if isinstance(seq_no, Mapping) else None
            except (EsError, ConnectError, ValueError, OSError) as exc:
                evidence: list[str] = []
                try:
                    count = read_document_count(client, name, flavor=client.flavor or "", evidence=evidence)
                except (EsError, ConnectError, OSError):
                    count = None
                signal = "doc_count" if count is None else "max_seq_no"
                if count is not None:
                    reader.values["doc_count"] = count
                    evidence.append("已改用文档计数，最大序列号未知。")
                detail = " ".join(filter(None, (getattr(exc, "diagnostic", None), *evidence)))
                reader.errors.append({"signal": signal, "error_type": type(exc).__name__, "detail": detail})
                reader.missing.append(f"{signal}:failed")
            try:
                mapping = client.call(Op.MAPPING, index=name).body or {}
                text = json.dumps([mapping[key].get("mappings") for key in sorted(mapping)], sort_keys=True, ensure_ascii=False)
                reader.values["mapping_digest"] = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            except (EsError, ConnectError, ValueError, OSError, AttributeError) as exc:
                reader.errors.append({"signal": "mapping_digest", "error_type": type(exc).__name__})
                reader.missing.append("mapping_digest:failed")
        finally:
            client.close()

    def doctor_report(self, connection: Mapping[str, Any], allowlist: tuple[str, ...], *, timeout_s: float) -> list[str]:
        """doctor 在通用步骤之外的 ES 专项检查（逐节点证书、认证方式、Kerberos、权限、风味证据），返回要打印的行。"""
        from ..elasticsearch.doctor import report

        return report(connection, allowlist, timeout_s=timeout_s)


CONNECTOR = ElasticsearchConnector()
