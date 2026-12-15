"""Trino：HTTP(S) 接口。TLS 与认证都装在自带的 ``requests.Session`` 上（``net.http_session.make_session``），
所以 Trino 也有证书校验三档；``query_max_run_time`` 由引擎覆盖为超时值。

HB 只接受基本类型的配置值，会话对象不能放进 ``connect_args``：配置里只放 ``rubik_ref``，建连时（``do_connect``）
凭它从运行时注册表取回会话工厂，给每个 DB-API 连接一个新会话。
"""

from __future__ import annotations

import json
import math
from typing import Any

from sqlalchemy import event

from ..config import DatabaseOpenError, bracket_host, port_of, text
from ..net.http_auth import HttpAuth, build_http_auth
from ..net.http_session import make_session
from ..net.tls import TlsOptions
from ..refs import RUNTIMES
from .base import BaseConnector, LoadProbe, OpenContext, Prepared

__all__ = ["CONNECTOR"]


class _Sessions:
    """一个数据源的会话工厂：TLS 与认证固定，每次建连给一个新的 ``requests.Session``。"""

    def __init__(self, tls: TlsOptions, auth: HttpAuth) -> None:
        self.tls = tls
        self.auth = auth

    def session(self) -> Any:
        return make_session(self.tls, self.auth, user_agent="RubikSQL-Trino")


def _missing() -> BaseException:
    from trino.exceptions import OperationalError

    return OperationalError("Trino 运行时已释放")


def _inject_session(_dialect: Any, _record: Any, _cargs: Any, cparams: dict[str, Any]) -> None:
    ref = cparams.pop("rubik_ref", None)
    if ref:
        cparams["http_session"] = RUNTIMES.get(str(ref), _missing).session()


class TrinoConnector(BaseConnector):
    kind = "trino"
    source_info_sql = "SELECT version()"
    source_product = "Trino"
    error_names = frozenset({"TrinoQueryError", "TrinoConnectionError"})

    def prepare(self, ctx: OpenContext) -> Prepared:
        p = super().prepare(ctx)
        c = ctx.connection
        host = text(c, "host", required=True) or ""
        if "://" in host:
            raise DatabaseOpenError("Trino 的 host 只填主机名，不要带协议")
        from ....sources.kinds import engine as kinds_engine

        auth = kinds_engine.values(ctx.kd, c)["auth"]
        p.tls = TlsOptions.from_connection(ctx.kd, c, source_key=ctx.source_key)
        if auth != "none" and not p.tls.enabled:
            raise DatabaseOpenError("Trino 的口令、JWT 与 Kerberos 认证都要求启用 TLS")
        p.http_auth = build_http_auth({**c, "auth": auth}, source_key=ctx.source_key, host=host, default_service="trino",
                                      method_aliases={"password": "basic", "jwt": "bearer"},
                                      steps=ctx.steps if ctx.recording else None)
        p.runtime = _Sessions(p.tls, p.http_auth)
        p.runtime_ref = RUNTIMES.register(p.runtime)
        return p

    def hb_config(self, ctx: OpenContext, p: Prepared) -> dict[str, Any]:
        c = ctx.connection
        tls = p.tls or TlsOptions(enabled=False)
        session_properties = {"query_max_run_time": f"{max(1, math.ceil(ctx.timeout_s))}s"}
        config: dict[str, Any] = {
            "provider": "trino",
            "autocreate": False,
            "host": f"{'https' if tls.enabled else 'http'}://{bracket_host(text(c, 'host', required=True) or '')}:{port_of(ctx.kd, c)}",
            "schema": text(c, "schema", required=True),
            "params": {"session_properties": json.dumps(session_properties, separators=(",", ":"), sort_keys=True)},
            "args": {"connect_args": {"request_timeout": ctx.timeout_s, "rubik_ref": p.runtime_ref}},
        }
        catalog = text(c, "catalog", required=False)
        if catalog is not None:
            config["catalog"] = catalog
        # 用户名是 Trino 的 X-Trino-User；口令只在会话的认证头里，不进 URL
        from ....sources.kinds import engine as kinds_engine

        config["username"] = kinds_engine.filled_defaults(ctx.kd, c).get("username") or "rubiksql"
        return config

    def tag_build(self, config: dict[str, Any]) -> None:
        config["args"]["connect_args"]["source"] = "rubiksql-build"

    def install_guard(self, engine: Any, timeout_s: float, p: Prepared) -> None:
        if not event.contains(engine, "do_connect", _inject_session):
            event.listen(engine, "do_connect", _inject_session)
        return None


    def load_probe(self) -> LoadProbe:
        return LoadProbe()

    def change_signals(self, reader: Any, name: str, schema: str | None) -> None:
        # Trino exposes no connector-independent modification counter. Its
        # catalog table type is a cheap available signal; missing change counters
        # remain explicit rather than issuing connector-specific data queries.
        catalog = reader.connection.get("catalog")
        prefix = f"{reader.quote(str(catalog))}." if catalog else ""
        reader.record("table_metadata", f"SELECT table_type FROM {prefix}information_schema.tables "
                      "WHERE table_schema=:schema AND table_name=:name",
                      {"schema": schema, "name": name}, ("table_type",))
        reader.missing.append("connector_change_counter_unavailable")

CONNECTOR = TrinoConnector()
