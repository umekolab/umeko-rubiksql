"""ClickHouse：HTTP 接口，TLS 缺省关；ClickHouse Cloud 只开 HTTPS。驱动不支持只校验 CA，证书校验只有两档。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .fields import default_name, host, ident, port, tls_fields
from .model import AllowlistStyle, Capabilities, FieldDef, KindDef, PortRule, SqlTraits, on

__all__ = ["CLICKHOUSE_CLOUD_SUFFIX", "KIND"]

#: ClickHouse Cloud 的服务主机名后缀：只开放 HTTPS 8443 与原生 TLS 9440，明文连接必然失败
CLICKHOUSE_CLOUD_SUFFIX = ".clickhouse.cloud"


def _cloud_needs_tls(v: Mapping[str, Any]) -> str | None:
    if not v.get("tls") and str(v.get("host") or "").strip().lower().endswith(CLICKHOUSE_CLOUD_SUFFIX):
        return "ClickHouse Cloud 只接受 HTTPS：请开启 TLS，端口用 8443"
    return None


KIND = KindDef(
    kind="clickhouse",
    label="ClickHouse",
    family="bigdata",
    remote=True,
    fields=(host(), port(), *tls_fields(default=False, modes=("full", "off")), ident("database", required=True),
            ident("username", required=True), FieldDef("password", "secret", secret=True, label="口令")),
    port=PortRule(8123, by=((on(tls=True), 8443),)),
    sql=SqlTraits(sqlglot_dialect="clickhouse", identifier_quote="`", core_identifier_dialect="hive", scope_provider="hive",
                  case_insensitive_names=True, identifier_case='insensitive', ascii_bare_identifiers=True, limit_style="limit"),
    caps=Capabilities(schema_levels=1, sample="sample_clause", parallel_detail=True, pause="query_id", change_signals=True),
    allowlist=AllowlistStyle(levels=1, case_sensitive=False),
    steps=("resolve", "tcp", "tls", "handshake", "session", "database", "scope"),
    tls_when=on(tls=True),
    tls_verify_modes=("full", "off"),
    checks=(_cloud_needs_tls,),
    target=lambda v, p, tls: f"{'https' if tls else 'http'}://{str(v.get('host') or '').strip()}:{p}/{v.get('database') or ''}",
    default_name=default_name,
    diagnostics={
        "tcp": "请确认主机与 HTTP 接口端口（8123，开启 HTTPS 时 8443）以及防火墙放行；9000 / 9440 是原生协议端口，RubikSQL 不用它们。",
        "tls": "请确认服务端开了 HTTPS 端口（https_port，常为 8443）；证书由内部 CA 签发时粘贴 CA 证书。ClickHouse Cloud 用 8443，证书公开可信。",
        "handshake": "请核对用户名与密码；ClickHouse Cloud 的数据库密码与控制台登录是两套。",
        "database": "请确认数据库存在，且该账号有 SHOW / SELECT 权限。",
    },
)
