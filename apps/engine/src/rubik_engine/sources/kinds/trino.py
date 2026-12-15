"""Trino：HTTP(S) 接口，TLS 缺省开；认证 none / password / jwt / kerberos，除 none 外都要求 TLS。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .fields import blank, default_name, host, ident, kerberos_fields, keytab_principal_check, port, tls_fields
from .model import (
    AllowlistStyle,
    Capabilities,
    Choice,
    Dimension,
    FieldDef,
    KindDef,
    Need,
    PortRule,
    SqlTraits,
    either,
    on,
)

__all__ = ["KIND"]

_NEEDS_TLS = "Trino 的口令、JWT 与 Kerberos 认证都要求启用 TLS"
_KERBEROS = on(auth="kerberos")


def _infer_auth(conn: Mapping[str, Any]) -> str:
    """没写 auth 时按有无口令推断（早期的行只存了账号口令）。"""
    return "password" if not blank(conn.get("username")) and not blank(conn.get("password")) else "none"


def _default_user(v: Mapping[str, Any]) -> str:
    """没填用户名时驱动用的身份：Kerberos 用主体的第一段，其余用 rubiksql。"""
    principal = str(v.get("krb_principal") or "")
    return principal.split("@", 1)[0].split("/", 1)[0] if v.get("auth") == "kerberos" and principal else "rubiksql"


def _target(v: Mapping[str, Any], p: int | None, tls: bool) -> str:
    catalog, schema = v.get("catalog"), str(v.get("schema") or "")
    route = f"{catalog}/{schema}" if not blank(catalog) else schema
    return f"{'https' if tls else 'http'}://{str(v.get('host') or '').strip()}:{p}/{route}"


KIND = KindDef(
    kind="trino",
    label="Trino",
    family="bigdata",
    remote=True,
    dimensions=(
        Dimension("auth", (
            Choice("none", label="Trino 未启用认证时"),
            Choice("password", when=on(tls=True), label="Trino 口令认证", reason=_NEEDS_TLS),
            Choice("jwt", when=on(tls=True), label="Trino JWT 认证", reason=_NEEDS_TLS),
            Choice("kerberos", when=on(tls=True), label="Trino Kerberos 认证", reason=_NEEDS_TLS),
        ), "none", infer=_infer_auth),
    ),
    fields=(
        host(), port(), *tls_fields(default=True, modes=("full", "ca", "off")),
        ident("username", default=_default_user, required=(Need(on(auth="password"), "Trino 口令认证需要用户名与口令"),)),
        FieldDef("password", "secret", secret=True, label="口令",
                 when=either(on(auth="password"), on(auth="kerberos", krb_credential="password")),
                 required=(Need(on(auth="password"), "Trino 口令认证需要用户名与口令"),
                           Need(on(auth="kerberos", krb_credential="password"), "使用口令取票时需要填写主体的口令"))),
        FieldDef("token", "secret", secret=True, when=on(auth="jwt"), required=(Need(on(auth="jwt"), "Trino JWT 认证需要 token"),)),
        *kerberos_fields(when=_KERBEROS, service="trino", rejected="Trino 未启用 Kerberos 时不接受 {key}"),
        ident("catalog"),
        ident("schema", required=True),
    ),
    port=PortRule(443, by=((on(tls=False), 8080),)),
    sql=SqlTraits(sqlglot_dialect="trino", identifier_quote='"', core_identifier_dialect="trino", scope_provider="trino",
                  case_insensitive_names=True, identifier_case='insensitive', ascii_bare_identifiers=False, limit_style="limit"),
    caps=Capabilities(schema_levels=2, sample="tablesample", statistics=True, reflection_casefold=True, change_signals=True),
    allowlist=AllowlistStyle(levels=1, case_sensitive=False),
    steps=("resolve", "ticket", "tcp", "tls", "handshake", "session", "database", "scope"),
    kerberos_when=(_KERBEROS,),
    tls_when=on(tls=True),
    tls_verify_modes=("full", "ca", "off"),
    checks=(keytab_principal_check,),
    target=_target,
    default_name=default_name,
    diagnostics={
        "tcp": "请确认主机与端口（TLS 默认 443，明文常见 8080）以及防火墙放行。",
        "handshake": "请核对认证方式与账号口令 / 令牌是否有效；口令、JWT、Kerberos 都要求 TLS。",
        "database": "请确认 Catalog 与 Schema 存在，且该账号有权访问。",
    },
)
