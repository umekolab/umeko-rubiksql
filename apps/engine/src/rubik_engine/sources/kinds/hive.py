"""Hive：端点（直连 / ZooKeeper 发现）× 传输（binary / http）× 认证（none / nosasl / ldap / kerberos / jwt）三个正交维度。"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from .fields import (
    default_name,
    host,
    ident,
    kerberos_fields,
    keytab_principal_check,
    parse_host_ports,
    port,
    tls_fields,
)
from .model import (
    AllowlistStyle,
    Capabilities,
    Choice,
    Dimension,
    FieldDef,
    KindDef,
    Need,
    PortRule,
    SourceSpecError,
    SqlTraits,
    either,
    on,
)

__all__ = ["HIVE_SESSION_CONF_ALLOWED", "KIND", "zk_quorum"]

#: 只放业务上真需要、且不会削弱只读与超时的会话参数。
HIVE_SESSION_CONF_ALLOWED: frozenset[str] = frozenset(
    {
        "tez.queue.name",
        "mapreduce.job.queuename",
        "mapred.job.queue.name",
        "hive.execution.engine",
        "hive.tez.container.size",
        "hive.exec.parallel",
        "hive.fetch.task.conversion",
        "hive.vectorized.execution.enabled",
        "hive.query.name",
        "hive.query.tag",
        "hive.server2.proxy.user",
    }
)
_SESSION_KEY_DENY = re.compile(r"(?i)password|secret|key|token")
_HTTP_PATH_RE = re.compile(r"^[A-Za-z0-9_\-]+(?:/[A-Za-z0-9_\-]+)*$")
_ZK_NAMESPACE_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
_ZK = on(endpoint="zookeeper")
_DIRECT = on(endpoint="direct")
_KERBEROS = on(auth="kerberos")
_NO_KERBEROS = "未选择 Kerberos 认证时不接受 {key}"
_ZK_ADDRESS = "Hive 使用 ZooKeeper 发现时不接受 host / port，地址由发现决定"


def zk_quorum(raw: Any) -> list[tuple[str, int]]:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raise SourceSpecError("ZooKeeper 发现需要填写 ZooKeeper 地址，例如 zk1:2181,zk2:2181")
    return parse_host_ports(raw, default_port=2181, label="ZooKeeper", max_items=16)


def session_conf(raw: Any) -> dict[str, str]:
    if raw is None or raw == "":
        return {}
    if not isinstance(raw, Mapping):
        raise SourceSpecError("session_conf 必须是对象")
    out: dict[str, str] = {}
    for key, value in raw.items():
        name = str(key).strip()
        if name not in HIVE_SESSION_CONF_ALLOWED or _SESSION_KEY_DENY.search(name):
            raise SourceSpecError(f"会话参数 {name} 不在允许清单内")
        text = str(value)
        if len(text) > 200 or any(ch in text for ch in "\r\n\x00"):
            raise SourceSpecError(f"会话参数 {name} 的值不能超过 200 字符且不能含换行")
        out[name] = text
    return out


def _raises(parse):
    def check(value: Any, _label: str) -> str | None:
        try:
            parse(value)
        except SourceSpecError as exc:
            return exc.message
        return None

    return check


def _username_valid(value: Any, _label: str) -> str | None:
    if not isinstance(value, str):
        return "Hive 的 username 必须是字符串"
    if ":" in value or any(ch in value for ch in "\x00\r\n"):
        return "Hive 用户名不能含冒号或控制字符"
    return None


def _http_path_valid(value: Any, _label: str) -> str | None:
    if _HTTP_PATH_RE.match(str(value).strip().strip("/")):
        return None
    return "http_path 只能是简单的相对路径，例如 cliservice 或 gateway/default/hive"


def _zk_namespace_valid(value: Any, _label: str) -> str | None:
    return None if _ZK_NAMESPACE_RE.match(str(value).strip()) else "ZooKeeper 命名空间只能含字母、数字、_ . -"


def _target(v: Mapping[str, Any], p: int | None, tls: bool) -> str:
    database = str(v.get("database") or "")
    if v.get("endpoint") == "zookeeper":
        first = str(v.get("zk_quorum") or "").replace("\n", ",").split(",")[0].strip()
        return f"zk://{first}…/{v.get('zk_namespace') or 'hiveserver2'}/{database}"
    base = f"{str(v.get('host') or '').strip()}:{p}"
    if v.get("transport") == "http":
        return f"{'https' if tls else 'http'}://{base}/{database}"
    return f"{base}/{database}"


KIND = KindDef(
    kind="hive",
    label="Hive",
    family="bigdata",
    remote=True,
    dimensions=(
        Dimension("endpoint", (Choice("direct", label="Hive 直连"), Choice("zookeeper", label="Hive 使用 ZooKeeper 发现时")), "direct"),
        Dimension("transport", (Choice("binary", label="binary 传输"), Choice("http", label="HTTP 传输")), "binary"),
        Dimension("auth", (
            Choice("none", label="NONE 认证"),
            Choice("nosasl", when=on(transport="binary"), label="NOSASL 认证",
                   reason="HTTP 传输没有 NOSASL：服务端 HTTP 模式一律经 Authorization 头认证"),
            Choice("ldap", label="LDAP / 口令认证"),
            Choice("kerberos", label="Kerberos 认证"),
            Choice("jwt", when=on(transport="http", tls=True), label="JWT 认证", reason="JWT 认证要求 HTTP 传输并启用 TLS"),
        ), "none"),
    ),
    fields=(
        host(when=_DIRECT, missing="Hive 直连需要填写主机", rejected={"endpoint": _ZK_ADDRESS}),
        port(when=_DIRECT, rejected={"endpoint": _ZK_ADDRESS}),
        FieldDef("zk_quorum", "host_port_list", required=True, when=_ZK, label="ZooKeeper", limits={"max_items": 16, "default_port": 2181},
                 missing="ZooKeeper 发现需要填写 ZooKeeper 地址，例如 zk1:2181,zk2:2181", valid=_raises(zk_quorum)),
        FieldDef("zk_namespace", "text", default="hiveserver2", when=_ZK, valid=_zk_namespace_valid),
        FieldDef("zk_auth", "enum", default="none", when=_ZK, choices=(
            Choice("none"),
            Choice("kerberos", when=_KERBEROS, reason="ZooKeeper 的 Kerberos 认证复用 HiveServer2 的 Kerberos 凭据，请先选择 Kerberos 认证"),
        )),
        FieldDef("http_path", "text", default="cliservice", when=on(transport="http"), valid=_http_path_valid,
                 rejected={"*": "http_path 只在 HTTP 传输下有效"}),
        *tls_fields(default=False, modes=("full", "ca", "off")),
        ident("username", when=on(auth=("none", "ldap", "kerberos")), valid=_username_valid,
              default=lambda v: "hive" if v.get("auth") == "none" else None,
              required=(Need(on(auth="ldap"), "LDAP / 口令认证需要用户名与口令"),)),
        FieldDef("password", "secret", secret=True, label="口令",
                 when=either(on(auth=("none", "ldap")), on(auth="kerberos", krb_credential="password")),
                 required=(Need(on(auth="ldap"), "LDAP / 口令认证需要用户名与口令"),
                           Need(on(auth="kerberos", krb_credential="password"), "使用口令取票时需要填写主体的口令"))),
        FieldDef("token", "secret", secret=True, when=on(auth="jwt"), required=(Need(on(auth="jwt"), "JWT 认证需要 token"),)),
        *kerberos_fields(when=_KERBEROS, service="hive", rejected=_NO_KERBEROS),
        FieldDef("krb_qop", "enum", default="auto", when=on(auth="kerberos", transport="binary"),
                 choices=tuple(Choice(q) for q in ("auto", "auth", "auth-int", "auth-conf")),
                 rejected={"auth": _NO_KERBEROS, "transport": "QoP 只对 binary 传输有意义"}),
        ident("database", required=True),
        FieldDef("session_conf", "kv_map", valid=_raises(session_conf)),
        FieldDef("query_timeout_s", "int", label="查询超时", limits={"min": 10, "max": 3600}),
    ),
    port=PortRule(10000, by=((on(transport="http"), 10001),)),
    sql=SqlTraits(sqlglot_dialect="hive", identifier_quote="`", core_identifier_dialect="hive", scope_provider="hive",
                  case_insensitive_names=True, identifier_case='insensitive', ascii_bare_identifiers=True, limit_style="limit"),
    caps=Capabilities(schema_levels=1, sample="tablesample", statistics=True, parallel_detail=True, reflection_casefold=True,
                      discovery=True, real_steps=True, change_signals=True),
    allowlist=AllowlistStyle(levels=1, case_sensitive=False),
    steps=("discover", "resolve", "ticket", "tcp", "tls", "handshake", "session", "database", "scope"),
    kerberos_when=(_KERBEROS,),
    tls_when=on(tls=True),
    tls_verify_modes=("full", "ca", "off"),
    checks=(keytab_principal_check,),
    target=_target,
    default_name=default_name,
    diagnostics={
        "discover": "请检查 ZooKeeper 地址、端口与命名空间（hive.server2.zookeeper.namespace，常为 hiveserver2）；确认有在线的 HiveServer2 已注册。",
        "tcp": "请检查主机与端口是否是 SQL 服务端口（HiveServer2 binary 10000 / http 10001；9083 是 Metastore、10002 是 Web UI，都不是），以及传输方式是否与服务端一致。",
        "handshake": "请核对认证方式与服务端配置是否一致（NONE 与 NOSASL 不能互换；Kerberos 的服务主体与 QoP 要与服务端一致），以及账号口令 / 令牌是否有效。",
        "session": "服务端拒绝打开会话：请查看服务端日志，或核对会话参数是否被服务端允许。",
    },
)
