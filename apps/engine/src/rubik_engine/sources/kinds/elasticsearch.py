"""Elasticsearch：只走 HTTP(S) 的 SQL REST 接口，没有 schema
（固定伪 schema ``es``）、没有 JOIN / CTE / UNION / 窗口。实现在 ``hb/database/elasticsearch/``，见 03。

能力位随风味变：``SqlTraits.variant`` 按连接里的风味（手动选的，或探测后写回的 ``sql_flavor_resolved``）换成那个风味的一份。
"""

from __future__ import annotations

import base64
import binascii
import re
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from .. import sql_dialects
from .fields import Endpoint, EndpointError, blank, field_endpoints, kerberos_fields, keytab_principal_check, tls_fields
from .model import (
    AllowlistStyle,
    Capabilities,
    Choice,
    Dimension,
    FieldDef,
    KindDef,
    Need,
    SourceSpecError,
    SqlTraits,
    either,
    on,
)

__all__ = ["FLAVOR_LABELS", "HOSTS", "KIND", "flavor_of", "nodes"]

FLAVOR_LABELS = {"xpack": "X-Pack SQL", "opensearch": "OpenSearch SQL", "opendistro": "OpenDistro SQL",
                 "nlpcn": "NLPchina SQL", "root_jdbc": "Elasticsearch JDBC SQL"}
_KERBEROS = on(auth="kerberos")
_TLS = on(tls=True)
_PREFIX_RE = re.compile(r"^(/[A-Za-z0-9._~\-]+)*/?$")
_OFFSET_RE = re.compile(r"^[+-]\d{2}:?\d{2}$")
_MAX_PEM = 64 * 1024
#: 固定的伪 schema：SQL 里写 "es"."<索引>"，白名单一行可以照抄成 es.<索引>
PSEUDO_SCHEMA = "es"


def flavor_of(conn: Mapping[str, Any]) -> str:
    """生效的风味：手动选的；否则探测写回的；都没有时按 xpack（问答期才会走到，适配器会补探）。"""
    manual = str(conn.get("sql_flavor") or "auto")
    if manual != "auto" and manual in FLAVOR_LABELS:
        return manual
    resolved = str(conn.get("sql_flavor_resolved") or "")
    return resolved if resolved in FLAVOR_LABELS else "xpack"


def nodes(raw: Any, *, excluded: list[Endpoint] | None = None) -> list[Endpoint]:
    """节点地址的唯一解析（校验、规整、连接器、画像都用它）：控制台给的 ``https://…`` 端点、``host:port`` 与裸主机名都收。"""
    out = field_endpoints(HOSTS, raw)
    for node in out:
        if node.port == 9300:
            raise EndpointError("transport_port", f"{node.host}:9300 是 Elasticsearch 节点间的传输端口，不是 HTTP 接口；请填 HTTP 端口（缺省 9200）")
        if node.port == 24101:
            raise EndpointError("transport_port", f"{node.host}:24101 是华为 MRS 文档中的 TRANSPORT_TCP_PORT 示例，不能用 HTTP 访问；请核对该实例的 SERVER_PORT（默认 HTTP 端口 24100，可由管理员自定义）。")
        if node.port == 24148:
            raise EndpointError("transport_port", "Elasticsearch 检查连接地址，24148 是华为 MRS EsMaster 端口。请填写同一 Elasticsearch 服务的 EsNode/EsClient SERVER_PORT（默认 HTTP 端口 24100，可由管理员自定义）。")
    return out


def _hosts(raw: Any) -> list[tuple[str, int]]:
    return [(node.host, node.port) for node in nodes(raw)]


def _hosts_valid(value: Any, _label: str) -> str | None:
    try:
        nodes(value)
    except SourceSpecError as exc:
        return exc.message
    return None


HOSTS = FieldDef("hosts", "host_port_list", required=True, label="地址", limits={"max_items": 512, "default_port": 9200},
                 schemes={"https": 443, "http": 80},
                 missing="Elasticsearch 需要填写地址，例如 es1:9200,es2:9200", valid=_hosts_valid)


def _prefix_valid(value: Any, _label: str) -> str | None:
    return None if _PREFIX_RE.match(str(value).strip()) else "路径前缀应形如 /es（只含字母、数字与 . _ ~ -）"


def _cert_valid(value: Any, _label: str) -> str | None:
    text = str(value)
    if len(text.encode("utf-8")) > _MAX_PEM:
        return "客户端证书不能超过 64 KiB"
    if "-----BEGIN CERTIFICATE-----" not in text:
        return "客户端证书必须是 PEM 文本（含 BEGIN CERTIFICATE）"
    return None


def _key_valid(value: Any, _label: str) -> str | None:
    text = str(value)
    if len(text.encode("utf-8")) > _MAX_PEM:
        return "客户端私钥不能超过 64 KiB"
    if not re.search(r"-----BEGIN (?:RSA |EC )?PRIVATE KEY-----", text):
        if "ENCRYPTED PRIVATE KEY" in text:
            return "不支持口令加密的私钥，请先解密（openssl pkey -in key.pem -out plain.pem）"
        return "客户端私钥必须是 PEM 文本（含 BEGIN PRIVATE KEY）"
    return None


def _api_key_valid(value: Any, _label: str) -> str | None:
    text = str(value).strip()
    if ":" in text:
        key_id, _, key = text.partition(":")
        return None if key_id and key else "API Key 应为 id:key 或编码后的值"
    try:
        decoded = base64.b64decode(text, validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return "API Key 应为 id:key 或编码后的值"
    return None if ":" in decoded else "API Key 应为 id:key 或编码后的值"


def _tz_valid(value: Any, _label: str) -> str | None:
    text = str(value).strip()
    if _OFFSET_RE.match(text) or text in ("UTC", "Z"):
        return None
    try:
        from zoneinfo import ZoneInfo

        ZoneInfo(text)
    except Exception:  # noqa: BLE001
        return "时区应为 IANA 名称（如 Asia/Shanghai）或 +08:00 这样的偏移"
    return None


def _client_pair(values: Mapping[str, Any]) -> str | None:
    if blank(values.get("client_cert_pem")) != blank(values.get("client_key_pem")):
        return "客户端证书与私钥要成对填写"
    return None


def _target(v: Mapping[str, Any], _port: int | None, tls: bool) -> str:
    try:
        nodes = _hosts(v.get("hosts"))
    except SourceSpecError:
        nodes = []
    first = f"{nodes[0][0]}:{nodes[0][1]}" if nodes else "?"
    more = f"（共 {len(nodes)} 个节点）" if len(nodes) > 1 else ""
    return f"{'https' if tls else 'http'}://{first}{str(v.get('path_prefix') or '').rstrip('/')}{more}"


def _default_name(v: Mapping[str, Any]) -> str:
    try:
        nodes = _hosts(v.get("hosts"))
    except SourceSpecError:
        return "Elasticsearch"
    return f"Elasticsearch {nodes[0][0]}" if nodes else "Elasticsearch"


# --------------------------------------------------------------------------- 方言须知（给模型，英文）


def _notes(conn: Mapping[str, Any]) -> tuple[str, ...]:
    flavor = flavor_of(conn)
    match_function = "MATCH_QUERY" if flavor == "opendistro" else "MATCH"
    common = [
        "Elasticsearch: each query reads exactly one index; JOIN, WITH (CTE), UNION, window functions and subqueries are rejected. "
        "For questions spanning indices, query each index separately and combine the results in the answer.",
        "Dotted field names (object sub-fields) are one name: quote the whole path as a single identifier.",
        "Multi-valued fields return only their first value; COUNT(DISTINCT x) is approximate.",
        f"Returned timestamp instants are displayed in time zone {str(conn.get('time_zone') or 'UTC')}. "
        "X-Pack receives this zone with the SQL request; OpenDistro/OpenSearch/NLPchina date expressions may use "
        "their UTC defaults, so use explicit UTC filter bounds rather than assuming a display zone changes SQL evaluation.",
        "Timestamp values are stored as UTC instants. For Beijing business dates use Asia/Shanghai (UTC+08:00): "
        "a Beijing day [00:00,next 00:00) is UTC [previous day 16:00,current day 16:00). "
        "If the SQL plugin cannot apply a timezone, write explicit UTC filter bounds and use supported date functions; "
        "do not merely relabel a UTC calendar bucket as Beijing time.",
        "SQL is sent without automatic DISTINCT/ORDER BY/LIMIT repairs. Use actual source error details to revise it. "
        "For memory, bucket, result-window or payload limits, narrow projections/conditions or split only when the "
        "original semantics are preserved. Lowering LIMIT cannot answer a full-count or complete-export request. "
        "If source_result_notice or possibly_truncated is present, the result is not confirmed complete; "
        "never present it as all rows/groups or sum it as a full result.",
        "Analyzed text fields without a .keyword sub-field (for example ik_max_word or ik_smart text fields) are tokenized: "
        "exact equality (=) may not match whole phrases, and GROUP BY / ORDER BY on them are unsupported; "
        f"use {match_function}(field, 'terms') for full-text search, and on large indices avoid leading-wildcard LIKE '%...%'.",
    ]
    if flavor == "xpack":
        version = str(conn.get("server_version") or "")
        date_format = ("DATE_FORMAT(ts, '%Y-%m')" if version[:1].isdigit() and int(version.split(".")[0]) >= 8
                       else "DATETIME_FORMAT(ts, 'yyyy-MM')")
        return (
            'Write tables as "es"."<index>" and quote field names with double quotes; strings use single quotes '
            '(a double-quoted "x" is a column name, never a string).',
            *common,
            "Group, sort and compare text fields through their .keyword sub-field when one is listed.",
            "There is no OFFSET; use LIMIT only. X-Pack does not support SELECT DISTINCT; write GROUP BY explicitly when equivalent.",
            "Full-text search: MATCH(field, 'words') or QUERY('field:words') in WHERE.",
            f"Truncate dates with HISTOGRAM(ts, INTERVAL 1 MONTH), DATE_TRUNC('month', ts), YEAR(ts) / MONTH(ts); format with {date_format}.",
        )
    if flavor in ("opendistro", "opensearch"):
        detail_note = (
            "When the OpenDistro cursor is unavailable, the connector can use native scroll for an explainable "
            "detail query with direct column projections. Aggregations and other unsupported plans may be limited."
            if flavor == "opendistro" else
            "Use an explicit LIMIT for bounded detail requests; larger result windows can fail."
        )
        return (
            "Write tables as `es`.`<index>` and quote names with backticks; strings use single quotes "
            '(a double-quoted "x" is a string literal, not a column).',
            *common,
            "Do not reference name.keyword sub-fields; group and compare on the parent field directly.",
            "Compare dates with TIMESTAMP('2026-10-01 00:00:00'); CAST only to INT or STRING.",
            "There is no HISTOGRAM or DATE_TRUNC: use DATE_FORMAT(ts, '%Y-%m') or YEAR(ts) / MONTH(ts). LIKE has no ESCAPE.",
            detail_note,
            "GROUP BY may stop at 1000 groups; an incomplete result cannot support a complete answer/export.",
        )
    if flavor == "root_jdbc":
        return (
            "Write tables as `es`.`<index>` and quote field names with backticks; strings use single quotes.",
            *common,
        )
    return (
        "Write tables as es.<index> and never quote any name (no backticks, no double quotes), even Chinese names, dotted fields "
        "or index names with '-' or '*'.",
        *common,
        "Text fields cannot be grouped, sorted or aggregated: use their .keyword sub-field.",
        "Only plain columns and COUNT / SUM / AVG / MIN / MAX / COUNT(DISTINCT col) may appear in SELECT; no functions, CAST or CASE.",
        "ORDER BY and HAVING must use a SELECT alias (COUNT(*) AS n ... ORDER BY n DESC), never an aggregate expression.",
        "Group by month with date_histogram(field='ts','interval'='1M','alias'='m') in both SELECT and GROUP BY. LIKE has no ESCAPE.",
        "Detail queries returning over 10000 rows are paged automatically via the native Scroll API; grouped/aggregate queries remain bounded by ES limits.",
    )


_BASE = SqlTraits(
    sqlglot_dialect=lambda c: sql_dialects.ES_XPACK if flavor_of(c) == "xpack" else sql_dialects.ES_BACKTICK,
    identifier_quote=lambda c: '"' if flavor_of(c) == "xpack" else "`",
    core_identifier_dialect=lambda c: "trino" if flavor_of(c) == "xpack" else "hive",
    scope_provider="hive",
    case_insensitive_names=True, identifier_case='insensitive',
    ascii_bare_identifiers=True,
    limit_style="limit",
    join=False,
    cte=False,
    union=False,
    window=False,
    subquery_in_from=False,
    subquery_in_where=False,
    cursor_paging=lambda c: flavor_of(c) in ("xpack", "nlpcn") or (flavor_of(c) in ("opendistro", "opensearch")
                                                                   and str(c.get("sql_cursor_paging")).lower() == "true"),
    count_wrap=False,
    explain_prefix=None,
    # 起步问题按 SqlTraits 本身（不按连接）读这一位，而它为假时给的是 SQLite 的 STRFTIME 提示，对 ES 全错；
    # 所以这里取真，日期写法交给方言须知（nlpcn / opendistro 的一份里写明不用 EXTRACT）
    extract=True,
    prompt_notes=_notes,
)
_BY_FLAVOR: dict[str, SqlTraits] = {
    "xpack": replace(_BASE, offset=False),
    "root_jdbc": replace(_BASE, extract=False, like_escape=False),
    "opendistro": replace(_BASE, extract=False, like_escape=False, limit_required=True, max_limit=10_000, count_wrap=True),
    "opensearch": replace(_BASE, extract=False, like_escape=False, limit_required=True, max_limit=10_000, count_wrap=True),
    "nlpcn": replace(_BASE, extract=False, select_functions=False, order_by_agg_expr=False, like_escape=False, limit_required=True, max_limit=10_000),
}
SQL = replace(_BASE, variant=lambda c: _BY_FLAVOR[flavor_of(c)])

_PEM_KEEP = {"*": "{label} 未启用 TLS 时不接受客户端证书"}

KIND = KindDef(
    kind="elasticsearch",
    label="Elasticsearch",
    family="bigdata",
    remote=True,
    dimensions=(
        Dimension("auth", (
            Choice("none", label="未启用认证时"),
            Choice("basic", label="账号口令认证"),
            Choice("api_key", label="API Key 认证"),
            Choice("bearer", label="令牌认证"),
            Choice("kerberos", label="Kerberos 认证"),
            Choice("pki", when=_TLS, label="客户端证书认证", reason="客户端证书（PKI）认证要求启用 TLS"),
        ), "basic"),
        Dimension("sql_flavor", tuple(Choice(v) for v in ("auto", "xpack", "opensearch", "opendistro", "nlpcn")), "auto"),
    ),
    fields=(
        HOSTS,
        FieldDef("path_prefix", "text", label="路径前缀", valid=_prefix_valid),
        *tls_fields(default=False, modes=("full", "ca", "off")),
        FieldDef("client_cert_pem", "pem", when=_TLS, label="客户端证书", rejected=_PEM_KEEP, valid=_cert_valid, limits={"max_len": _MAX_PEM},
                 required=(Need(on(auth="pki"), "客户端证书认证需要客户端证书与私钥"),)),
        FieldDef("client_key_pem", "pem", secret=True, when=_TLS, label="客户端私钥", rejected=_PEM_KEEP, valid=_key_valid,
                 limits={"max_len": _MAX_PEM}, required=(Need(on(auth="pki"), "客户端证书认证需要客户端证书与私钥"),)),
        FieldDef("tls_version", "enum", default="auto", when=_TLS, choices=(Choice("auto"), Choice("1.2")),
                 rejected={"*": "{label} 未启用 TLS 时不接受 tls_version"}),
        FieldDef("username", "text", when=on(auth="basic"), required=(Need(on(auth="basic"), "账号口令认证需要用户名与口令"),),
                 label="用户名"),
        FieldDef("password", "secret", secret=True, label="口令",
                 when=either(on(auth="basic"), on(auth="kerberos", krb_credential="password")),
                 required=(Need(on(auth="basic"), "账号口令认证需要用户名与口令"),
                           Need(on(auth="kerberos", krb_credential="password"), "使用口令取票时需要填写主体的口令"))),
        FieldDef("api_key", "secret", secret=True, when=on(auth="api_key"), label="API Key", valid=_api_key_valid,
                 required=(Need(on(auth="api_key"), "API Key 认证需要填写 API Key（id:key 或编码后的值）"),)),
        FieldDef("token", "secret", secret=True, when=on(auth="bearer"), label="令牌",
                 required=(Need(on(auth="bearer"), "令牌认证需要填写访问令牌"),)),
        *kerberos_fields(when=_KERBEROS, service="HTTP", rejected="未选择 Kerberos 认证时不接受 {key}", auto_service=True),
        FieldDef("time_zone", "tz", default="UTC", label="时区", valid=_tz_valid),
        FieldDef("query_timeout_s", "int", label="查询超时", limits={"min": 10, "max": 3600}),
        # 引擎管理：只由连接测试 / 体检的 connection_updates 写回
        FieldDef("sql_flavor_resolved", "text", managed=True, label="判定的 SQL 风味",
                 valid=lambda value, _l: None if str(value) in FLAVOR_LABELS else "sql_flavor_resolved 取值不合法"),
        FieldDef("server_version", "text", managed=True, label="服务端版本"),
        FieldDef("server_distribution", "text", managed=True, label="服务端发行版"),
        FieldDef("server_mrs_detected", "bool", default=False, managed=True, label="华为 MRS 接口特征"),
        FieldDef("server_cluster_uuid", "text", managed=True, label="已验证的 Elasticsearch 服务标识"),
        FieldDef("sql_cursor_paging", "bool", default=False, managed=True, label="SQL 游标分页"),
        FieldDef("sql_opendistro_format", "text", managed=True, label="已验证的 OpenDistro SQL 请求格式"),
    ),
    port=None,
    sql=SQL,
    caps=Capabilities(schema_levels=0, pseudo_schema=PSEUDO_SCHEMA, sample="traits", statistics=False, parallel_detail=True,
                      real_steps=True, pause="close_socket"),
    allowlist=AllowlistStyle(levels=0, case_sensitive=False, name_chars=r"a-z0-9._\-+:一-鿿",
                             quoted_literal=True, hidden_prefix=".", example="rubiksql_auto_sales_demo_*、cluster_1:index1 或 \"logs-*\"", noun="索引",
                             prefix=f"{PSEUDO_SCHEMA}."),
    steps=("resolve", "ticket", "tcp", "tls", "handshake", "sql", "scope"),
    kerberos_when=(_KERBEROS,),
    tls_when=_TLS,
    tls_verify_modes=("full", "ca", "off"),
    checks=(keytab_principal_check, _client_pair),
    target=_target,
    default_name=_default_name,
    diagnostics={
        "ticket:kerberos_service_missing": "请核对服务主体：标准 Elasticsearch 用 HTTP/_HOST@REALM；FusionInsight 安全模式要填 elasticsearch/hadoop.<REALM 小写>@<REALM>"
                                           "（例如 REALM 是 HADOOP.COM 时填 elasticsearch/hadoop.hadoop.com@HADOOP.COM），表单里有快捷填入。",
        "scope:source_no_fields": "确认索引有数据。MRS Ranger 模式给具体用户授目标索引 read（含所需字段）和 view_index_metadata，"
                                  "勿使用 elasticsearch 组。停用 Ranger 后的用户角色（ACL）模式在 Manager 角色中授索引读权限。",
        "sql:source_permission": "请给账号补上目标索引的 read 与 view_index_metadata 权限；MRS Ranger 模式给具体用户授权，勿使用 elasticsearch 组。"
                                 "停用 Ranger 后的用户角色（ACL）模式检查 Manager 角色和接口鉴权白名单。",
        "tcp": "请确认地址是 Elasticsearch 的 HTTP 端口（只写主机名时缺省 9200，写成 https:// 时缺省 443；9300 是节点间传输端口；FusionInsight 的 EsMaster 24148 关了 HTTP，"
               "请填 EsNode 的端口）以及防火墙放行。",
        "tls": "请确认服务端开了 HTTPS 且端口正确。MRS 3.5.0-ESL 可从完整客户端包上传 ca.crt 并选择「只校验 CA」。",
        "handshake": "请核对认证方式与凭据；测试结果里列出了服务端接受的认证方式（WWW-Authenticate）。",
        "sql": "SQL 接口不可用：确认集群装了 SQL 插件（X-Pack、OpenSearch / OpenDistro SQL 或 NLPchina），探测判错时可手动指定 SQL 风味；"
               "MRS 3.5.0-ESL 使用 opendistro_sql。停用 Ranger 后的用户角色（ACL）模式才使用接口鉴权白名单。",
        "scope": "检查 RubikSQL 中选择的索引名或模式。MRS Ranger 模式给具体用户授目标索引 read 和 view_index_metadata，"
                 "勿使用 elasticsearch 组。停用 Ranger 后的用户角色（ACL）模式检查 Manager 角色的索引读权限。",
    },
)
