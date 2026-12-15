"""Elasticsearch 的错误响应 → :class:`EsError`，以及按状态码、错误类型与风味归到 :data:`FailureKind`。

实测的响应形状（夹具 ``err_*``、``detect_*``、``krb_*``）：

- 标准形状 ``{"error": {"root_cause": […], "type", "reason", …}, "status"}``；``error`` 也可能是**字符串**
  （9.x 的 ``no handler found``、405 ``Incorrect HTTP method``、406）。
- opendistro 是 ``{"error": {"reason", "details", "type"}, "status"}``：``reason`` 多是笼统的「Invalid SQL query」，
  有用的是 ``details``；类型是 Java 类名。**HTTP 状态可能是 200 而正文是错误**（UNION 的 NPE），``Content-Type``
  有时是 ``text/plain``——所以任何状态码都先按 JSON 试解析、看有没有 ``error`` 键。
- nlpcn 的 SQL 错误大多是 500（``null_pointer_exception`` 等），nlpcn 风味下归 sql（交给模型改写）。
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from ..net.errors import AuthRejected, ConnectError, FailureKind, PermissionDenied
from .huawei import MRS_AUTHORIZATION_HINT, MRS_MEMORY_HINT

__all__ = ["EsError", "classify", "is_cursor_invalid", "is_deterministic_sql_error", "is_endpoint_missing",
           "is_heavy_query_error", "is_load_rejection", "is_memory_protection", "is_opaque_sql_failure",
           "is_transient_breaker", "is_transient_error", "is_rate_limited", "parse_error", "MRS_BASIC_PASSWORD_HINT"]

MRS_BASIC_PASSWORD_HINT = (
    "已确认此服务具有 MRS 特征，Basic 密码可能需要填写 esClient.sh encrypt 生成的加密值。"
    "请管理员核对该集群的 Basic 密码要求后更正。"
)

AWS_NETWORK_POLICY_HINT = "请管理员核对该集合的网络访问策略及当前客户端使用的 VPC 终端节点"
AWS_DATA_POLICY_HINT = "请管理员核对 aoss:APIAccessAll 和集合或索引的数据访问策略"
AWS_SIGV4_UNSUPPORTED = "当前产品不支持 AWS IAM 的 SigV4 请求签名"
_AWS_HTTP_ACTION = re.compile(r"\bnot authorized to perform:\s*(es:ESHttp(?:Get|Post|Head|Put|Delete|Patch))\b",
                              re.IGNORECASE)
_UPSTREAM_REFUSED = re.compile(r"\b(?:upstream|backend)\b[^\r\n]{0,80}\bconnection refused\b", re.IGNORECASE)
_QUERY_CLAUSE_LIMIT = frozenset({"too_many_clauses", "too_many_clauses_exception", "too_many_nested_clauses"})

_SQL_TYPES = frozenset({
    "verification_exception", "parsing_exception", "sql_illegal_argument_exception", "illegal_argument_exception",
    "index_not_found_exception", "planning_exception", "ql_illegal_argument_exception", "invalid_argument_exception",
    "mapping_exception", "x_content_parse_exception", "action_request_validation_exception", "query_shard_exception",
    "parse_exception", "number_format_exception", "arithmetic_exception",
    # opendistro（Java 类名）
    "semanticcheckexception", "syntaxanalysisexception", "sqlfeaturenotsupportedexception", "expressionevaluationexception",
    "semanticanalysisexception", "indexnotfoundexception", "sqlparseexception", "verificationexception",
}) | _QUERY_CLAUSE_LIMIT
#: nlpcn 的 SQL 错误多是 500，下面这些类型在 nlpcn 风味下是「SQL 写法不被支持」，不是服务端故障
_NLPCN_SQL_TYPES = frozenset({
    "null_pointer_exception", "sql_parse_exception", "parser_exception", "class_cast_exception",
    "index_out_of_bounds_exception", "parse_exception", "illegal_state_exception", "unsupported_operation_exception",
})
#: opendistro 的 200 / 500 错误正文（legacy 引擎的 NPE 等）
_OPENDISTRO_SQL_TYPES = frozenset({"nullpointerexception", "searchphaseexecutionexception", "illegalargumentexception",
                                   "unsupportedoperationexception", "classcastexception"})
_BUSY_TYPES = frozenset({"es_rejected_execution_exception", "circuit_breaking_exception", "too_many_requests",
                         "rate_limited_exception", "rate_limiting_exception"})
_RATE_LIMIT_TYPES = frozenset({"too_many_requests", "rate_limited_exception", "rate_limiting_exception",
                               "rate_limiter_exception", "rate_limiter_rejected_exception"})
_TIMEOUT_TYPES = frozenset({"timeout_exception", "elasticsearch_timeout_exception", "receive_timeout_transport_exception",
                            "task_cancelled_exception"})
_CURSOR_TYPES = frozenset({"search_context_missing_exception"})
_SCROLL_CONTEXT_LIMIT = re.compile(r"search\.max_open_scroll_context|too many (?:open )?scroll contexts", re.IGNORECASE)
_SECURITY_TYPES = frozenset({"security_exception", "securityexception", "opensearchsecurityexception",
                             "elasticsearchsecurityexception"})
_ACTION = re.compile(r"\[((?:indices|cluster):[a-zA-Z0-9_:/\*-]{1,120})\]")
_ACTION_DENIED = re.compile(
    r"(?:no permissions for\s*\[|could not do action\s*\[|action\s*\[[^\]\n]+\]\s+is unauthorized)", re.IGNORECASE,
)
_MRS_ACL_RESERVED_KEYWORDS = (
    "_analyze", "_cat", "_nodes", "_tasks", "_mget", "_bulk", "_reindex", "_termvectors", "_mtermvectors",
    "_update", "_open", "_close", "_shrink", "_split", "_rollover", "_mapping", "_aliases", "_alias",
    "_settings", "_block", "_stats", "_segments", "_recovery", "_flush", "_refresh", "_forcemerge",
    "_snapshot", "_clone", "_scripts", "_msearch", "_count", "_validate", "_explain",
)


def mrs_acl_reserved_keyword(index_name: str | None) -> str | None:
    """Return the first MRS ACL reserved keyword embedded in an index name, if any."""
    if not index_name:
        return None
    lowered = index_name.lower()
    for kw in _MRS_ACL_RESERVED_KEYWORDS:
        if kw in lowered:
            return kw
    return None


_ACL_OWNER_ERROR = re.compile(
    r"permission information for user\s*\[[^\]\n]{0,200}\]\s+is exception\s*,\s*index\s*\[", re.IGNORECASE,
)
_RATE_LIMIT_REASON = re.compile(
    r"\btoo many requests\b|\breach request limit\b|"
    r"\brate[._ -]limiter(?:\.[a-z0-9_]+)*\b[^\n]{0,200}\b(?:exceeded|rejected|throttled)\b|"
    r"\b(?:rate limit|request rate|qps)\b[^\n]{0,100}\b(?:exceeded|rejected|throttled)\b|"
    r"(?:请求|访问)(?:频率|次数)(?:已)?(?:超过|超出)|请求过于频繁|触发限流|限流拒绝", re.IGNORECASE,
)
_ERROR_TYPE = re.compile(r"[A-Za-z0-9._-]{1,100}(?:exception|error)", re.IGNORECASE)
_MISSING_COLUMN = re.compile(r"\bunknown (?:column|field) \[([\w.\-]{1,120})\]", re.IGNORECASE)
_UNKNOWN_FUNCTION = re.compile(r"\b(?:unknown|unsupported|cannot find) function\s*\[?([A-Za-z_][A-Za-z0-9_]{0,100})", re.IGNORECASE)
_COMPARISON_TYPE_MISMATCH = re.compile(
    r"(?P<operator>>=|<=|<>|!=|=|>|<)\s+function expected\s+\{(?P<expected>[^{}]{1,1800})\},"
    r"\s*but get\s*\[(?P<left>[A-Z]+)\s*,\s*(?P<right>[A-Z]+)\]",
)
_EXPRESSION_TYPES = frozenset({"BYTE", "SHORT", "INTEGER", "LONG", "FLOAT", "DOUBLE", "BOOLEAN", "STRING",
                               "TIMESTAMP", "DATE", "TIME", "DATETIME", "INTERVAL", "STRUCT", "ARRAY"})
_WINDOW_LIMIT = re.compile(r"less than or equal to:\s*\[?(\d{1,12})", re.IGNORECASE)
_RESULT_WINDOW = re.compile(
    r"(?:^|(?<=IllegalArgumentException: ))result window is too large, from \+ size must be less than or equal to:\s*"
    r"\[(\d{1,12})\]\s+but was\s+\[(\d{1,12})\]", re.IGNORECASE,
)
_BUCKET_LIMIT = re.compile(r"(?:must be less than or equal to:|limit of|search\.max_buckets[^\d]{0,20})\s*\[?(\d{1,12})", re.IGNORECASE)
_BUCKET_FAILURE = re.compile(r"\b(?:too[_ ]many[_ ]buckets(?:_exception)?|search\.max_buckets)\b", re.IGNORECASE)
_PRESSURE = re.compile(r"pressure too high.*circuit break", re.IGNORECASE)
_HEAVY_REASON = re.compile(
    r"cancel cause by global time limit|isolat(?:or|ion).*(?:cancel|limit)|"
    r"trying to create too many buckets|search\.max_buckets|too_many_buckets|"
    r"result window is too large|max_result_window", re.IGNORECASE,
)
_BREAKER_LIMIT_TEXT = re.compile(r"memory circuit is broken|data too large", re.IGNORECASE)
_BREAKER_CAUSE_TEXT = re.compile(r"\bcircuit[_ ]?breaking[_ ]?exception\b", re.IGNORECASE)
_PERMANENT_BREAKER_TEXT = re.compile(r"""\bdurability\b[\s"':=]+permanent\b""", re.IGNORECASE)
_MEMORY_FUSE_REASON = re.compile(
    r"\b(?:memory[_ -]fuse|memory[_ -]protect(?:ion)?)\b|内存熔断|内存保护", re.IGNORECASE,
)
_FIXED_SQL_CAUSE = re.compile(
    r"Text fields are not optimi[sz]ed for operations that require per-document field data|"
    r"fielddata=true on \[[^\]\r\n]+\]|"
    r"\b(?:unknown|cannot resolve|can't resolve) (?:field|column|function)\b|"
    r"\b(?:IllegalArgumentException|UnsupportedOperationException|ClassCastException|"
    r"ExpressionEvaluationException|SemanticCheckException|SyntaxAnalysisException|"
    r"SemanticAnalysisException|SqlParseException|VerificationException|ParsingException)\b|"
    r"\b(?:parse error|syntax error|type mismatch|type conflict)\b",
    re.IGNORECASE,
)


class EsTlsHandshakeError(ConnectError):
    summary: str
    hint: str

    def __init__(self) -> None:
        self.diagnostic = self.summary + self.hint
        super().__init__(self.diagnostic)


class EsTlsPeerClosed(EsTlsHandshakeError):
    """The peer closed the socket during the TLS handshake."""

    summary = "Elasticsearch TLS 握手，未收到 HTTP 响应。对端在握手时断开了连接。"
    hint = "请核对 Elasticsearch 的 HTTPS 端口、网关是否放行该地址，以及转发是否稳定。"


class EsPlaintextPeerClosed(ConnectError):
    """A configured HTTP connection was closed during the first request."""


class EsTlsHandshakeTimeout(EsTlsHandshakeError):
    summary = "Elasticsearch TLS 握手超时，未收到 HTTP 响应。"
    hint = "请核对 HTTPS 端口、网关连接超时和网络延迟。"


class EsTlsHostnameMismatch(EsTlsHandshakeError):
    """OpenSSL rejected the configured host against the server certificate."""

    summary = "Elasticsearch TLS 主机名或 IP 与服务端证书不匹配。未收到 HTTP 响应。"
    hint = "请填入证书中的主机名或 IP，或请管理员给当前地址签发匹配的证书。"


class EsTlsClientCertificateRequired(EsTlsHandshakeError):
    summary = "Elasticsearch TLS 握手，未收到 HTTP 响应。服务端要求客户端证书。"
    hint = "请上传配对的客户端证书和私钥，并确认网关信任该证书的签发方。"


def is_client_certificate_alert(error: BaseException) -> bool:
    """Recognize the OpenSSL alert, including when urllib3 wraps it."""
    details = str(error).upper()
    return any(code in details for code in ("TLSV13_ALERT_CERTIFICATE_REQUIRED", "PEER_DID_NOT_RETURN_A_CERTIFICATE"))


class EsAuthRejected(AuthRejected):
    """A server authentication refusal with an already formatted public diagnostic."""


class EsPermissionDenied(PermissionDenied):
    """A SQL discovery refusal with an already formatted public diagnostic."""


class EsSqlProbeNetworkError(ConnectError):
    """A SQL endpoint could not be verified because its HTTP response was lost."""

    def __init__(self, diagnostic: str, *, timed_out: bool) -> None:
        self.diagnostic = diagnostic
        self.timed_out = timed_out
        super().__init__(diagnostic)


class EsNodeIdentityRejected(PermissionDenied):
    """An endpoint that cannot receive business requests for this service."""


def _comparison_type_feedback(error: EsError) -> str | None:
    """Expose only a recognized operator/type signature, never backend values."""
    if "expressionevaluationexception" not in error.kinds():
        return None
    match = _COMPARISON_TYPE_MISMATCH.search(" ".join((error.reason, error.details or "")))
    if match is None:
        return None
    left, right = match["left"], match["right"]
    if left == right or left not in _EXPRESSION_TYPES or right not in _EXPRESSION_TYPES:
        return None
    expected = set(re.findall(r"\[([A-Z]+)\s*,\s*([A-Z]+)\]", match["expected"]))
    temporal = next((kind for kind in (left, right) if kind in {"TIMESTAMP", "DATE", "TIME", "DATETIME"}), None)
    target = temporal or left
    if (target, target) not in expected:
        return None
    result = (f"比较运算 {match['operator']} 的实际参数类型为 {left}/{right}。"
              f"服务端支持同类型比较 {target}/{target}，请按原查询含义显式构造同类型字面量")
    if target == "TIMESTAMP" and error.flavor in {"opendistro", "opensearch"}:
        result += ("。该 SQL 插件支持 TIMESTAMP('yyyy-MM-dd HH:mm:ss')。"
                   "北京时间范围须先换算成 UTC，保留原 UTC 起止边界，不要仅改变显示时区")
    return result


def diagnostic(stage: str, method: str, path: str, *, status: int | None = None,
               error: BaseException | None = None, setting: str = "", mrs_basic: bool = False,
               mrs_detected: bool = False) -> str:
    """公共诊断只输出受控文字、请求路径、错误类型和权限名。正文可能含 SQL 值、账号或凭据。"""
    head = f"Elasticsearch {stage}，{method} {path}"
    head += f"，HTTP {status}" if status is not None else "，未收到 HTTP 响应"
    if error is None:
        return head
    kind = None
    action = None
    if isinstance(error, EsError):
        body_status = error.body_status
        if status is not None and body_status is not None and 400 <= body_status <= 599 and body_status != status:
            head += f"，响应正文状态 {body_status}"
        code = error.status
        kind = error.root_cause_type or error.type
        description = " ".join((error.reason, error.details or ""))
        action = _ACTION.search(description)
        missing_column = _MISSING_COLUMN.search(description)
        unknown_function = _UNKNOWN_FUNCTION.search(description)
        comparison_feedback = _comparison_type_feedback(error)
        kinds = error.kinds()
        if error.access_refusal == "network_policy":
            reason = f"AWS OpenSearch Serverless 的网络策略拒绝访问。{AWS_NETWORK_POLICY_HINT}。{AWS_SIGV4_UNSUPPORTED}"
            setting = ""
        elif error.access_refusal == "data_policy":
            reason = f"AWS OpenSearch Serverless 的数据访问策略拒绝请求。{AWS_DATA_POLICY_HINT}。{AWS_SIGV4_UNSUPPORTED}"
            setting = ""
        elif error.access_refusal == "iam":
            reason = f"AWS OpenSearch 拒绝请求。{AWS_SIGV4_UNSUPPORTED}。请核对 AWS 域访问策略和签名要求"
            aws_action = _AWS_HTTP_ACTION.search(error.reason)
            setting = aws_action[1] if aws_action else ""
        elif code == 410 and "api_not_available_exception" in kinds:
            reason = "当前 Serverless 部署不提供这个接口。请核对该部署支持的 API"
            setting = ""
        elif kinds & {"index_closed_exception", "indexclosedexception"}:
            reason = "目标索引已关闭。请核对索引状态或从白名单移除"
            setting = ""
        elif kinds & {"index_not_found_exception", "indexnotfoundexception"}:
            reason = "服务端看不到目标索引。请核对索引、别名或数据流名称，以及当前账号的范围"
        elif kind == "unexpected_response":
            reason = "返回的 JSON 缺少该接口所需字段。请核对 SQL 插件版本和代理响应格式"
        elif kind == "partial_shard_response":
            reason = "搜索有分片失败，返回结果不完整。请核对索引分片状态和查询日志"
            setting = "search.default_allow_partial_results"
        elif kind == "partial_node_stats":
            reason = "部分节点没有返回负载计数，继续执行 SQL"
        elif kind == "unexpected_node_stats":
            reason = "响应没有可用的节点负载计数，继续执行 SQL。请核对代理响应格式"
        elif is_cursor_invalid(error):
            reason = "SQL 游标已失效。请核对服务端游标有效期"
        elif code == 401:
            reason = "服务端要求认证或拒绝了凭据。请核对连接使用的认证方式、账号或 Kerberos 票据"
            if error.reason.lower().strip().startswith("missing authentication credentials"):
                # Echo a fixed recognized marker only, never the rest of a
                # server reason (which may contain request paths or secrets).
                reason = "服务端未收到认证凭据（missing authentication credentials）。请先选择服务端接受的认证方式"
            setting = ""
            if mrs_basic:
                reason += f"。{MRS_BASIC_PASSWORD_HINT}当前凭据已停止重试"
        elif _PRESSURE.search(error.reason):
            reason = "服务端压力保护拒绝请求。请减少同时执行的请求数"
            setting = ""
        elif _ACL_OWNER_ERROR.search(" ".join((error.reason, error.details or ""))):
            reason = ("服务端无法读取索引的属主或账号权限信息。" + MRS_AUTHORIZATION_HINT
                      + "确认使用 ACL 模式后，请管理员核对 ZooKeeper 中该索引的属主信息，必要时使用同步索引属组信息工具")
            setting = "/elasticsearch/indexes/<索引名>"
        elif is_permission_denied(error):
            reason = "服务端拒绝当前账号访问。请核对账号角色、当前鉴权模式、请求索引读取权限和网关访问策略"
            if "could not do action" in " ".join((error.reason, error.details or "")).lower():
                reason = "服务端拒绝当前账号访问。请核对缺少的动作权限。" + MRS_AUTHORIZATION_HINT
            elif mrs_basic or mrs_detected:
                reason += "。" + MRS_AUTHORIZATION_HINT
            reserved_kw = mrs_acl_reserved_keyword(error.index)
            if reserved_kw:
                reason += f"（若为 MRS ACL 鉴权模式，索引名含保留关键字 {reserved_kw} 也会导致鉴权拒绝）"
        elif is_jdbc_format_unavailable(error):
            reason = "服务端拒绝 JDBC 输出格式。请核对 SQL 插件支持的返回格式"
            setting = "SQL 接口的 format 参数"
        elif is_jdbc_date_conversion_error(error):
            reason = "SQL 插件在生成 JDBC 结果时无法转换日期。请核对该索引的日期字段格式是否受插件支持"
            setting = "索引 mapping 中日期字段的 format"
        elif is_sql_duplicate_field_error(error):
            reason = "SQL 插件处理字段时发现重名。请核对索引或别名下的字段映射，并给查询中的同名列使用不同别名"
            setting = "索引 _mapping 和 SQL SELECT 列别名"
        elif error.scroll_context_limit:
            reason = "服务端达到滚动查询的并发上限。请减少并发查询或等待已有滚动查询关闭"
            setting = "search.max_open_scroll_context"
        elif error.upstream_connection_refused:
            reason = "网关连接 Elasticsearch 后端时被拒绝。请管理员核对网关上游地址、端口及后端服务的监听状态"
            setting = "网关的 Elasticsearch 上游配置"
        elif "_source is disabled" in description.lower():
            reason = "目标索引在映射中禁用了 _source 字段，无法读取原始明细行；仅支持 COUNT(*) 或基于 doc_values 字段的聚合查询"
            setting = "索引 _mapping 的 _source.enabled"
        elif is_opaque_sql_failure(error):
            reason = ("集群在负载下拒绝了查询，可能是搜索队列已满或请求内存保护触发。"
                      "请稍后再试、缩小时间范围或索引范围，或请管理员检查 search 线程池队列和 "
                      "indices.breaker.request.limit")
            if getattr(error, "recovery_exhausted", False):
                reason = "本次自动恢复等待已结束。" + reason
            evidence = getattr(error, "load_evidence", ())
            if "search_queue" in evidence:
                reason += "。本次观察到搜索队列拒绝计数增加"
            if "request_breaker" in evidence:
                reason += "。本次观察到请求内存保护触发计数增加"
            setting = ""
        elif is_endpoint_missing(error):
            reason = "服务端未提供此路径或方法。请核对插件、版本和代理路径前缀"
        elif error.request_size_setting:
            reason = "请求超过服务端或代理允许的大小"
            setting = error.request_size_setting
        elif is_memory_protection(error):
            if getattr(error, "recovery_exhausted", False):
                reason = "本次自动恢复等待已结束，集群处于内存保护，请求未能完成。请稍后再试、缩小查询范围，或请管理员核对集群堆内存与内存保护上限"
            else:
                reason = "集群处于内存保护，当前请求被拒绝；压力解除后将自动重试，持续失败时请缩小查询范围或核对内存保护上限"
            reason += "。" + MRS_MEMORY_HINT
            setting = "indices.breaker.total.limit / indices.breaker.total.use_real_memory"
        elif "circuit_breaking_exception" in kinds or code == 507 and error.reason == "Memory circuit is broken.":
            reason = "服务端达到内存保护上限。请缩小查询范围或减少聚合桶数。" + MRS_MEMORY_HINT
            setting = "indices.breaker.total.limit"
        elif is_rate_limited(error):
            reason = "服务端限流拒绝请求。请核对集群和客户端的请求频率上限，或减少同时执行的读取"
            setting = ("max_concurrent_search" if re.search(r"\bmax_concurrent_search\b", description, re.IGNORECASE)
                       else "rate.limiter.enable、rate.limiter.node.max_qps、rate.limiter.client.max_qps 和 thread_pool.search.queue_size")
        elif code == 429 or kinds & _BUSY_TYPES:
            reason = "服务端限流或读任务队列已满。请降低同时执行的请求数"
            setting = "thread_pool.search.queue_size"
        elif "task_cancelled_exception" in kinds:
            reason = "服务端取消了查询。请核对查询耗时和服务端的超时或查询隔离策略"
            setting = "search.default_search_timeout"
        elif code in (408, 504) or kinds & _TIMEOUT_TYPES:
            reason = "服务端执行超时。请核对查询耗时和请求超时设置"
        elif kind in {"non_json_response", "empty_response", "truncated_json_response"}:
            reason = "收到 HTML 或其他非 JSON 内容。请核对反向代理、登录跳转和路径前缀"
        elif missing_column:
            reason = f"服务端找不到字段 {missing_column[1]}。请核对该索引中当前账号可见的字段"
        elif unknown_function:
            reason = f"当前 SQL 插件不支持函数 {unknown_function[1]}。请按该插件支持的函数改写同一查询"
        elif comparison_feedback:
            reason = comparison_feedback
            setting = ""
        elif is_expensive_query_disabled(error):
            reason = "服务端禁止此类高开销查询。请收紧通配或模糊条件，或请管理员核对搜索限制"
            setting = "search.allow_expensive_queries"
        elif kinds & _QUERY_CLAUSE_LIMIT:
            reason = "服务端拒绝了展开后条件过多的查询。请减少 OR、IN 或通配展开的条件；请管理员核对当前版本的搜索子句上限"
            setting = "旧版本的 indices.query.bool.max_clause_count，或新版 search 线程池和 JVM 堆大小"
        elif error.bucket_limit_exceeded:
            limit = f" {error.bucket_limit}" if error.bucket_limit is not None else ""
            reason = f"聚合桶数超过服务端限制{limit}。请减少聚合范围或分批执行并合并完整结果"
            setting = "search.max_buckets"
        elif error.result_window is not None:
            maximum, _ = error.result_window
            reason = f"查询范围超过索引的结果窗口 {maximum}。请保持筛选与排序语义，改用服务端支持的分页方式"
            setting = "index.max_result_window"
        elif "max_result_window" in error.reason.lower() or "result window is too large" in error.reason.lower():
            limit = _WINDOW_LIMIT.search(error.reason)
            reason = "查询范围超过索引的结果窗口" + (f" {limit[1]}" if limit else "") + "。请保持筛选与排序语义，改用服务端支持的分页方式"
            setting = "index.max_result_window"
        elif is_deterministic_sql_error(error):
            description = " ".join((error.reason, error.details or "")).lower()
            if "use doc values instead" in description or ("doc_values" in description and "disabled" in description):
                reason = "该字段禁用了 doc_values，不能用于分组、排序或聚合。请根据字段映射改写同一问题的 SQL"
            elif "text fields are not" in description or "fielddata=true on" in description:
                reason = "该字段是 text 全文字段，当前映射未允许它用于分组、排序或聚合。请根据字段映射改写同一问题的 SQL"
            elif any(value in description for value in ("parse", "syntax")):
                reason = "当前 SQL 插件无法解析这条 SQL。请根据服务端支持的语法改写同一查询"
            elif any(value in description for value in ("classcast", "type mismatch", "type conflict", "expressionevaluation")):
                reason = "查询表达式的字段或参数类型不匹配。请按实际映射和插件支持的类型转换改写同一查询"
            else:
                reason = "查询包含当前 SQL 插件不支持的参数或操作。请根据该固定原因改写同一查询"
            setting = ""
        elif code == 400:
            reason = "服务端拒绝请求格式或查询参数。请核对接口版本、选用的 SQL 插件和查询限制"
        elif 300 <= code < 400:
            reason = "服务端返回了跳转。请核对代理路径和认证入口"
        else:
            reason = "服务端返回错误。请管理员按请求路径和状态定位服务日志"
    elif isinstance(error, AuthRejected):
        reason = "服务端拒绝认证，已停止使用当前凭据。请核对账号、密码或 Kerberos 票据后再试"
        setting = ""
        if mrs_basic:
            reason += f"。{MRS_BASIC_PASSWORD_HINT}"
    elif isinstance(error, TimeoutError):
        reason = "等待服务端响应超时。请核对请求超时和服务端负载"
        setting = ""
    else:
        reason = "未能建立或保持 HTTP 连接。请核对地址、网络和 TLS 配置"
        setting = ""
    if kind and (_ERROR_TYPE.fullmatch(kind) or kind in {"non_json_response", "unexpected_response", "partial_shard_response",
                                                       "empty_response", "truncated_json_response"}):
        head += f"（{kind}）"
    if action and isinstance(error, EsError) and error.status != 401 and is_permission_denied(error) and not error.access_refusal:
        setting = action[1]
    return f"{head}。{reason.rstrip('。')}。" + (f"请核对权限或设置 {setting}。" if setting else "")


class EsError(Exception):
    """一次失败的 Elasticsearch 响应。``status`` 是 HTTP 状态（200 也可能是错误正文）。"""

    def __init__(
        self,
        status: int,
        reason: str,
        *,
        type: str | None = None,  # noqa: A002 —— ES 响应里就叫 type
        root_cause_type: str | None = None,
        index: str | None = None,
        details: str | None = None,
        www_authenticate: str | None = None,
        flavor: str | None = None,
        error_types: frozenset[str] = frozenset(),
        body_status: int | None = None,
        breaker_durabilities: frozenset[str] = frozenset(),
        server_reasons: tuple[str, ...] = (),
        access_refusal: str | None = None,
    ) -> None:
        self.status = status
        self.mrs_service_unavailable = False
        self.type = type
        self.reason = reason
        self.root_cause_type = root_cause_type
        self.index = index
        self.details = details
        self.www_authenticate = www_authenticate
        self.flavor = flavor
        self.error_types = error_types
        self.body_status = body_status
        self.breaker_durabilities = breaker_durabilities
        self.access_refusal = access_refusal
        reasons = tuple(value for value in (reason, details, *server_reasons) if isinstance(value, str))
        self.upstream_connection_refused = status in (500, 502, 503) and any(_UPSTREAM_REFUSED.search(value) for value in reasons)
        self.scroll_context_limit = any(_SCROLL_CONTEXT_LIMIT.search(value) for value in reasons)
        self.verified_bucket_limit: int | None = None
        bucket_reasons = tuple(value for value in reasons if _BUCKET_FAILURE.search(value))
        typed_bucket_limit = "too_many_buckets_exception" in self.kinds()
        self.bucket_limit_exceeded = typed_bucket_limit or status in (400, 500) and bool(bucket_reasons)
        bucket_limits = {
            int(match[1])
            for value in (reasons if typed_bucket_limit else bucket_reasons)
            for match in _BUCKET_LIMIT.finditer(value)
        }
        self.bucket_limit = next(iter(bucket_limits)) if len(bucket_limits) == 1 else None
        bounds = {
            (int(match[1]), int(match[2]))
            for value in reasons
            for match in _RESULT_WINDOW.finditer(value)
        }
        maximum, attempted = next(iter(bounds)) if len(bounds) == 1 else (0, 0)
        self.result_window = (maximum, attempted) if status in (400, 500) and 0 < maximum < attempted else None
        self.scroll_fallback_reason: str | None = None
        self.diagnostic: str | None = None
        super().__init__(self.message)

    def __str__(self) -> str:
        return self.diagnostic or self.message

    @property
    def request_size_setting(self) -> str | None:
        if self.status == 400 and "too_long_http_line_exception" in self.kinds():
            return "http.max_initial_line_length"
        return {413: "http.max_content_length", 414: "http.max_initial_line_length",
                431: "http.max_header_size"}.get(self.status)

    @property
    def message(self) -> str:
        """给人和模型看的一句：类型 + 原因（opendistro 用 details）。"""
        text = self.details if self.details and (not self.reason or self.reason.lower().startswith(("invalid sql", "there was internal"))) else self.reason
        text = " ".join(str(text or "").split())
        head = f"Elasticsearch {self.status}"
        kind = self.root_cause_type or self.type
        if kind:
            head += f" {kind}"
        return f"{head}: {text[:600]}" if text else head

    def kinds(self) -> set[str]:
        return {t.lower() for t in (self.type, self.root_cause_type, *self.error_types) if t}

    @property
    def recovery(self) -> str | None:
        """A caller may reduce/split expensive work; transport only retries transient failures."""
        if getattr(self, "cursor_ambiguous", False):
            return "restart_query"
        if is_permission_denied(self) or self.status == 401:
            return None
        if is_heavy_query_error(self):
            return "reduce_request"
        return "retry_request" if is_transient_error(self) else None


def _error_types(error: Mapping[str, Any]) -> frozenset[str]:
    """Nested shard/caused_by errors can carry the actual rejection type."""
    found: set[str] = set()
    pending: list[Any] = [error]
    while pending:
        item = pending.pop()
        if isinstance(item, Mapping):
            if isinstance(item.get("type"), str):
                found.add(item["type"].lower())
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return frozenset(found)


def _breaker_durabilities(error: Mapping[str, Any]) -> frozenset[str]:
    """Read only metadata attached to typed ES breaker objects, never reason text.

    ES 7.10.2 CircuitBreakingException.metadataToXContent emits durability.
    Missing/unknown markers and any PERMANENT cause remain conservative.
    """
    found: set[str] = set()
    pending: list[Any] = [error]
    while pending:
        item = pending.pop()
        if isinstance(item, Mapping):
            if str(item.get("type") or "").lower() == "circuit_breaking_exception":
                value = item.get("durability")
                marker = value.upper() if isinstance(value, str) else "UNKNOWN"
                found.add(marker if marker in {"TRANSIENT", "PERMANENT"} else "UNKNOWN")
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return frozenset(found)


def _server_reasons(error: Mapping[str, Any]) -> tuple[str, ...]:
    reasons: list[str] = []
    pending: list[Any] = [error]
    while pending:
        item = pending.pop()
        if isinstance(item, Mapping):
            for key in ("reason", "details"):
                value = item.get(key)
                if isinstance(value, str):
                    reasons.append(value)
                elif key == "reason" and isinstance(value, Mapping):
                    pending.append(value)
            pending.extend(item.get(key) for key in ("root_cause", "caused_by", "failed_shards"))
        elif isinstance(item, list):
            pending.extend(item)
    return tuple(reasons)


def _header(headers: Mapping[str, Any] | None, name: str) -> str | None:
    if not headers:
        return None
    for key, value in headers.items():
        if str(key).lower() == name.lower():
            return str(value)
    return None


def aws_policy_refusal(status: int, headers: Mapping[str, Any] | None) -> str | None:
    hint = (_header(headers, "x-aoss-response-hint") or "").strip().lower()
    return {(401, "x01:network-policy-deny"): "network_policy",
            (403, "x01:gw-helper-deny"): "data_policy"}.get((status, hint))


def parse_error(status: int, body: Any, headers: Mapping[str, Any] | None = None, *, text: str = "",
                flavor: str | None = None) -> EsError | None:
    """一个响应若是错误就返回 :class:`EsError`，否则 None。``body`` 是已解析的 JSON（解析失败为 None）。"""
    if body is None and text:
        try:
            body = json.loads(text)
        except ValueError:
            body = None
    policy = aws_policy_refusal(status, headers)
    context = {"www_authenticate": _header(headers, "WWW-Authenticate"), "flavor": flavor}
    if not policy and status == 403 and isinstance(body, Mapping) and isinstance(message := body.get("Message"), str):
        if match := _AWS_HTTP_ACTION.search(message):
            return EsError(status, match[0], access_refusal="iam", **context)
    if isinstance(body, Mapping) and "error" in body:
        error = body["error"]
        body_code = body.get("status")
        body_code = int(body_code) if isinstance(body_code, int) and not isinstance(body_code, bool) else None
        code = body_code if body_code is not None else status
        if status >= 300:
            code = status
        if isinstance(error, str):
            return EsError(code, error, body_status=body_code, access_refusal=policy, **context)
        if isinstance(error, Mapping):
            causes = error.get("root_cause") or []
            first = causes[0] if isinstance(causes, list) and causes and isinstance(causes[0], Mapping) else {}
            reason = str(first.get("reason") or error.get("reason") or error.get("message") or "")
            if body_code is None:
                nested_code = error.get("status", error.get("code"))
                if type(nested_code) is int and nested_code in (401, 403, 408, 429, 500, 502, 503, 504):
                    body_code = nested_code
                    if status < 300:
                        code = nested_code
            if error.get("caused_by") and isinstance(error["caused_by"], Mapping) and not first:
                reason = reason or str(error["caused_by"].get("reason") or "")
            index = first.get("index") or error.get("index")
            details = error.get("details")
            return EsError(code, reason, type=str(error.get("type") or "") or None,
                           root_cause_type=str(first.get("type") or "") or None, index=str(index) if index else None,
                           details=str(details) if details else None, error_types=_error_types(error), body_status=body_code,
                           breaker_durabilities=_breaker_durabilities(error), server_reasons=_server_reasons(error),
                           access_refusal=policy, **context)
        # Several gateways use error=true + message rather than an ES error object.
        if error:
            return EsError(code, str(body.get("message") or body.get("reason") or "服务端拒绝请求"),
                           body_status=body_code, access_refusal=policy, **context)
    if status >= 300:
        snippet = text or (json.dumps(body, ensure_ascii=False) if body is not None else "")
        if isinstance(body, Mapping):
            reason = body.get("reason") or body.get("message") or ""
            kind = body.get("type")
            return EsError(status, str(reason)[:600], type=kind if isinstance(kind, str) else None,
                           access_refusal=policy, **context)
        return EsError(status, " ".join(snippet.split())[:300],
                       type="non_json_response" if body is None and text.strip() and text.strip() != "null" else None,
                       access_refusal=policy, **context)
    return None


def is_endpoint_missing(err: EsError) -> bool:
    """「这个接口不存在」的三种真实样子（风味不对或插件没装）。"""
    reason = (err.reason or "").lower()
    kinds = err.kinds()
    if err.status == 410 and "api_not_available_exception" in kinds:
        return True
    if err.status in (404, 405, 406) and "index_not_found_exception" not in kinds:
        return True
    if "no handler found" in reason or "incorrect http method" in reason:
        return True
    return "invalid_index_name_exception" in err.kinds() and "must not start with '_'" in reason


_JDBC_FORMAT = re.compile(
    r"\bjdbc\b(?:\s+(?:output|result|response))?\s+format\b|"
    r"\bformat\b(?:\s+parameter)?[\s=:\[\"'`]+jdbc\b|jdbc\s*(?:输出|返回)?格式", re.IGNORECASE)
_FORMAT_REFUSAL = re.compile(
    r"\b(?:unsupported|unavailable|invalid|unknown|not\s+(?:supported|available|allowed))\b|不支持|不可用|不接受",
    re.IGNORECASE)


def is_jdbc_format_unavailable(err: EsError) -> bool:
    """Require a format refusal, not merely a SQL validation error with status 400."""
    return (err.status in (400, 406, 415) and not is_permission_denied(err)
            and any(_JDBC_FORMAT.search(part) and _FORMAT_REFUSAL.search(part)
                    for part in (err.reason, err.details or "")))


def is_jdbc_date_conversion_error(err: EsError) -> bool:
    """The legacy SQL formatter cannot convert a date from the native search result."""
    if (err.flavor not in {"opendistro", "opensearch"} or err.status != 500
            or "illegalstateexception" not in err.kinds() or is_permission_denied(err)):
        return False
    return any("exprtimestampvalue" in part.lower() and "unsupported date format" in part.lower()
               for part in (err.reason, err.details or ""))


def is_sql_duplicate_field_error(err: EsError) -> bool:
    """Legacy SQL can report a deterministic field collision as HTTP 503."""
    return (err.flavor in {"opendistro", "opensearch"} and err.status in (500, 503)
            and any(kind.rsplit(".", 1)[-1] == "illegalstateexception" for kind in err.kinds())
            and not is_permission_denied(err)
            and any(re.search(r"(?:^|IllegalStateException:\s*)Duplicate key\s+\S", part, re.IGNORECASE)
                    for part in (err.reason.strip(), (err.details or "").strip())))


def is_cursor_invalid(err: EsError) -> bool:
    """坏 cursor（9.4 400 illegal_argument / 7.10 500 sql_illegal_argument，原因里提到 cursor）与已关闭的 cursor（404）。"""
    if err.kinds() & _CURSOR_TYPES:
        return True
    return "cursor" in (err.reason or "").lower() and bool(err.kinds() & {"illegal_argument_exception", "sql_illegal_argument_exception"})


def is_permission_denied(err: EsError) -> bool:
    """SQL 插件可能用 HTTP 500/503 和标准权限原因包装授权失败。"""
    # Tencent's pressure protector uses HTTP 403 status_exception, not an ACL denial.
    if _PRESSURE.search(" ".join((err.reason, err.details or ""))):
        return False
    if err.status == 403 or err.body_status == 403 or any(kind.rsplit(".", 1)[-1] in _SECURITY_TYPES for kind in err.kinds()):
        return True
    description = " ".join((err.reason, err.details or ""))
    return bool(_ACTION_DENIED.search(description) or _ACL_OWNER_ERROR.search(description))


def is_rate_limited(err: EsError) -> bool:
    """只用明确限流状态或错误证据，不把未知的成功正文当作限流。"""
    if err.status == 401 or is_permission_denied(err):
        return False
    if err.kinds() & _RATE_LIMIT_TYPES or err.status == 429 and "circuit_breaking_exception" not in err.kinds():
        return True
    if err.kinds() & _SQL_TYPES or err.flavor == "nlpcn" and err.kinds() & _NLPCN_SQL_TYPES:
        return False
    if err.mrs_service_unavailable and not is_memory_protection(err):
        return True
    return bool(_RATE_LIMIT_REASON.search(" ".join((err.reason, err.details or ""))))


def is_rejected_work(err: EsError) -> bool:
    """A rate limiter or a native queue rejected the request before executing it."""
    return is_rate_limited(err) or ("es_rejected_execution_exception" in err.kinds()
                                    and not is_auth_rejected(err) and not is_permission_denied(err))


def is_heavy_query_error(err: BaseException) -> bool:
    """Deterministic query limits must change the unit of work, not replay it unchanged."""
    if not isinstance(err, EsError) or is_permission_denied(err) or is_memory_protection(err):
        return False
    kinds = err.kinds()
    if err.result_window is not None or err.bucket_limit_exceeded or err.request_size_setting or err.status == 507 or kinds & {
        "task_cancelled_exception",
        "timeout_exception", "elasticsearch_timeout_exception", "receive_timeout_transport_exception",
    }:
        return True
    if "circuit_breaking_exception" in kinds:
        return not is_transient_breaker(err)
    description = " ".join((err.reason, err.details or ""))
    if _HEAVY_REASON.search(description):
        return True
    if not _BREAKER_LIMIT_TEXT.search(description):
        return False
    # OpenDistro can retain the request breaker only in a shard's text while
    # dropping its durability. Keep the ordinary bounded SQL recovery window.
    return not (
        err.status == 500
        and getattr(err, "sql_operation", False)
        and err.flavor in {"opendistro", "opensearch"}
        and "searchphaseexecutionexception" in kinds
        and "[request]" in description.casefold()
        and _BREAKER_CAUSE_TEXT.search(description)
        and not err.breaker_durabilities
        and not _PERMANENT_BREAKER_TEXT.search(description)
    )


def is_deterministic_sql_error(err: EsError) -> bool:
    """Recognize fixed query causes even when OpenDistro flattens shard details."""
    fixed_types = _SQL_TYPES | (_OPENDISTRO_SQL_TYPES - {"searchphaseexecutionexception"})
    return bool(err.kinds() & fixed_types or is_expensive_query_disabled(err)
                or _FIXED_SQL_CAUSE.search(" ".join((err.reason, err.details or ""))))


def is_expensive_query_disabled(err: EsError) -> bool:
    return err.status in (400, 500) and bool(re.search(r"\bsearch\.allow_expensive_queries\b",
                                                      " ".join((err.reason, err.details or "")), re.IGNORECASE))


def is_opaque_sql_failure(err: BaseException) -> bool:
    """A SQL 500 whose plugin response retained no fixed cause may be load-related."""
    return (isinstance(err, EsError) and getattr(err, "sql_operation", False)
            and err.status == 500 and err.flavor in {"opendistro", "opensearch"}
            and not err.scroll_context_limit
            and not err.upstream_connection_refused
            and not is_permission_denied(err) and not is_deterministic_sql_error(err)
            and not is_heavy_query_error(err))


def is_transient_breaker(err: BaseException) -> bool:
    """Only explicit typed TRANSIENT metadata authorizes unchanged retry.

    The enum describes a self-clearing condition, not a promise that a request
    will eventually fit; the normal per-request attempt/window bounds still apply.
    """
    return (isinstance(err, EsError) and "circuit_breaking_exception" in err.kinds()
            and err.breaker_durabilities == frozenset({"TRANSIENT"})
            and err.status != 401 and not is_permission_denied(err))


def is_memory_protection(err: BaseException) -> bool:
    """Recognize real ES transient memory circuit breakers and Huawei cluster memory-fuse rejections."""
    if not isinstance(err, EsError) or err.status == 401 or is_permission_denied(err):
        return False
    if is_transient_breaker(err):
        return True
    if err.status in (429, 503):
        description = " ".join((err.reason, err.details or ""))
        if _MEMORY_FUSE_REASON.search(description):
            return True
    return False


def is_load_rejection(err: BaseException) -> bool:
    """Source-wide rejection feedback needs a typed refusal or measured load.

    Gateway status/format failures and an opaque SQL 500 alone are insufficient.
    The existing per-request recovery policy remains independent of this signal.
    """
    if (not isinstance(err, EsError) or err.status == 401 or is_permission_denied(err)
            or is_deterministic_sql_error(err) or is_heavy_query_error(err)):
        return False
    return bool(is_rate_limited(err) or is_memory_protection(err) or err.kinds() & _BUSY_TYPES
                or _PRESSURE.search(" ".join((err.reason, err.details or "")))
                or is_opaque_sql_failure(err) and set(getattr(err, "load_evidence", ())) & {"search_queue", "request_breaker"})


def is_transient_error(err: BaseException) -> bool:
    """No auth/ACL/syntax retries, including misleading 5xx SQL wrappers."""
    if not isinstance(err, EsError):
        return isinstance(err, (TimeoutError, ConnectionError, OSError)) and not isinstance(err, (AuthRejected, PermissionDenied))
    if (err.status == 401 or err.scroll_context_limit or is_permission_denied(err) or is_heavy_query_error(err)
            or is_jdbc_date_conversion_error(err) or is_sql_duplicate_field_error(err)):
        return False
    if getattr(err, "recovery_exhausted", False):
        return False
    if is_memory_protection(err):
        return True
    if is_rate_limited(err) or err.kinds() & _BUSY_TYPES:
        return True
    if is_opaque_sql_failure(err):
        return True
    if is_deterministic_sql_error(err) or err.flavor == "nlpcn" and err.kinds() & _NLPCN_SQL_TYPES:
        return False
    if err.flavor in {"opendistro", "opensearch"} and err.kinds() & _OPENDISTRO_SQL_TYPES:
        return False
    if _PRESSURE.search(" ".join((err.reason, err.details or ""))):
        return True
    if err.kinds() & _BUSY_TYPES or err.status in (408, 429, 500, 502, 503, 504):
        return True
    return bool(err.kinds() & {"empty_response", "truncated_json_response", "non_json_response"}
                and (err.status < 300 or err.status >= 500))


def is_auth_rejected(err: EsError) -> bool:
    """401 的正文和挑战头均可能由代理改写，认证拒绝以状态判定。"""
    return err.status == 401


def classify(err: EsError, flavor: str | None = None) -> FailureKind:
    """错误归类表。``flavor`` 缺省取错误自己记的风味。"""
    flavor = flavor or err.flavor
    kinds = err.kinds()
    reason = (err.reason or "").lower()
    if err.status == 401:
        return "auth"
    if is_permission_denied(err):
        return "permission"
    if err.scroll_context_limit:
        return "server"
    if is_memory_protection(err):
        return "busy"
    if is_rate_limited(err):
        return "busy"
    if is_opaque_sql_failure(err):
        return "server" if getattr(err, "recovery_exhausted", False) else "busy"
    if _PRESSURE.search(reason):
        return "busy"
    if err.status == 408 or kinds & _TIMEOUT_TYPES or "timed out" in reason:
        return "timeout"
    if err.status == 429 or kinds & _BUSY_TYPES:
        return "busy"
    if is_cursor_invalid(err):
        return "server"
    if is_endpoint_missing(err):
        return "endpoint"
    if is_deterministic_sql_error(err):
        return "sql"
    if flavor == "nlpcn" and kinds & _NLPCN_SQL_TYPES:
        return "sql"
    if ((flavor in ("opendistro", "opensearch") and kinds & _OPENDISTRO_SQL_TYPES)
            or is_jdbc_date_conversion_error(err) or is_sql_duplicate_field_error(err)):
        return "sql"
    if "search_phase_execution_exception" in kinds:
        # 分片上的执行错误：text 字段做聚合、超过 max_result_window 之类，交给模型改写
        return "sql" if err.status < 500 else "server"
    if 400 <= err.status < 500:
        return "sql"
    if err.status >= 500:
        return "server"
    return "unknown"


_WWW_SCHEMES = re.compile(r"(?i)\b(Basic|Bearer|ApiKey|Negotiate)\b")


def auth_schemes(www_authenticate: str | None) -> list[str]:
    """``WWW-Authenticate`` 里服务端接受的认证方案（去重保序）。"""
    return list(dict.fromkeys(match.group(1).capitalize() if match.group(1).lower() != "apikey" else "ApiKey"
                              for match in _WWW_SCHEMES.finditer(www_authenticate or "")))
