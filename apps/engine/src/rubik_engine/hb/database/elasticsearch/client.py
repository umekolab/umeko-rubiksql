"""``EsHttpClient``：只读三层防线的第三层——HTTP 请求只能是一份封闭的操作清单（:class:`Op`）。

每个操作的方法、路径模板与固定查询参数都写死在这里。索引名逐段校验并 URL 编码。POST 用于 SQL、查询计划、权限读取、
受限搜索、分页及取消本进程的请求。DELETE 仅用于释放指定的滚动上下文。

真正的 HTTP 往返交给 :class:`Transport`（缺省 :class:`RequestsTransport`：``requests.Session`` + 多节点轮换）；
单测换成回放实录夹具的假传输。
"""

from __future__ import annotations

import enum
import json
import random
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from errno import ECONNRESET
from typing import TYPE_CHECKING, Any, Literal, Protocol
from urllib.parse import quote, urlencode

from ..net.errors import AuthRejected, ConnectError, PermissionDenied
from ..net.failover import AllNodesFailed, should_switch
from .auth import BasicAuthBlocked
from .errors import (EsError, EsNodeIdentityRejected, EsTlsClientCertificateRequired, EsTlsHandshakeError,
                     classify, diagnostic, is_auth_rejected, is_client_certificate_alert, is_endpoint_missing, is_heavy_query_error,
                     is_jdbc_date_conversion_error, is_jdbc_format_unavailable, is_load_rejection, is_memory_protection,
                     is_opaque_sql_failure, is_permission_denied, is_rate_limited, is_rejected_work,
                     is_sql_duplicate_field_error, is_transient_error, parse_error)

if TYPE_CHECKING:
    from .date_counts import DateCountRequest
    from .pseudo_schema import WireSql
    from .runtime import EsRuntime

__all__ = ["NLPCN_MODES", "SQL_ENDPOINTS", "EsHttpClient", "EsResponse", "EsTimeout", "ExistsRequest", "NamedExistsRequest", "LiteralRequest", "MatchRequest", "Op",
           "RequestsTransport", "SampleRequest", "ScrollStartRequest", "Transport", "es_progress", "selfcheck_transport_guard"]

NLPCN_MODES: tuple[str, ...] = ("nlpcn_json", "sql_json", "sql_text", "sql_query")


class Op(enum.Enum):
    """(方法, 路径模板, 固定查询参数)。``{index}`` 与 ``{task}`` 由客户端校验后填入；SQL 的路径按风味取。"""

    ROOT = ("GET", "/", ())
    XPACK_INFO = ("GET", "/_xpack", ())
    CAT_PLUGINS = ("GET", "/_cat/plugins", (("format", "json"), ("h", "component,version")))
    AUTHENTICATE = ("GET", "/_security/_authenticate", ())
    HAS_PRIVILEGES = ("POST", "/_security/user/_has_privileges", ())
    RESOLVE_INDEX = ("GET", "/_resolve/index/{index}", (("expand_wildcards", "open"),))
    RESOLVE_SCOPE = ("GET", "/_resolve/index/{index}", (("expand_wildcards", "open,closed"),))
    ALIASES = ("GET", "/{index}/_alias", (("expand_wildcards", "open"),))
    ALL_ALIASES = ("GET", "/_alias", (("expand_wildcards", "open"),))
    MAPPING = ("GET", "/{index}/_mapping", (("expand_wildcards", "open"),))
    FIELD_CAPS = ("GET", "/{index}/_field_caps", (("fields", "*"), ("expand_wildcards", "open")))
    COUNT = ("GET", "/{index}/_count", (("expand_wildcards", "open"),))
    INDEX_SETTINGS = ("GET", "/{index}/_settings", (("include_defaults", "true"), ("flat_settings", "true"),
                      ("filter_path", "*.settings.index.max_result_window,*.defaults.index.max_result_window,*.settings.index.frozen,error,status")))
    INDEX_STATS = ("GET", "/{index}/_stats/docs,store", (("expand_wildcards", "open"),
                   ("filter_path", "_shards,_all.primaries.docs.count,_all.primaries.store.size_in_bytes,error,status")))
    SEARCH_COUNT = ("POST", "/{index}/_search", (("expand_wildcards", "open"),
                    ("filter_path", "hits.total,_shards.failed,timed_out,_shards.total,_shards.successful,error,status")))
    SEARCH_SAMPLE = ("POST", "/{index}/_search", (("expand_wildcards", "open"),))
    SEARCH_DATE_COUNTS = ("POST", "/{index}/_search", (("max_concurrent_shard_requests", "1"),
                          ("allow_partial_search_results", "false")))
    SEARCH_EXISTS = ("POST", "/{index}/_search", (("expand_wildcards", "open"),
                    ("filter_path", "timed_out,_shards,hits.total,error,status")))
    SEARCH_EXISTS_NAMED = ("POST", "/{index}/_search", (("expand_wildcards", "open"),
                          ("filter_path", "timed_out,terminated_early,_shards,hits.total,hits.hits.matched_queries,error,status")))
    SEARCH_EXISTS_BATCH = ("POST", "/{index}/_msearch", (("expand_wildcards", "open"),
                          ("max_concurrent_searches", "2"), ("max_concurrent_shard_requests", "1"),
                          ("filter_path", "responses.timed_out,responses._shards,responses.hits.total,responses.error,responses.status,error,status")))
    SEARCH_MATCH = ("POST", "/{index}/_search", (("expand_wildcards", "open"),
                    ("filter_path", "hits.hits._source,timed_out,terminated_early,_shards,error,status")))
    SEARCH_LITERAL = ("POST", "/{index}/_search", (("expand_wildcards", "open"),
                      ("filter_path", "hits.hits._source,took,timed_out,terminated_early,_shards,error,status")))
    #: 变化信号：文档数与最大 ``_seq_no``（任何写入、更新、删除都会推高它），固定请求体
    SEARCH_SIGNALS = ("POST", "/{index}/_search", (("expand_wildcards", "open"),
                       ("filter_path", "hits.total,aggregations,_shards.failed,timed_out,_shards.total,_shards.successful,error,status")))
    SEARCH_SCROLL_START = ("POST", "/{index}/_search", (("scroll", "1m"), ("expand_wildcards", "open")))
    SEARCH_SCROLL_NEXT = ("POST", "/_search/scroll", ())
    SEARCH_SCROLL_CLEAR = ("DELETE", "/_search/scroll", ())
    SQL = ("POST", "{sql}", ())
    SQL_GET = ("GET", "{sql}", ())
    SQL_CLOSE = ("POST", "{close}", ())
    OPENDISTRO_EXPLAIN = ("POST", "/_opendistro/_sql/_explain", ())
    NLPCN_EXPLAIN = ("POST", "{explain}", ())
    NLPCN_EXPLAIN_GET = ("GET", "{explain}", ())
    CLUSTER_SETTINGS = ("GET", "/_cluster/settings", (("include_defaults", "true"),
                        ("filter_path", "**.sql.cursor.enabled,**.query.size_limit,**.search.default_allow_partial_results,error,status")))
    NODES_STATS = ("GET", "/_nodes/stats/thread_pool,breaker", (("filter_path",
                   "nodes.*.thread_pool.search.rejected,nodes.*.breakers.*.tripped,_nodes.failed,error,status"),))
    TASKS_LIST = ("GET", "/_tasks", (("actions", "indices:data/read/*"), ("detailed", "false"), ("group_by", "none")))
    TASK_CANCEL = ("POST", "/_tasks/{task}/_cancel", ())
    #: Only timed value probes may wait for completion, within their own budget.
    TASK_CANCEL_WAIT = ("POST", "/_tasks/{task}/_cancel", (("wait_for_completion", "true"),))

    @property
    def method(self) -> str:
        return self.value[0]


#: 风味 → (SQL 路径与固定参数, 关闭游标的路径)
SQL_ENDPOINTS: dict[str, tuple[str, tuple[tuple[str, str], ...], str | None]] = {
    "root_jdbc": ("/_sql", (("format", "jdbc"),), "/_sql/close"),
    "xpack": ("/_sql", (("format", "json"),), "/_sql/close"),
    "opensearch": ("/_plugins/_sql", (("format", "jdbc"),), "/_plugins/_sql/close"),
    "opendistro": ("/_opendistro/_sql", (("format", "jdbc"),), "/_opendistro/_sql/close"),
    "nlpcn": ("/_nlpcn/sql", (), None),
}
_LEGACY_XPACK_SQL = "/_xpack/sql"
_SQL_FLAVOR_BY_PATH = {path: flavor for flavor, (sql, _, close) in SQL_ENDPOINTS.items()
                       for path in (sql, close) if path is not None}
_SQL_FLAVOR_BY_PATH.update({_LEGACY_XPACK_SQL: "xpack", f"{_LEGACY_XPACK_SQL}/close": "xpack"})

_OPERATIONS = {
    Op.ROOT: ("识别服务", "cluster:monitor/main"),
    Op.XPACK_INFO: ("识别 X-Pack SQL", "cluster:monitor/xpack/info"),
    Op.CAT_PLUGINS: ("识别 SQL 插件", "cluster:monitor/nodes/info"),
    Op.AUTHENTICATE: ("确认认证", "当前账号的认证方式"),
    Op.HAS_PRIVILEGES: ("检查账号权限", "当前账号的安全 API 权限"),
    Op.RESOLVE_INDEX: ("列出白名单索引", "indices:admin/resolve/index 或 view_index_metadata"),
    Op.RESOLVE_SCOPE: ("检查白名单索引", "indices:admin/resolve/index 或 view_index_metadata"),
    Op.ALIASES: ("读取索引别名", "indices:admin/aliases/get 或 view_index_metadata"),
    Op.ALL_ALIASES: ("列出当前账号可见索引", "indices:admin/aliases/get 或 view_index_metadata"),
    Op.MAPPING: ("读取字段映射", "indices:admin/mappings/get 或 view_index_metadata"),
    Op.FIELD_CAPS: ("读取字段", "indices:data/read/field_caps、indices:admin/mappings/fields/get 或 view_index_metadata"),
    Op.COUNT: ("统计可见文档", "indices:data/read/search 或 read"),
    Op.SEARCH_COUNT: ("用搜索统计可见文档", "indices:data/read/search 或 read"),
    Op.INDEX_SETTINGS: ("读取索引查询限制", "indices:monitor/settings/get 或 view_index_metadata"),
    Op.INDEX_STATS: ("读取索引规模", "indices:monitor/stats 或索引 monitor 权限"),
    Op.SEARCH_SAMPLE: ("读取索引样本", "indices:data/read/search 或 read"),
    Op.SEARCH_DATE_COUNTS: ("按日期范围统计文档", "indices:data/read/search 或 read"),
    Op.SEARCH_EXISTS: ("核对字段可见性", "indices:data/read/search 或 read"),
    Op.SEARCH_EXISTS_NAMED: ("合并核对字段可见性", "indices:data/read/search 或 read"),
    Op.SEARCH_EXISTS_BATCH: ("批量核对字段可见性", "indices:data/read/msearch 和 indices:data/read/search"),
    Op.SEARCH_MATCH: ("搜索字段样本", "indices:data/read/search 或 read"),
    Op.SEARCH_LITERAL: ("搜索字段字面值", "indices:data/read/search 或 read"),
    Op.SEARCH_SIGNALS: ("检查索引内容变化", "indices:data/read/search 或 read"),
    Op.SEARCH_SCROLL_START: ("滚动读取查询结果", "indices:data/read/search、indices:data/read/scroll 或 read"),
    Op.SEARCH_SCROLL_NEXT: ("读取滚动查询下一页", "indices:data/read/scroll 或 read"),
    Op.SEARCH_SCROLL_CLEAR: ("释放滚动查询上下文", "indices:data/read/scroll/clear 或 read"),
    Op.SQL: ("执行 SQL", "SQL 插件和索引的 read 权限"),
    Op.SQL_GET: ("执行 SQL", "SQL 插件和索引的 read 权限"),
    Op.SQL_CLOSE: ("关闭 SQL 游标", "SQL 插件的游标接口权限"),
    Op.OPENDISTRO_EXPLAIN: ("取得 OpenDistro SQL 搜索计划", "OpenDistro SQL explain 接口权限"),
    Op.NLPCN_EXPLAIN: ("识别 NLPchina SQL", "NLPchina SQL 插件与 /_nlpcn/sql/explain 或 /_sql/_explain 接口权限"),
    Op.NLPCN_EXPLAIN_GET: ("识别 NLPchina SQL", "NLPchina SQL 插件与 /_sql/_explain 接口权限"),
    Op.CLUSTER_SETTINGS: ("读取集群查询设置", "cluster:monitor/state、sql.cursor.enabled 和 search.default_allow_partial_results"),
    Op.NODES_STATS: ("读取负载计数", "cluster:monitor/nodes/stats"),
    Op.TASKS_LIST: ("查找本次查询任务", "cluster:monitor/tasks/lists"),
    Op.TASK_CANCEL: ("取消本次查询任务", "cluster:admin/tasks/cancel 或 cancel_task"),
    Op.TASK_CANCEL_WAIT: ("确认本次查询取消", "cluster:admin/tasks/cancel 或 cancel_task"),
}

_SQL_SETTINGS = {
    "xpack": "read、indices:admin/get 和 X-Pack SQL",
    "opendistro": "OpenDistro SQL 接口、indices:data/read/search 和索引映射读取权限",
    "opensearch": ("OpenSearch SQL 接口、indices:data/read/search、indices:monitor/settings/get、"
                   "indices:admin/mappings/get 和 rest.action.multi.allow_explicit_index"),
    "nlpcn": "NLPchina SQL 插件和 /_nlpcn/sql 或 /_sql 接口权限",
}

_INDEX_SEGMENT = re.compile(r'^[^\s/\\?#"<>|,:]+$')
_CCS_CLUSTER = re.compile(r'^[A-Za-z0-9*][A-Za-z0-9._*-]*$')
_TASK_ID = re.compile(r"^[A-Za-z0-9_\-]+:\d+$")
_SAMPLE_SEED = 2026
_SHARD_OPERATIONS = frozenset({Op.COUNT, Op.SQL, Op.SQL_GET, Op.SEARCH_COUNT, Op.SEARCH_SAMPLE, Op.SEARCH_MATCH, Op.SEARCH_LITERAL,
                               Op.SEARCH_EXISTS, Op.SEARCH_EXISTS_NAMED, Op.SEARCH_SIGNALS, Op.SEARCH_DATE_COUNTS,
                               Op.SEARCH_SCROLL_START, Op.SEARCH_SCROLL_NEXT})
_SEARCH_WITH_SERVER_TIMEOUT = frozenset({Op.SEARCH_EXISTS, Op.SEARCH_EXISTS_NAMED, Op.SEARCH_SAMPLE, Op.SEARCH_SIGNALS, Op.SEARCH_COUNT,
                                       Op.SEARCH_MATCH, Op.SEARCH_LITERAL})
_RETRY_WINDOW_S = 180.0
_MAX_ATTEMPTS = 12
_progress_context: ContextVar[tuple[Callable[[dict[str, Any]], None] | None, dict[str, Any]]] = ContextVar(
    "es_request_progress", default=(None, {}),
)
_inherited_statement: ContextVar[object | None] = ContextVar("es_inherited_statement", default=None)
_transport_guard: Any = None


@contextmanager
def selfcheck_transport_guard(guard: Any):
    """Install a process-wide read-only/telemetry guard for ``doctor selfcheck``."""
    global _transport_guard
    previous = _transport_guard
    _transport_guard = guard
    try:
        yield guard
    finally:
        _transport_guard = previous


@contextmanager
def _existing_statement(controller):
    """Capture caller-owned admission for a copied SQL worker context only."""
    active = getattr(controller, "statement_active", None)
    if not callable(active) or not active():
        yield
        return
    token = _inherited_statement.set(controller)
    try:
        yield
    finally:
        _inherited_statement.reset(token)


def _recovery_delay(attempt: int, headers: Mapping[str, str] | None = None) -> float:
    delay = min(30.0, 2.0 ** min(attempt - 1, 5)) * random.uniform(0.8, 1.0)
    retry_after = next((str(v) for k, v in (headers or {}).items() if k.lower() == "retry-after"), "")
    return max(delay, float(retry_after)) if re.fullmatch(r"[0-9]{1,8}", retry_after) else delay


def _recovery_wait(delay: float, check: Callable[[], None]) -> None:
    wake = time.monotonic() + delay
    while time.monotonic() < wake:
        check()
        time.sleep(min(0.1, max(0.0, wake - time.monotonic())))


def _connect_progress(callback, event: str, attempt: int, elapsed: float, delay: float = 0.0,
                      *, stage: str = "建立连接", error: BaseException | None = None) -> None:
    inherited, context = _progress_context.get()
    callback = callback or inherited
    if callback is None:
        return
    if event == "request_retry":
        cause = ("连接暂时不可用，" if error is None and stage == "建立连接" else f"{stage}，{_retry_cause(error)}。")
        message = f"Elasticsearch {cause}等待 {delay:.1f} 秒后重试。"
    else:
        message = "Elasticsearch 连接已恢复。" if event == "request_recovered" else "Elasticsearch 本次连接恢复未完成。"
    payload = {key: value for key, value in context.items() if key in {"phase", "index", "field"}}
    payload.update(event=event, operation="CONNECT", stage=stage, attempt=attempt, max_attempts=_MAX_ATTEMPTS,
                   delay_s=delay, elapsed_s=elapsed, message=message, reason="network")
    try:
        callback(payload)
    except Exception:
        pass


@contextmanager
def es_progress(callback: Callable[[dict[str, Any]], None] | None, **context: Any):
    """Pass safe recovery progress through synchronous calls and copied async contexts."""
    token = _progress_context.set((callback, {key: value for key, value in context.items()
                                            if key in {"phase", "index", "field"}}))
    try:
        yield
    finally:
        _progress_context.reset(token)


def _query_demand(function):
    @wraps(function)
    def tracked(self, *args, **kwargs):
        runtime = getattr(self.transport, "runtime", None)
        demand = getattr(runtime, "query_request_demand", None)
        if demand is None:
            return function(self, *args, **kwargs)
        with demand():
            return function(self, *args, **kwargs)
    return tracked


class EsTimeout(TimeoutError):
    """HTTP 等待超时；本客户端只读操作可在请求恢复窗口内重试。"""

    status = 504  # Only allowlisted read-only operations reach this transport.


def _failure_chain(error: BaseException | None):
    pending, seen = [error], set()
    while pending:
        error = pending.pop()
        if error is None or id(error) in seen:
            continue
        seen.add(id(error))
        yield error
        pending.append(error.__cause__ or error.__context__)
        if isinstance(error, AllNodesFailed):
            pending.extend(cause for _, cause in error.attempts)


def _request_timed_out(error: BaseException | None) -> bool:
    return any(isinstance(cause, TimeoutError)
               or isinstance(cause, EsError) and (cause.status in (408, 504) or classify(cause) == "timeout")
               or type(cause).__name__ in {"ReadTimeout", "ConnectTimeout", "ReadTimeoutError"}
               for cause in _failure_chain(error))


def _mark_mrs_unavailable(error: BaseException | None, status: int, node: tuple[str, int] | None, runtime: Any) -> None:
    """Keep the serving node's MRS fact before transport-level 503 handling."""
    check_mrs = getattr(runtime, "is_mrs_node", None)
    if isinstance(error, EsError) and status == 503 and node is not None and callable(check_mrs):
        error.mrs_service_unavailable = check_mrs(node)


def _retry_cause(error: BaseException | None, timeout_s: float | None = None) -> str:
    if isinstance(error, EsError):
        kind = error.root_cause_type or error.type
        suffix = f"（{kind}）" if kind and re.fullmatch(r"[A-Za-z0-9_.$-]{1,100}", kind) else ""
        if error.status == 200 and error.type == "timeout_exception":
            suffix += "，搜索达到服务端执行时限"
        if is_rate_limited(error) and error.mrs_service_unavailable:
            suffix += "，MRS 实例可能限流或暂时不可用"
        elif is_rate_limited(error):
            suffix += "，请求受到限流"
        return f"HTTP {error.status}{suffix}"
    if _request_timed_out(error):
        return f"{timeout_s:g} 秒内没有返回" if timeout_s is not None else "等待响应超时"
    for cause in _failure_chain(error):
        if (isinstance(cause, ConnectionResetError) or getattr(cause, "errno", None) in (ECONNRESET, 10054)
                or type(cause).__name__ in {"RemoteDisconnected", "EsTlsPeerClosed"}):
            return "对端断开连接"
        if isinstance(cause, ConnectionRefusedError):
            return "对端拒绝连接"
    kind = type(error).__name__
    return f"未收到 HTTP 响应（{kind}）" if error is not None else "连接尚未完成"


@dataclass(frozen=True, slots=True)
class SampleRequest:
    """随机采样的全部可变部分；请求体由客户端按固定形状拼（``function_score`` + ``random_score``）。"""

    fields: tuple[str, ...]
    size: int
    seed: int = _SAMPLE_SEED
    first_hits: bool = False

    def body(self) -> dict[str, Any]:
        size = max(1, min(int(self.size), 10_000))
        if self.first_hits:
            return {"size": size, "_source": list(self.fields) or True, "track_total_hits": False,
                    "sort": ["_doc"], "terminate_after": size}
        return {
            "size": size,
            "_source": list(self.fields) or True,
            "track_total_hits": False,
            "query": {"function_score": {"query": {"match_all": {}},
                                         "random_score": {"seed": int(self.seed), "field": "_seq_no"},
                                         "boost_mode": "replace"}},
        }


@dataclass(frozen=True, slots=True)
class ExistsRequest:
    """证明一个字段有数据，每个分片找到一条即可。"""

    field: str
    nested_paths: tuple[str, ...] = ()

    def body(self) -> dict[str, Any]:
        if not self.field or self.field.startswith("_") or any(char in self.field for char in "*?"):
            raise ValueError("exists 只接受一个明确的字段名")
        query = {"exists": {"field": self.field}}
        for path in reversed(self.nested_paths):
            if not self.field.startswith(path + ".") and path != self.field:
                raise ValueError("nested 路径必须来自目标字段")
            query = {"nested": {"path": path, "query": query, "score_mode": "none", "ignore_unmapped": True}}
        return {"size": 0, "track_total_hits": True, "terminate_after": 1, "query": query}


@dataclass(frozen=True, slots=True)
class ExistsBatch:
    searches: tuple[ExistsRequest, ...]

    LIMIT = 32

    def body(self, budget: float) -> bytes:
        if not 1 <= len(self.searches) <= self.LIMIT or any(type(item) is not ExistsRequest for item in self.searches):
            raise ValueError("批量字段检查只接受有限数量的字段存在查询")
        # Elasticsearch runs at most two searches at a time. Keep all queued
        # waves within the HTTP budget and leave time to return the responses.
        waves = (len(self.searches) + 1) // 2
        server_ms = max(1, int((budget - min(2.0, budget / 5)) * 1000 / waves))
        return "".join('{}\n' + json.dumps({**item.body(), "timeout": f"{server_ms}ms"},
                                           ensure_ascii=False) + '\n' for item in self.searches).encode("utf-8")


@dataclass(frozen=True, slots=True)
class NamedExistsRequest:
    """Bounded OR of existing field probes, returning only named-hit evidence."""

    searches: tuple[ExistsRequest, ...]

    LIMIT = ExistsBatch.LIMIT
    SIZE = 8

    def token_fields(self) -> dict[str, str]:
        return {f"field_{pos}": probe.field for pos, probe in enumerate(self.searches)}

    def body(self) -> dict[str, Any]:
        if not 1 <= len(self.searches) <= self.LIMIT or any(type(item) is not ExistsRequest for item in self.searches):
            raise ValueError("合并字段检查只接受有限数量的字段存在查询")
        if len({probe.field for probe in self.searches}) != len(self.searches):
            raise ValueError("合并字段检查不能重复字段")
        clauses = [{"bool": {"filter": [probe.body()["query"]], "_name": token}}
                   for token, probe in zip(self.token_fields(), self.searches, strict=True)]
        return {"size": self.SIZE, "terminate_after": self.SIZE, "track_total_hits": True,
                "_source": False, "sort": ["_doc"],
                "query": {"bool": {"should": clauses, "minimum_should_match": 1}}}


@dataclass(frozen=True, slots=True)
class MatchRequest:
    """Only a bounded read-only match query; no caller-provided DSL is accepted."""

    field: str
    text: str
    size: int
    timeout_s: float

    def body(self) -> dict[str, Any]:
        if not isinstance(self.field, str) or not self.field or self.field.startswith("_"):
            raise ValueError("match field must name a source field")
        if not isinstance(self.text, str):
            raise ValueError("match text must be a string")
        if not 0 < float(self.timeout_s) < float("inf"):
            raise ValueError("match timeout must be positive and finite")
        size = max(1, min(int(self.size), 1000))
        return {"size": size, "terminate_after": size, "_source": [self.field],
                "track_total_hits": False, "timeout": f"{max(1, int(self.timeout_s * 1000))}ms",
                "query": {"match": {self.field: {"query": self.text}}}}


@dataclass(frozen=True, slots=True)
class LiteralRequest(MatchRequest):
    """Bounded substring candidates on an untokenized string field, never arbitrary DSL."""

    def body(self) -> dict[str, Any]:
        body = super(LiteralRequest, self).body()
        # ES wildcard syntax treats only *, ? and backslash specially. SQL's
        # LIKE metacharacters % and _ are ordinary data in this query.
        escaped = self.text.replace("\\", "\\\\").replace("*", "\\*").replace("?", "\\?")
        body["query"] = {"wildcard": {self.field: {"value": "*" + escaped + "*"}}}
        body["sort"] = ["_doc"]
        return body


@dataclass(frozen=True, slots=True)
class ScrollStartRequest:
    """Validated read-only scroll search body translated from SQL by NLPchina explain."""

    dsl: Mapping[str, Any]
    size: int = 1000

    _ALLOWED_KEYS = frozenset({"query", "_source", "post_filter", "sort", "stored_fields", "docvalue_fields"})

    def body(self) -> dict[str, Any]:
        if not isinstance(self.dsl, Mapping):
            raise ValueError("滚动搜索只接受 SQL explain 翻译出的查询结构")
        size = max(1, min(int(self.size), 5000))
        out: dict[str, Any] = {"size": size, "track_total_hits": True}
        for key in self._ALLOWED_KEYS:
            if key in self.dsl and self.dsl[key] is not None:
                out[key] = self.dsl[key]
        if "query" not in out:
            out["query"] = {"match_all": {}}
        if "sort" not in out:
            # Scroll without explicit ORDER BY uses _doc for fast sequential scan.
            out["sort"] = ["_doc"]
        return out


@dataclass(frozen=True, slots=True)
class EsResponse:
    status: int
    headers: Mapping[str, str]
    body: Any
    text: str = ""
    #: 实际应答的节点 (host, port)
    node: tuple[str, int] | None = None
    sql_group_fetch_size: int | None = None
    sql_shard_notice: str | None = None


def _failed_shards(body: Any) -> int | None:
    shards = body.get("_shards") if isinstance(body, Mapping) else None
    if not isinstance(shards, Mapping):
        return None
    failed = shards.get("failed")
    total, successful = shards.get("total"), shards.get("successful")
    if type(total) is int and type(successful) is int and 0 <= successful < total:
        # ES 7.10 counts unavailable shards against successful, not failed.
        return max(total - successful, failed if type(failed) is int else 0)
    return failed if type(failed) is int and failed >= 0 else None


def _search_incomplete(body: Any) -> bool:
    return isinstance(body, Mapping) and (
        bool(_failed_shards(body)) or body.get("timed_out") is True or body.get("terminated_early") is True
    )


class Transport(Protocol):
    def send(self, method: str, path: str, body: bytes | None, headers: Mapping[str, str], timeout_s: float,
             *, retry_nodes: bool) -> tuple[int, Mapping[str, str], str, tuple[str, int] | None]: ...

    def close(self) -> None: ...


def check_index(index: str) -> str:
    """校验并编码索引参数：逗号分隔的若干段，每段是索引名、别名、数据流、跨集群索引（cluster:index）或带 ``*`` 的模式。"""
    if not isinstance(index, str) or not index.strip():
        raise ValueError("索引名不能为空")
    parts = [part.strip() for part in index.split(",")]
    encoded: list[str] = []
    for part in parts:
        if not part:
            raise ValueError(f"索引名不合法：{part!r}")
        if ":" in part:
            cluster, _, idx = part.partition(":")
            if (":" in idx or not cluster or not idx
                    or not _CCS_CLUSTER.match(cluster) or cluster in (".", "..")
                    or not _INDEX_SEGMENT.match(idx) or idx.startswith(("_", "-", "+")) or idx in (".", "..")):
                raise ValueError(f"跨集群索引名不合法：{part!r}")
            encoded.append(f"{quote(cluster, safe='*')}:{quote(idx, safe='*')}")
            continue
        if not _INDEX_SEGMENT.match(part) or part.startswith(("_", "-", "+")) or part in (".", ".."):
            raise ValueError(f"索引名不合法：{part!r}")
        encoded.append(quote(part, safe="*"))
    return ",".join(encoded)


def _nlpcn_paths(mode: str | None) -> tuple[str, str]:
    if mode in ("sql_json", "sql_text", "sql_query"):
        return "/_sql", "/_sql/_explain"
    return "/_nlpcn/sql", "/_nlpcn/sql/explain"


def _path(op: Op, *, index: str | None, task: str | None, flavor: str | None,
          legacy_xpack: bool = False, nlpcn_mode: str | None = None) -> tuple[str, tuple[tuple[str, str], ...]]:
    template, params = op.value[1], op.value[2]
    if op in (Op.NLPCN_EXPLAIN, Op.NLPCN_EXPLAIN_GET):
        _, explain_path = _nlpcn_paths(nlpcn_mode)
        return explain_path, params
    if op in (Op.SQL, Op.SQL_GET, Op.SQL_CLOSE):
        if flavor not in SQL_ENDPOINTS:
            raise ValueError(f"未知的 SQL 风味：{flavor!r}")
        if op is Op.SQL_GET and flavor != "nlpcn":
            raise ValueError("只有 NLPchina SQL 支持 GET 查询参数方式")
        sql_path, sql_params, close_path = SQL_ENDPOINTS[flavor]
        if flavor == "xpack" and legacy_xpack:
            sql_path, close_path = _LEGACY_XPACK_SQL, f"{_LEGACY_XPACK_SQL}/close"
        elif flavor == "nlpcn":
            sql_path, _ = _nlpcn_paths(nlpcn_mode)
        if op in (Op.SQL, Op.SQL_GET):
            return sql_path, sql_params
        if close_path is None:
            raise ValueError(f"{flavor} 没有关闭游标的接口")
        return close_path, ()
    if "{index}" in template:
        if index is None:
            raise ValueError(f"{op.name} 需要索引名")
        if op is Op.SEARCH_DATE_COUNTS and (not isinstance(index, str) or index != index.strip()
                                           or index == "_all" or any(char in index for char in ",*?[]{}<>")):
            raise ValueError("日期计数只接受单个明确的索引或别名")
        template = template.replace("{index}", check_index(index))
    elif index is not None:
        raise ValueError(f"{op.name} 不接受索引名")
    if "{task}" in template:
        if not task or not _TASK_ID.match(task):
            raise ValueError(f"任务 id 不合法：{task!r}")
        template = template.replace("{task}", quote(task, safe=":"))
    return template, params


def _valid_rows(rows: Any) -> bool:
    return isinstance(rows, list) and all(isinstance(row, list) for row in rows)


def _valid_response(op: Op, data: Any, flavor: str | None, payload: Mapping[str, Any] | None,
                    *, native_sql: bool = False) -> bool:
    """Check fields that distinguish a usable response from an HTML/JSON gateway reply."""
    if op is Op.CAT_PLUGINS:
        return isinstance(data, list) and all(isinstance(item, Mapping) for item in data)
    if not isinstance(data, Mapping):
        return False
    if op is Op.SEARCH_EXISTS_BATCH:
        return isinstance(data.get("responses"), list)
    if op is Op.SEARCH_EXISTS_NAMED:
        hits = data.get("hits")
        if not isinstance(hits, Mapping):
            return False
        total = hits.get("total")
        count = total.get("value") if isinstance(total, Mapping) else total
        items = hits.get("hits", [])
        return (type(count) is int and count >= 0 and isinstance(items, list) and len(items) <= NamedExistsRequest.SIZE
                and all(isinstance(hit, Mapping) and isinstance(hit.get("matched_queries"), list)
                        and hit["matched_queries"] and all(isinstance(token, str) for token in hit["matched_queries"])
                        for hit in items))
    if op is Op.ROOT:
        version = data.get("version")
        return isinstance(version, Mapping) and isinstance(version.get("number"), str)
    if op is Op.AUTHENTICATE:
        return isinstance(data.get("username"), str)
    if op in (Op.RESOLVE_INDEX, Op.RESOLVE_SCOPE):
        keys = ("indices", "aliases", "data_streams")
        return any(key in data for key in keys) and all(
            isinstance(data.get(key, []), list) and all(
                isinstance(item, Mapping) and isinstance(item.get("name"), str)
                and isinstance(item.get("attributes", []), list)
                for item in data.get(key, [])
            )
            for key in keys
        )
    if op in (Op.MAPPING, Op.ALIASES, Op.ALL_ALIASES):
        key = "mappings" if op is Op.MAPPING else "aliases"
        return all(isinstance(item, Mapping) and isinstance(item.get(key), Mapping) for item in data.values())
    if op is Op.FIELD_CAPS:
        fields = data.get("fields")
        return isinstance(fields, Mapping) and all(isinstance(item, Mapping) for item in fields.values())
    if op is Op.COUNT:
        return type(data.get("count")) is int and data["count"] >= 0 and isinstance(data.get("_shards", {}), Mapping)
    if op is Op.SEARCH_DATE_COUNTS:
        from .date_counts import _valid_date_response

        return _valid_date_response(data, grouped=bool(payload and "aggs" in payload))
    if op in (Op.SEARCH_SAMPLE, Op.SEARCH_MATCH, Op.SEARCH_LITERAL, Op.SEARCH_SIGNALS, Op.SEARCH_COUNT, Op.SEARCH_EXISTS,
              Op.SEARCH_SCROLL_START, Op.SEARCH_SCROLL_NEXT):
        if not isinstance(data.get("_shards", {}), Mapping):
            return False
        hits = data.get("hits")
        if not isinstance(hits, Mapping):
            # filter_path omits hits entirely when the native match finds no hits.
            return op in (Op.SEARCH_MATCH, Op.SEARCH_LITERAL) and isinstance(data.get("_shards"), Mapping) and hits is None
        if op in (Op.SEARCH_SAMPLE, Op.SEARCH_MATCH, Op.SEARCH_LITERAL, Op.SEARCH_SCROLL_START, Op.SEARCH_SCROLL_NEXT):
            items = hits.get("hits", [] if op in (Op.SEARCH_MATCH, Op.SEARCH_LITERAL) else None)
            return isinstance(items, list) and all(isinstance(item, Mapping) for item in items)
        total = hits.get("total")
        return type(total) is int or isinstance(total, Mapping) and type(total.get("value")) is int
    if op is Op.SEARCH_SCROLL_CLEAR:
        return isinstance(data.get("succeeded"), bool) or "num_freed" in data
    if op in (Op.SQL, Op.SQL_GET):
        if flavor == "nlpcn":
            return isinstance(data.get("hits"), Mapping) or isinstance(data.get("aggregations"), Mapping)
        if native_sql and "hits" in data and "datarows" not in data:
            hits = data["hits"]
            rows = hits.get("hits") if isinstance(hits, Mapping) else None
            return (isinstance(rows, list) and isinstance(data.get("_shards"), Mapping)
                    and isinstance(data.get("aggregations", {}), Mapping)
                    and all(isinstance(row, Mapping) and isinstance(row.get("_source", {}), Mapping)
                            and isinstance(row.get("fields", {}), Mapping) for row in rows))
        row_key, column_key = ("rows", "columns") if flavor == "xpack" else ("datarows", "schema")
        if not _valid_rows(data.get(row_key)):
            return False
        if payload and "cursor" in payload and column_key not in data:
            return True
        columns = data.get(column_key)
        return (isinstance(columns, list) and all(isinstance(col, Mapping) and isinstance(col.get("name"), str)
                                                  for col in columns)
                and all(len(row) == len(columns) for row in data[row_key]))
    if op in (Op.NLPCN_EXPLAIN, Op.NLPCN_EXPLAIN_GET):
        return any(key in data for key in ("query", "size", "aggs", "aggregations", "_source", "from"))
    if op is Op.OPENDISTRO_EXPLAIN:
        return any(key in data for key in ("root", "query", "from", "size", "_source"))
    if op is Op.NODES_STATS:
        return isinstance(data.get("nodes"), Mapping)
    if op is Op.SQL_CLOSE:
        return isinstance(data.get("succeeded"), bool)
    if op is Op.TASKS_LIST:
        return (not data or isinstance(data.get("tasks"), (Mapping, list))
                or isinstance(data.get("nodes"), Mapping))
    return True


@dataclass(slots=True)
class OpenDistroFormat:
    mode: Literal["jdbc", "default"] | None = None
    tried_default: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


def _first_opendistro_format(call):
    @wraps(call)
    def execute(self, op, **kwargs):
        state = self.opendistro_format
        if (op is Op.SQL and (kwargs.get("flavor") or self.flavor) == "opendistro"
                and state is not None and state.mode is None):
            with state.lock:
                return call(self, op, **kwargs)
        return call(self, op, **kwargs)

    return execute


class EsHttpClient:
    """一个 DB-API 连接一个客户端（``requests.Session`` 不跨线程）；节点轮换状态在运行时里共享。"""

    def __init__(self, transport: Transport, *, timeout_s: float = 60.0, flavor: str | None = None,
                 opaque_prefix: str = "rubiksql", retry_window_s: float = _RETRY_WINDOW_S,
                 max_attempts: int = _MAX_ATTEMPTS) -> None:
        self.transport = transport
        self.timeout_s = float(timeout_s)
        self.flavor = flavor
        self.opaque_prefix = opaque_prefix
        #: 最近一次应答的节点
        self.last_node: tuple[str, int] | None = None
        self.trace: Callable[[str], None] | None = None
        self.progress: Callable[[dict[str, Any]], None] | None = None
        self.request_context: Mapping[str, Any] = {}
        self.retry_window_s = max(0.0, float(retry_window_s))
        self.max_attempts = max(1, int(max_attempts))
        runtime = getattr(transport, "runtime", None)
        self.legacy_xpack_sql = bool(getattr(runtime, "legacy_xpack_sql", False))
        self.nlpcn_mode: str | None = getattr(runtime, "nlpcn_mode", None)
        # Only a source runtime owns and shares the negotiated format. Clients
        # without one still support the existing, specific JDBC error recovery.
        self.opendistro_format: OpenDistroFormat | None = getattr(runtime, "opendistro_format", None)
        self._scroll_states: dict[str, Any] = {}
        self._native_scroll_nodes: dict[str, tuple[str, int]] = getattr(runtime, "_native_scroll_nodes", {})
        self.sql_recovery = ""

    def sql_endpoint(self, flavor: str, *, nlpcn_mode: str | None = None) -> str:
        mode = nlpcn_mode or self.nlpcn_mode
        return _path(Op.SQL, index=None, task=None, flavor=flavor, legacy_xpack=self.legacy_xpack_sql, nlpcn_mode=mode)[0]

    def visibility_fallback(self, relation: str, reason: str) -> None:
        inherited, context = _progress_context.get()
        callback = self.progress or inherited
        if callback is None:
            return
        path, _ = _path(Op.SEARCH_EXISTS_BATCH, index=relation, task=None, flavor=None)
        try:
            callback({**context, "event": "request_retry", "operation": Op.SEARCH_EXISTS_BATCH.name,
                      "stage": "批量核对字段可见性", "method": "POST", "path": path,
                      "index": relation, "delay_s": 0.0,
                      "message": f"Elasticsearch 批量核对字段可见性，POST {path}，{reason}。正在逐项核对待确认字段。"})
        except Exception:
            pass

    @_query_demand
    @_first_opendistro_format
    def call(
        self,
        op: Op,
        *,
        index: str | None = None,
        body: Mapping[str, Any] | SampleRequest | ExistsRequest | ExistsBatch | MatchRequest | DateCountRequest | ScrollStartRequest | None = None,
        task: str | None = None,
        flavor: str | None = None,
        nlpcn_mode: str | None = None,
        sql_query: str | None = None,
        timeout_s: float | None = None,
        opaque_id: str | None = None,
        retry_nodes: bool = True,
        legacy: bool = False,
        stage: str | None = None,
        sql_index: str | None = None,
        sql_format_fallback: Literal["default", "json"] | None = None,
        try_other_sql_on_500: bool = False,
        sql_group_fetch_bound: int | None = None,
        guard_sql_shards: bool = False,
        require_sql_shard_evidence: bool = False,
        sql_count_search_index: str | None = None,
        sql_top_n_wire: WireSql | None = None,
        confirm_sql_rows: Callable[[Mapping[str, Any], Mapping[str, Any]], bool] | None = None,
        verify_native_count: Callable[[Mapping[str, Any]], bool] | None = None,
        progress: Callable[[dict[str, Any]], None] | None = None,
        request_context: Mapping[str, Any] | None = None,
        retry_window_s: float | None = None,
        max_attempts: int | None = None,
        check: Callable[[], None] | None = None,
    ) -> EsResponse:
        """发一个操作；错误响应（含 200 状态的错误正文）抛 :class:`EsError`。"""
        flavor = flavor or self.flavor
        legacy_xpack = self.legacy_xpack_sql
        runtime = getattr(self.transport, "runtime", None)
        effective_nlpcn_mode = nlpcn_mode or self.nlpcn_mode or getattr(runtime, "nlpcn_mode", None)
        path, params = _path(op, index=index, task=task, flavor=flavor, legacy_xpack=legacy_xpack,
                             nlpcn_mode=effective_nlpcn_mode)
        od_format = self.opendistro_format if op is Op.SQL and flavor == "opendistro" else None
        use_default = od_format is not None and od_format.mode == "default"
        if use_default:
            params = ()
        if op in (Op.SQL_GET, Op.NLPCN_EXPLAIN_GET):
            if not isinstance(sql_query, str) or not sql_query.strip():
                raise ValueError(f"{op.name} 需要非空 sql_query 参数")
            params += (("sql", sql_query),)
        check_mrs = getattr(runtime, "is_mrs_node", None)
        # A gateway can hide the MRS port and identity while keeping OpenDistro SQL.
        preference = (runtime.count_preference
                      if op in {Op.COUNT, Op.SEARCH_COUNT, Op.SEARCH_SIGNALS, Op.SEARCH_DATE_COUNTS}
                      and check_mrs is not None and (flavor == "opendistro" or check_mrs(runtime.nodes.nodes[0]))
                      else None)
        if preference:
            params += (("preference", preference),)
        from .date_counts import DateCountRequest

        plain_text_body: str | None = None
        if op is Op.SEARCH_EXISTS_BATCH:
            if type(body) is not ExistsBatch:
                raise ValueError("SEARCH_EXISTS_BATCH 只接受 ExistsBatch")
            payload = None
        elif op is Op.SEARCH_DATE_COUNTS:
            if not isinstance(body, DateCountRequest) or type(body) is not DateCountRequest:
                raise ValueError("SEARCH_DATE_COUNTS 只接受 DateCountRequest")
            payload = body.body()
        elif op is Op.SEARCH_SCROLL_START:
            if type(body) is not ScrollStartRequest:
                raise ValueError("SEARCH_SCROLL_START 只接受 ScrollStartRequest")
            payload = body.body()
        elif op is Op.SEARCH_SCROLL_NEXT:
            if (not isinstance(body, Mapping) or set(body) != {"scroll", "scroll_id"}
                    or not isinstance(body.get("scroll_id"), str) or not body["scroll_id"]):
                raise ValueError("SEARCH_SCROLL_NEXT 只接受 scroll 与非空 scroll_id")
            payload = dict(body)
        elif op is Op.SEARCH_SCROLL_CLEAR:
            ids = body.get("scroll_id") if isinstance(body, Mapping) else None
            if (not isinstance(body, Mapping) or set(body) != {"scroll_id"}
                    or not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i and i != "_all" for i in ids)):
                raise ValueError("SEARCH_SCROLL_CLEAR 只接受非空 scroll_id 列表")
            payload = {"scroll_id": list(ids)}
        elif op is Op.OPENDISTRO_EXPLAIN:
            if (not isinstance(body, Mapping) or set(body) != {"query"} or not isinstance(body.get("query"), str)
                    or not re.match(r"\s*SELECT\b", body["query"], re.I)):
                raise ValueError("OPENDISTRO_EXPLAIN 只接受 SELECT 查询")
            payload = dict(body)
        elif op is Op.SEARCH_SAMPLE:
            if not isinstance(body, SampleRequest):
                raise ValueError("SEARCH_SAMPLE 只接受 SampleRequest")
            payload: Mapping[str, Any] | None = body.body()
            if legacy:
                payload = {key: payload[key] for key in ("size", "_source")}
        elif op is Op.SEARCH_MATCH:
            if type(body) is not MatchRequest:
                raise ValueError("SEARCH_MATCH only accepts MatchRequest")
            payload = body.body()
        elif op is Op.SEARCH_LITERAL:
            if type(body) is not LiteralRequest:
                raise ValueError("SEARCH_LITERAL only accepts LiteralRequest")
            payload = body.body()
        elif op is Op.SEARCH_EXISTS:
            if not isinstance(body, ExistsRequest):
                raise ValueError("SEARCH_EXISTS 只接受 ExistsRequest")
            payload = body.body()
        elif op is Op.SEARCH_EXISTS_NAMED:
            if type(body) is not NamedExistsRequest:
                raise ValueError("SEARCH_EXISTS_NAMED 只接受 NamedExistsRequest")
            payload = body.body()
        elif op is Op.SEARCH_SIGNALS:
            if body is not None:
                raise ValueError("SEARCH_SIGNALS 的请求体是固定的")
            payload = {"size": 0, "track_total_hits": True, "aggs": {"seq_no": {"max": {"field": "_seq_no"}}}}
        elif op is Op.SEARCH_COUNT:
            if body is not None:
                raise ValueError("SEARCH_COUNT 的请求体是固定的")
            payload = {"size": 0} if legacy else {"size": 0, "track_total_hits": True}
        else:
            if isinstance(body, (SampleRequest, ExistsRequest, ExistsBatch, NamedExistsRequest, MatchRequest, DateCountRequest, ScrollStartRequest)):
                raise ValueError(f"{op.name} 不接受此类搜索请求")
            if body is not None and op.method not in ("POST", "DELETE"):
                raise ValueError(f"{op.name} 不带请求体")
            payload = body
            if (effective_nlpcn_mode == "sql_text" and op in (Op.SQL, Op.NLPCN_EXPLAIN)
                    and (flavor == "nlpcn" or op is Op.NLPCN_EXPLAIN)
                    and isinstance(body, Mapping) and isinstance(body.get("sql"), str)):
                plain_text_body = body["sql"]
        if op.method == "POST" and payload is None and op not in (
            Op.SQL_CLOSE, Op.TASK_CANCEL, Op.TASK_CANCEL_WAIT, Op.SEARCH_EXISTS_BATCH,
        ):
            raise ValueError(f"{op.name} 需要请求体")
        url = path + ("?" + urlencode(params) if params else "")
        headers = {"Accept": "application/json"}
        data = None
        if plain_text_body is not None:
            data = plain_text_body.encode("utf-8")
            headers["Content-Type"] = "text/plain; charset=utf-8"
        elif payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        elif op is Op.SEARCH_EXISTS_BATCH:
            headers["Content-Type"] = "application/x-ndjson"
        if opaque_id:
            headers["X-Opaque-Id"] = opaque_id
        default_stage, setting = _OPERATIONS[op]
        display_index = ""
        if sql_index is not None:
            display_index = f"（索引 {check_index(sql_index)}）"
        if op is Op.SQL:
            setting = _SQL_SETTINGS.get(flavor, setting)
            self.sql_recovery = ""
        unavailable_path: EsError | None = None
        unavailable_format: EsError | None = None
        default_format_retry: EsError | None = None
        default_format_retry_headers: Mapping[str, str] = {}
        unavailable_native_count: EsError | None = None
        preferred_native_count = False
        bucket_rejection: EsError | None = None
        group_fetch_size: int | None = None
        unsupported_preference: EsError | None = None
        last_retried_http_diagnostic: str | None = None

        def observe(status: int | None, error: BaseException | None = None) -> None:
            display_path = getattr(runtime, "path_prefix", "") + (path.replace(task, "<本次任务>") if task else path)
            if preferred_native_count:
                display_path += "?format=json"
            elif unavailable_format is not None:
                display_path += "?format=json" if sql_format_fallback == "json" else "（未指定返回格式）"
            elif use_default:
                display_path += "（未指定返回格式）"
            elif (op is Op.SQL and isinstance(error, EsError)
                  and (is_jdbc_date_conversion_error(error) or is_sql_duplicate_field_error(error)
                       or error.scroll_context_limit and payload and "fetch_size" in payload)):
                display_path += "?format=jdbc"
            display_path += display_index
            if isinstance(error, BasicAuthBlocked):
                line = diagnostic(stage or default_stage, op.method, display_path, status=status)
                action = "已停止重试" if error.request_sent else "请求已在本地拦截"
                line += f"。{action}。{error}"
            elif isinstance(error, EsTlsHandshakeError):
                line = error.diagnostic
            else:
                mrs_detected = callable(check_mrs) and self.last_node is not None and check_mrs(self.last_node)
                line = diagnostic(stage or default_stage, op.method, display_path, status=status, error=error,
                                  setting=setting, mrs_detected=mrs_detected)
            if isinstance(error, EsNodeIdentityRejected):
                line += f" {error}"
            elif isinstance(error, AllNodesFailed):
                rejected = next((reason for _, reason in error.attempts if isinstance(reason, EsNodeIdentityRejected)), None)
                if rejected is not None:
                    line += f" {rejected}"
            if error is not None:
                if status is None and last_retried_http_diagnostic is not None:
                    line += f" 重试前收到的服务端应答。{last_retried_http_diagnostic}"
                if unavailable_path is not None:
                    line += f" 此前已尝试：{unavailable_path.diagnostic}"
                if unavailable_format is not None:
                    line += f" 此前已尝试：{unavailable_format.diagnostic}"
                if default_format_retry is not None and use_default:
                    line += f" 此前已尝试：{default_format_retry.diagnostic}"
                if unavailable_native_count is not None:
                    line += f" 此前已尝试：{unavailable_native_count.diagnostic}"
                if bucket_rejection is not None:
                    line += f" 此前已尝试原分组请求和每批 {group_fetch_size} 个分组。{bucket_rejection.diagnostic}"
                if unsupported_preference is not None:
                    line += f" 此前已尝试：{unsupported_preference.diagnostic}"
                error.diagnostic = line
            if self.trace is not None:
                self.trace(line)

        concurrency = getattr(runtime, "build_concurrency", None)
        caller_check = check
        runtime_check = None if op is Op.SEARCH_SCROLL_CLEAR else getattr(runtime, "build_check", None)

        def check() -> None:
            if runtime_check is not None:
                runtime_check()
            if caller_check is not None:
                caller_check()
        request_timeout = float(timeout_s or self.timeout_s)
        attempt_timeout = request_timeout
        timed_out_with: float | None = None
        attempts = max(1, int(self.max_attempts if max_attempts is None else max_attempts))
        recovery_window = max(0.0, self.retry_window_s if retry_window_s is None else float(retry_window_s))
        # Timed value probes own a server execution deadline; recovering them must
        # not silently extend it. Normal calls have a separate per-unit recovery
        # window, never an elapsed build/conversation budget.
        bounded_probe = op in {Op.SEARCH_MATCH, Op.SEARCH_LITERAL, Op.TASK_CANCEL_WAIT}
        started = time.monotonic()
        deadline = started + (request_timeout if bounded_probe else max(request_timeout, recovery_window))
        inherited_callback, inherited_context = _progress_context.get()
        callback = progress or self.progress or inherited_callback
        context = {**inherited_context, **self.request_context, **(request_context or {})}
        pressure_probe = getattr(self.transport, "pressure_snapshot", None)

        def read_pressure() -> dict[str, tuple[int, int]] | None:
            remaining = min(2.0, max(0.0, deadline - time.monotonic()))
            if isinstance(self.transport, RequestsTransport):
                return self.transport.pressure_snapshot(
                    remaining, trace=self.trace, all_breakers=require_sql_shard_evidence,
                )
            return pressure_probe(remaining)

        sql_query_op = op is Op.SQL and payload and "query" in payload and flavor in {"opendistro", "opensearch"}
        cursor_page = (op is Op.SQL and payload and "cursor" in payload) or op is Op.SEARCH_SCROLL_NEXT
        scroll_node = None
        if isinstance(self.transport, RequestsTransport):
            if op is Op.SEARCH_SCROLL_NEXT:
                scroll_node = self._native_scroll_nodes.get(payload["scroll_id"])
            elif op is Op.SEARCH_SCROLL_CLEAR:
                ids = payload["scroll_id"]
                if len(ids) == 1:
                    scroll_node = self._native_scroll_nodes.pop(ids[0], None)
                else:
                    for scroll_id in ids:
                        self._native_scroll_nodes.pop(scroll_id, None)
        track_pressure = pressure_probe is not None and (sql_query_op or guard_sql_shards)
        initial_pressure = read_pressure() if track_pressure and not guard_sql_shards else None
        legacy_load_evidence: tuple[str, ...] | None = None
        local_pressure = False
        partial_response: EsResponse | None = None
        raw_available = confirm_sql_rows is not None
        raw_issue = ""

        def mark_pressure() -> None:
            nonlocal local_pressure
            local_pressure = True
            if hasattr(runtime, "last_search_pressure_at"):
                runtime.last_search_pressure_at = time.monotonic()

        def confirm_raw(jdbc: Mapping[str, Any]) -> tuple[bool, bool]:
            """Confirm the same rows using a separate execution with shard counts."""
            nonlocal raw_available, raw_issue
            remaining = min(request_timeout, 5.0, deadline - time.monotonic())
            if jdbc.get("cursor"):
                raw_issue = "JDBC 返回了分页游标，JSON 无法核对同一页。"
                return False, False
            if not raw_available or remaining <= 0:
                return False, False
            check()
            raw_status = None
            raw_path = path + "?format=json"
            raw_data = data
            proof = "SQL JSON"

            def fetch_confirmation() -> Any:
                nonlocal raw_status
                request_check()
                raw_status, raw_headers, raw_text, _ = self.transport.send(
                    op.method, raw_path, raw_data, headers,
                    min(remaining, max(0.001, deadline - time.monotonic())), retry_nodes=False,
                )
                raw = json.loads(raw_text) if raw_text else None
                raw_error = parse_error(raw_status, raw, raw_headers, flavor=flavor)
                if raw_error is not None:
                    raise raw_error
                return raw

            try:
                plan = None
                verify_index = sql_count_search_index
                verification_filter = "hits.total,_shards,timed_out,terminated_early,error,status"
                if sql_top_n_wire is not None and sql_index is not None:
                    from .shard_top_n import top_n_search, verified_top_n

                    proof = "本次 SQL 的查询计划"
                    raw_path = path + "/_explain?format=jdbc"
                    plan = top_n_search(fetch_confirmation(), sql_index, sql_top_n_wire)
                    if plan is None:
                        raw_issue = "无法用该 SQL 计划核对分组排名。"
                        raw_available = False
                        return False, False
                    verify_index = sql_index
                    raw_data = json.dumps(plan["body"], ensure_ascii=False).encode("utf-8")
                    verification_filter += ",aggregations"
                    proof = "同一查询计划的原生搜索"
                elif sql_count_search_index is not None:
                    raw_data = b'{"size":0,"track_total_hits":true}'
                    proof = "同一索引范围的原生计数"
                if verify_index is not None:
                    search_path, _ = _path(Op.SEARCH_COUNT, index=verify_index, task=None, flavor=None)
                    raw_path = search_path + "?" + urlencode({
                        "allow_partial_search_results": "false", "filter_path": verification_filter,
                    })
                raw = fetch_confirmation()
                failed = _failed_shards(raw)
                if _search_incomplete(raw):
                    return False, True
                if failed is None:
                    raw_available = False
                    raw_issue = f"{proof}没有提供分片状态。"
                    return False, False
                if plan is not None:
                    matches = verified_top_n(plan, raw, jdbc)
                elif sql_count_search_index is not None:
                    total = raw.get("hits", {}).get("total")
                    matches = (isinstance(total, Mapping) and total.get("relation") == "eq"
                               and type(total.get("value")) is int and jdbc.get("datarows") == [[total["value"]]])
                else:
                    matches = confirm_sql_rows(jdbc, raw)
                if matches:
                    return True, False
                raw_issue = f"{proof}无法核对 JDBC 返回的数据。"
                return False, False
            except (EsError, EsTimeout, ConnectError, OSError, TypeError, ValueError, AttributeError) as error:
                if isinstance(error, AuthRejected) or isinstance(error, EsError) and is_auth_rejected(error):
                    raise
                if self.trace is not None:
                    self.trace(diagnostic("核对 SQL 查询的分片结果", op.method, raw_path + display_index,
                                          status=raw_status, error=error, setting=setting))
                if isinstance(error, EsError) and error.status in {400, 403, 404, 405}:
                    raw_available = False
                raw_issue = (f"读取{proof}失败。" if raw_status is None
                             else f"读取{proof}失败（HTTP {raw_status}）。")
                if (sql_count_search_index is not None or sql_top_n_wire is not None) and (
                    isinstance(error, EsError) and (is_opaque_sql_failure(error) or is_transient_error(error))
                ):
                    return False, True
                return False, False

        def emit(event: str, attempt: int, *, error: BaseException | None = None, delay: float = 0.0,
                 message_override: str | None = None, previous_timeout: float | None = None,
                 next_timeout: float | None = None) -> None:
            if callback is None:
                return
            if event == "request_retry":
                shared_wait = getattr(concurrency, "backoff_remaining", None)
                if shared_wait is not None:
                    delay = max(delay, shared_wait())
            category = classify(error) if isinstance(error, EsError) else "auth" if isinstance(error, AuthRejected) else "network"
            if isinstance(error, EsError) and is_heavy_query_error(error):
                category = "reduce_request"
            opaque = is_opaque_sql_failure(error)
            memory_protection = is_memory_protection(error)
            if isinstance(error, EsError) and error.type == "partial_shard_response":
                category = "busy"
            cause = _retry_cause(error, previous_timeout)
            if event == "request_retry":
                prefix = f"Elasticsearch {stage or default_stage}，{op.method} {path}"
                if field := context.get("field"):
                    prefix += f"（字段 {field}）"
                next_action = f"等待 {delay:.1f} 秒后重试第 {attempt + 1} 次请求"
                if next_timeout is not None:
                    next_action += f"，本次最多等待 {next_timeout:g} 秒"
                if isinstance(error, EsError) and error.type == "partial_shard_response":
                    cause += "，本次查询可能缺少分片"
                elif memory_protection:
                    cause += "，集群处于内存保护"
                elif opaque and is_load_rejection(error):
                    cause += "，已观察到负载拒绝证据"
                elif opaque:
                    cause += "，ES 繁忙或短时不可用，服务端未说明原因"
                    if getattr(concurrency, "report_possible_load", None):
                        cause += "，已保守限制并发"
                message = f"{prefix}，{cause}。{next_action}。"
            elif event == "request_recovered":
                message = f"Elasticsearch 已恢复，本次请求在第 {attempt} 次尝试后完成。"
            elif memory_protection:
                message = "集群处于内存保护，本次自动恢复等待已结束，请求未完成。请稍后再试、缩小查询范围，或请管理员检查集群堆内存与内存保护阈值。"
            elif opaque:
                message = "ES 自动恢复等待已结束，服务端仍未说明具体原因。请缩小查询范围，或请管理员检查搜索队列和请求内存保护。"
            else:
                message = "Elasticsearch 本次请求未完成，已停止重试并保留具体错误。"
            event_data = {key: value for key, value in context.items() if key in {"phase", "index", "field"}}
            event_data.update(event=event, operation=op.name, stage=stage or default_stage,
                              index=index or sql_index or event_data.get("index"), attempt=attempt,
                              max_attempts=attempts, delay_s=delay, elapsed_s=time.monotonic() - started,
                              message=message_override or message, reason=category, method=op.method, path=path,
                              cause=cause)
            try:
                callback(event_data)
            except Exception:  # A display callback cannot alter a database result.
                pass

        def request_check() -> None:
            check()
            if time.monotonic() >= deadline:
                raise EsTimeout("Elasticsearch 单次请求恢复等待已结束")

        last_error: BaseException | None = None
        # The one-time API compatibility fallback is independent of transient retries.
        for physical_request in range(1, attempts + 3):
            fallback_used = any((unavailable_path, unavailable_format, unavailable_native_count,
                                 bucket_rejection, unsupported_preference))
            native_sql = preferred_native_count or unavailable_format is not None and sql_format_fallback == "json"
            attempt = physical_request - int(fallback_used) - int(default_format_retry is not None)
            check()
            try:
                if concurrency is not None:
                    concurrency.wait_backoff(request_check, deadline=deadline)
                request_check()
            except TimeoutError:
                if partial_response is not None:
                    emit("request_failed", attempt - 1, error=last_error, message_override=partial_response.sql_shard_notice)
                    return partial_response
                if last_error is not None:
                    if is_opaque_sql_failure(last_error) or is_memory_protection(last_error):
                        last_error.recovery_exhausted = True
                        observe(last_error.status, last_error)
                    emit("request_failed", attempt - 1, error=last_error)
                    raise last_error from None
                raise
            remaining = min(attempt_timeout, deadline - time.monotonic())
            response_headers: Mapping[str, str] = {}
            status: int | None = None
            error: BaseException | None = None
            server_search_timeout = False
            parsed = None
            admitted = False
            known_incomplete = False
            attempt_started = time.monotonic()
            pressure_before = read_pressure() if track_pressure and guard_sql_shards else initial_pressure
            if (verify_native_count is not None and default_format_retry is None and not use_default
                    and (require_sql_shard_evidence or getattr(runtime, "pressure_counters_readable", True) is False)
                    and not fallback_used and payload and "fetch_size" not in payload):
                preferred_native_count = native_sql = True
                raw_available = False
                url = path + "?format=json"
            try:
                # Reentrant with SQLAlchemy's existing statement admission.
                # Direct metadata/search requests now obey the same source cap.
                if (concurrency is not None and hasattr(concurrency, "acquire_statement")
                        and _inherited_statement.get() is not concurrency):
                    concurrency.acquire_statement(request_check)
                    admitted = True
                remaining = min(attempt_timeout, deadline - time.monotonic())
                if timed_out_with is not None and remaining <= timed_out_with:
                    raise last_error
                wire_data = data
                if op in _SEARCH_WITH_SERVER_TIMEOUT:
                    # Leave time to receive the response. Search execution is
                    # bounded even if the caller disconnects through a gateway.
                    server_ms = max(1, int((remaining - min(2.0, remaining / 5)) * 1000))
                    if bounded_probe:
                        server_ms = min(server_ms, max(1, int(body.timeout_s * 1000)))
                    wire_data = json.dumps({**payload, "timeout": f"{server_ms}ms"}, ensure_ascii=False).encode("utf-8")
                elif op is Op.SEARCH_EXISTS_BATCH:
                    wire_data = body.body(remaining)
                transport_options = {"retry_nodes": retry_nodes and not cursor_page}
                if scroll_node is not None:
                    transport_options["native_scroll_node"] = scroll_node
                if (isinstance(self.transport, RequestsTransport) and op is Op.SQL and payload and "query" in payload
                        and 0 < recovery_window <= request_timeout):
                    transport_options["reserve_sql_failover"] = True
                status, response_headers, text, node = self.transport.send(
                    op.method, url, wire_data, headers, remaining, **transport_options)
                self.last_node = node
                try:
                    parsed = json.loads(text) if text else None
                except ValueError:
                    parsed = None
                if (op in (Op.SEARCH_SCROLL_START, Op.SEARCH_SCROLL_NEXT) and isinstance(self.transport, RequestsTransport)
                        and isinstance(parsed, Mapping) and node is not None):
                    scroll_id = parsed.get("_scroll_id")
                    if isinstance(scroll_id, str) and scroll_id and scroll_id != "_all":
                        # Keep the origin even for a rejected partial response so
                        # its cleanup cannot rotate to another configured node.
                        self._native_scroll_nodes[scroll_id] = node
                error = parse_error(status, parsed, response_headers, text=text if parsed is None else "", flavor=flavor)
                _mark_mrs_unavailable(error, status, node, runtime)
                if isinstance(error, EsError) and op is Op.SQL and payload and "query" in payload:
                    error.sql_operation = True
                if error is None and (op in _SHARD_OPERATIONS or native_sql) and isinstance(parsed, Mapping):
                    shards = parsed.get("_shards")
                    known_incomplete = guard_sql_shards and _search_incomplete(parsed)
                    if known_incomplete:
                        mark_pressure()
                    elif parsed.get("timed_out") is True:
                        server_search_timeout = op in _SEARCH_WITH_SERVER_TIMEOUT
                        error = EsError(status, "搜索未在时限内完成", type="timeout_exception", flavor=flavor)
                    elif (_failed_shards(parsed) or 0) > 0:
                        failures = shards.get("failures", []) if isinstance(shards, Mapping) else []
                        error = parse_error(status, {"error": {"type": "partial_shard_response", "reason": "搜索有分片失败",
                                                              "failed_shards": failures}}, flavor=flavor)
                default_native = use_default and url == path and isinstance(parsed, Mapping) and "hits" in parsed
                if error is None and not _valid_response(op, parsed, flavor, payload, native_sql=native_sql or default_native):
                    stripped = text.strip()
                    kind = ("empty_response" if not stripped else "truncated_json_response" if parsed is None and stripped.startswith(("{", "["))
                            else "non_json_response" if parsed is None and stripped != "null" else "unexpected_response")
                    error = EsError(status, "应答格式与接口不符", type=kind, flavor=flavor)
                if error is None and preferred_native_count and (
                    _failed_shards(parsed) is None or not verify_native_count(parsed)
                ):
                    error = EsError(status, "原生 JSON 未提供可核验的计数或分组数据",
                                    type="unexpected_response", flavor=flavor)
                if od_format is not None and od_format.mode is None and not native_sql and error is None:
                    od_format.mode = "default" if use_default else "jdbc"
            except (EsError, EsTimeout, ConnectError, OSError) as cause:
                error = cause
                if isinstance(cause, EsError) or isinstance(cause, BasicAuthBlocked) and cause.request_sent:
                    status = cause.status
            finally:
                if admitted:
                    concurrency.release_statement(time.monotonic() - attempt_started, error=error)
            if error is not None and op in (Op.SEARCH_SCROLL_START, Op.SEARCH_SCROLL_NEXT) and isinstance(parsed, Mapping):
                scroll_id = parsed.get("_scroll_id")
                if isinstance(scroll_id, str) and scroll_id and scroll_id != "_all":
                    try:
                        self.call(Op.SEARCH_SCROLL_CLEAR, body={"scroll_id": [scroll_id]},
                                  timeout_s=min(15.0, request_timeout), retry_window_s=0, max_attempts=1,
                                  sql_index=sql_index)
                    except (EsError, ConnectError, OSError):
                        pass
            opaque = is_opaque_sql_failure(error)
            load_evidence = ()
            counters_stable = False
            if pressure_before is not None and ((opaque and legacy_load_evidence is None)
                                                or guard_sql_shards and error is None and _failed_shards(parsed) is None):
                pressure_after = read_pressure()
                if pressure_after is not None:
                    common = pressure_before.keys() & pressure_after.keys()
                    load_evidence = tuple(name for pos, name in enumerate(("search_queue", "request_breaker"))
                                          if any(pressure_after[node][pos] > pressure_before[node][pos]
                                                 for node in common))
                    counters_stable = pressure_before == pressure_after
            if opaque:
                if not guard_sql_shards:
                    if legacy_load_evidence is None:
                        legacy_load_evidence = load_evidence
                    load_evidence = legacy_load_evidence
                error.load_evidence = load_evidence
            new_rejections = "search_queue" in load_evidence
            new_breaker_trips = "request_breaker" in load_evidence
            new_load = new_rejections or new_breaker_trips
            if new_load or opaque or (op in _SHARD_OPERATIONS and isinstance(error, EsError) and is_rejected_work(error)):
                mark_pressure()
            if guard_sql_shards and error is None:
                last_pressure = getattr(runtime, "last_search_pressure_at", None)
                source_pressure = last_pressure is not None and last_pressure >= started
                exact = _failed_shards(parsed) is not None
                uncertain = not exact and (
                    require_sql_shard_evidence or new_load or (local_pressure or source_pressure) and not counters_stable
                )
                raw_failed = False
                if uncertain and not native_sql:
                    confirmed, raw_failed = confirm_raw(parsed)
                    uncertain = not confirmed
                if known_incomplete or uncertain:
                    if parsed.get("terminated_early") is True:
                        reason = "Elasticsearch 报告本次 SQL 搜索提前结束。"
                    elif known_incomplete or raw_failed:
                        reason = "Elasticsearch 报告本次 SQL 搜索有分片失败或超时。"
                    elif new_rejections:
                        reason = "本次 SQL 查询期间，Elasticsearch 的搜索拒绝计数上升，无法确认 SQL 返回了所有分片。"
                    elif new_breaker_trips:
                        reason = "本次 SQL 查询期间，Elasticsearch 的内存保护触发计数上升，无法确认 SQL 返回了所有分片。"
                    elif local_pressure or source_pressure:
                        reason = "本次查询期间此数据源出现搜索拒绝或暂时错误，但无法核验 SQL 返回的分片是否齐全。"
                    else:
                        reason = "SQL 插件没有返回可核验的分片状态，无法确认这条查询的结果是否齐全。"
                    if require_sql_shard_evidence and not (known_incomplete or raw_failed):
                        reason += raw_issue
                    notice = (reason + "当前结果可能少算，不能作为确定的总数或用于完整 CSV。"
                              "请在负载降低后重试，或请管理员将 search.default_allow_partial_results 设为 false。")
                    all_shards_failed = (_failed_shards(parsed) or 0) > 0 and parsed["_shards"].get("successful") == 0
                    if not all_shards_failed:
                        partial_response = EsResponse(status, response_headers, parsed, text, node, group_fetch_size, notice)
                    if not all_shards_failed and (
                        not (known_incomplete or raw_failed or new_load) or cursor_page or parsed.get("cursor")
                    ):
                        observe(status, EsError(status, notice, type="partial_shard_response", flavor=flavor))
                        emit("request_failed", attempt, message_override=notice)
                        return partial_response
                    error = EsError(status, reason, type="partial_shard_response", flavor=flavor)
            observe(status, error)
            if error is None:
                if op is Op.SEARCH_DATE_COUNTS:
                    check()
                confirmed = getattr(concurrency, "confirm_es_search_success", None)
                # Interface probes and SQL metadata do not prove that an index
                # search recovered. The response has already passed decoding,
                # result-shape and shard checks above; no second permit needed.
                data_read = op in _SHARD_OPERATIONS and (
                    op not in (Op.SQL, Op.SQL_GET) or sql_index and (
                        payload and ("cursor" in payload or re.match(r"\s*(?:SELECT|WITH)\b", str(payload.get("query") or payload.get("sql") or ""), re.I))
                        or sql_query and re.match(r"\s*(?:SELECT|WITH)\b", sql_query, re.I)
                    )
                )
                if op is Op.SEARCH_EXISTS_BATCH and concurrency is not None:
                    for item in parsed["responses"]:
                        if isinstance(item, Mapping) and type(item.get("status")) is int:
                            child_error = parse_error(item["status"], item, {}, flavor=flavor)
                            if child_error is not None and concurrency.report_rejection(child_error):
                                break
                batch_completed = (op is Op.SEARCH_EXISTS_BATCH and len(parsed["responses"]) == len(body.searches)
                                   and all(isinstance(item, Mapping) and "hits" in item and "error" not in item
                                           and not item.get("timed_out") and _failed_shards(item) == 0
                                           for item in parsed["responses"]))
                if confirmed is not None and (data_read or batch_completed):
                    confirmed()
                if unavailable_path is not None:
                    self.legacy_xpack_sql = legacy_xpack
                    if runtime is not None:
                        runtime.legacy_xpack_sql = legacy_xpack
                    self.sql_recovery = f"{unavailable_path.diagnostic} 已改用 POST {path}。"
                    if self.trace is not None:
                        self.trace(self.sql_recovery)
                if default_format_retry is not None and use_default and unavailable_format is None:
                    self.sql_recovery = f"{default_format_retry.diagnostic} 已去掉 format 参数，用服务端默认格式执行同一 SQL。"
                    if self.trace is not None:
                        self.trace(self.sql_recovery)
                    emit("request_recovered", attempt, message_override=self.sql_recovery)
                if unavailable_format is not None:
                    replacement = "JSON 格式" if sql_format_fallback == "json" else "服务端默认格式"
                    self.sql_recovery = f"{unavailable_format.diagnostic} 已改用{replacement}执行同一 SQL。"
                    if self.trace is not None:
                        self.trace(self.sql_recovery)
                    emit("request_recovered", attempt, message_override=self.sql_recovery)
                if unavailable_native_count is not None:
                    self.sql_recovery = f"{unavailable_native_count.diagnostic} 已使用 JDBC 执行同一条只读 SQL。"
                    if self.trace is not None:
                        self.trace(self.sql_recovery)
                if bucket_rejection is not None:
                    self.sql_recovery = (f"{bucket_rejection.diagnostic} 已将每批分组数调为 {group_fetch_size}，"
                                         "并重新执行同一条 SQL。")
                    if self.trace is not None:
                        self.trace(self.sql_recovery)
                    emit("request_recovered", attempt, message_override=self.sql_recovery)
                if unsupported_preference is not None and self.trace is not None:
                    self.trace("Elasticsearch 不接受 _primary_first，已用固定 preference 在相同节点顺序读取计数。")
                if attempt > 1 and unavailable_format is None and bucket_rejection is None:
                    emit("request_recovered", attempt)
                if (op is Op.SEARCH_SCROLL_NEXT and isinstance(parsed.get("_scroll_id"), str)
                        and parsed["_scroll_id"] and parsed["_scroll_id"] != "_all"
                        and payload["scroll_id"] != parsed["_scroll_id"]):
                    self._native_scroll_nodes.pop(payload["scroll_id"], None)
                return EsResponse(status=status, headers=response_headers, body=parsed, text=text, node=node,
                                  sql_group_fetch_size=group_fetch_size)
            if default_format_retry is not None and use_default and od_format is not None and od_format.mode is None:
                if (isinstance(error, (AuthRejected, PermissionDenied, BasicAuthBlocked))
                        or isinstance(error, EsError) and (
                            error.status in {401, 403} or is_auth_rejected(error) or is_permission_denied(error))):
                    emit("request_failed", attempt, error=error)
                    raise error
                # The format probe was inconclusive. Restore the original SQL
                # error and let its existing retry or special recovery run on JDBC.
                error = default_format_retry
                error.diagnostic += " 去掉 format 参数后仍未获得有效响应。"
                status, response_headers = error.status, default_format_retry_headers
                use_default = False
                url = path + "?" + urlencode(params)
            if (preferred_native_count and isinstance(error, EsError)
                    and not is_transient_error(error)
                    and (error.status in {400, 403, 404, 405} or error.type in {
                        "unexpected_response", "empty_response", "truncated_json_response", "non_json_response",
                    })):
                unavailable_native_count = last_error = error
                preferred_native_count = False
                url = path + ("?" + urlencode(params) if params else "")
                raw_issue = (
                    "SQL JSON 没有提供可核验的行和分片状态。" if error.status == 200
                    else f"SQL JSON 拒绝了这条查询（HTTP {error.status}）。"
                )
                continue
            if (op is Op.SQL and flavor == "xpack" and payload and "query" in payload
                    and unavailable_path is None and isinstance(error, EsError) and is_endpoint_missing(error)):
                unavailable_path = error
                last_error = error
                legacy_xpack = not legacy_xpack
                path, params = _path(op, index=index, task=task, flavor=flavor, legacy_xpack=legacy_xpack)
                url = path + ("?" + urlencode(params) if params else "")
                continue
            if (od_format is not None and od_format.mode is None and not od_format.tried_default
                    and payload and "query" in payload and "cursor" not in payload
                    and not native_sql and not use_default and isinstance(error, EsError)
                    and error.status not in {401, 403} and not is_auth_rejected(error)
                    and not is_permission_denied(error)):
                od_format.tried_default = True
                default_format_retry = last_error = error
                default_format_retry_headers = response_headers
                use_default = True
                url = path
                continue
            if (op is Op.SQL and flavor in {"opendistro", "opensearch"} and sql_format_fallback is not None
                    and payload and "query" in payload and "cursor" not in payload
                    and unavailable_format is None and unavailable_native_count is None and not use_default
                    and bucket_rejection is None
                    and isinstance(error, EsError)
                    and not is_auth_rejected(error) and not is_permission_denied(error)
                    and (is_jdbc_format_unavailable(error) and (od_format is None or sql_format_fallback == "json")
                         or sql_format_fallback == "json" and (
                             is_jdbc_date_conversion_error(error) or is_sql_duplicate_field_error(error)
                             or error.scroll_context_limit and "fetch_size" in payload))):
                unavailable_format = last_error = error
                url = path + ("?format=json" if sql_format_fallback == "json" else "")
                if sql_format_fallback == "json" and "fetch_size" in payload:
                    payload = {key: value for key, value in payload.items() if key != "fetch_size"}
                    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                continue
            if (op is Op.SQL and sql_group_fetch_bound is not None and not fallback_used
                    and payload and "query" in payload and "cursor" not in payload and "fetch_size" not in payload
                    and isinstance(error, EsError) and error.bucket_limit_exceeded and error.bucket_limit
                    and not is_auth_rejected(error) and not is_permission_denied(error)
                    and time.monotonic() < started + request_timeout):
                bucket_rejection = last_error = error
                group_fetch_size = min(sql_group_fetch_bound, error.bucket_limit)
                deadline = min(deadline, started + request_timeout)
                payload = {**payload, "fetch_size": group_fetch_size}
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                continue
            if (preference == "_primary_first" and isinstance(error, EsError) and error.status == 400
                    and "preference" in error.reason.lower() and "_primary_first" in error.reason):
                unsupported_preference = error
                last_error = error
                preference = "rubiksql-counts"
                runtime.count_preference = preference
                params = tuple((key, preference if key == "preference" else value) for key, value in params)
                url = path + "?" + urlencode(params)
                continue
            last_error = error
            if (bucket_rejection is not None and isinstance(error, EsError) and not is_auth_rejected(error)
                    and not is_permission_denied(error)
                    and (error.bucket_limit_exceeded or (
                        error.status == 503 and error.body_status == 503
                        and error.kinds() == {"searchphaseexecutionexception"}))):
                # The original request proved the limit. A legacy JDBC reply
                # to the smaller fetch may mask the shard cause behind a 503.
                error.verified_bucket_limit = bucket_rejection.bucket_limit
            # Authentication failures are never replayed, even if their class
            # inherits ConnectError. A backend timeout/limit needs smaller work.
            shard_retry = guard_sql_shards and isinstance(error, EsError) and error.type == "partial_shard_response"
            transient = (server_search_timeout or shard_retry or is_transient_error(error)
                         or isinstance(error, ConnectError) and not isinstance(error, (AuthRejected, PermissionDenied)))
            if isinstance(error, EsTlsHandshakeError) or type(error).__name__ in {"SSLError", "CertificateError", "SSLCertVerificationError"}:
                transient = False
            explicit_rejection = isinstance(error, EsError) and (is_rejected_work(error) or is_memory_protection(error))
            if cursor_page and transient and not explicit_rejection:
                # A cursor page can advance server state before its response is
                # lost. Replaying it could skip rows; restart the original query.
                transient = False
                error.cursor_ambiguous = True
                if not isinstance(error, EsError):
                    error.recovery = "restart_query"
                error.diagnostic = (getattr(error, "diagnostic", "") or "Elasticsearch 游标续页未完成。") + "游标可能已推进，未重发续页请求；请重新执行原查询以保证结果完整。"
            if transient and isinstance(error, EsError) and concurrency is not None:
                # Recovery eligibility is not proof of source-wide rejection.
                # Keep the original error/status; no synthetic 429 for gateways.
                reported = concurrency.report_rejection(error)
                if not reported:
                    feedback = (getattr(concurrency, "report_load_rejection", None) if is_load_rejection(error)
                                else getattr(concurrency, "report_possible_load", None) if is_opaque_sql_failure(error) else None)
                    if feedback is not None:
                        feedback(error)
            # During automatic dialect detection, a plain SQL 500 is enough to
            # try the next interface. Explicit rejection still uses recovery.
            try_other_sql = (try_other_sql_on_500 and op is Op.SQL and isinstance(error, EsError)
                             and error.status == 500 and not is_load_rejection(error) and not _request_timed_out(error))
            if not transient or try_other_sql or attempt >= attempts:
                if transient and partial_response is not None:
                    emit("request_failed", attempt, error=error, message_override=partial_response.sql_shard_notice)
                    return partial_response
                if transient and (is_opaque_sql_failure(error) or is_memory_protection(error)):
                    error.recovery_exhausted = True
                    observe(status, error)
                emit("request_failed", attempt, error=error)
                raise error
            nodes = getattr(runtime, "nodes", None)
            if (retry_nodes and status is not None and self.last_node is not None and nodes is not None
                    and not (explicit_rejection or shard_retry or server_search_timeout)):
                # A 200 HTML/truncated reply must also allow the next configured
                # endpoint to recover, rather than pinning to its gateway.
                nodes.failed(self.last_node)
            delay = _recovery_delay(attempt, response_headers)
            available = deadline - time.monotonic() - delay
            next_timeout = None
            if _request_timed_out(error):
                timed_out_with = max(timed_out_with or 0.0, remaining)
                next_timeout = min(attempt_timeout * 2, available)
            if available <= 0 or next_timeout is not None and next_timeout <= timed_out_with:
                if partial_response is not None:
                    emit("request_failed", attempt, error=error, message_override=partial_response.sql_shard_notice)
                    return partial_response
                if is_opaque_sql_failure(error) or is_memory_protection(error):
                    error.recovery_exhausted = True
                    observe(status, error)
                emit("request_failed", attempt, error=error)
                raise error
            if next_timeout is not None:
                attempt_timeout = next_timeout
            emit("request_retry", attempt, error=error, delay=delay,
                 previous_timeout=round(remaining, 1), next_timeout=round(next_timeout, 1) if next_timeout is not None else None)
            if status is not None and isinstance(error, EsError):
                last_retried_http_diagnostic = error.diagnostic
            # Keep cancellation responsive during a recovery wait.
            _recovery_wait(delay, check)
        raise AssertionError("unreachable retry state")

    def close(self) -> None:
        self.transport.close()

    def sample(self, index: str, request: SampleRequest, *, timeout_s: float | None = None,
               opaque_id: str | None = None, evidence: list[str] | None = None) -> EsResponse:
        try:
            return self.call(Op.SEARCH_SAMPLE, index=index, body=request, timeout_s=timeout_s, opaque_id=opaque_id)
        except EsError as error:
            # Old servers may reject the random_score field or track_total_hits.
            if error.status not in (400, 403, 413) and error.type != "unexpected_response":
                raise
            if evidence is not None and error.diagnostic:
                evidence.append(error.diagnostic)
        # Compatibility fallback is a new, bounded request unit; a recovered
        # outage must not consume its old single-attempt timeout in advance.
        response = self.call(Op.SEARCH_SAMPLE, index=index, body=request, timeout_s=timeout_s, opaque_id=opaque_id,
                             legacy=True, stage="改用普通搜索读取样本")
        if evidence is not None:
            evidence.append("已改用普通搜索读取样本。")
        return response


class RequestsTransport:
    """网络失败与 502 / 503 / 504 换节点；拒绝响应交回客户端统一退避。"""

    def __init__(self, runtime: EsRuntime, *, on_switch: Callable[[tuple[str, int], BaseException], None] | None = None) -> None:
        self.runtime = runtime
        self.session = runtime.new_session()
        self._kerberos_sessions: dict[tuple[str, int], Any] = {}
        self.on_switch = on_switch
        self._pressure_readable = True

    def pressure_snapshot(
        self, timeout_s: float, *, trace: Callable[[str], None] | None = None, all_breakers: bool = False,
    ) -> dict[str, tuple[int, int]] | None:
        """Read numeric load counters once with this source's existing credentials."""
        if not self._pressure_readable or not getattr(self.runtime, "pressure_counters_readable", True) or timeout_s <= 0:
            return None
        endpoint = "/_nodes/stats/thread_pool,breaker"
        display_path = getattr(self.runtime, "path_prefix", "") + endpoint
        breaker_filter = "nodes.*.breakers.*.tripped" if all_breakers else "nodes.*.breakers.request.tripped"
        path = endpoint + "?" + urlencode({
            "filter_path": f"nodes.*.thread_pool.search.rejected,{breaker_filter},_nodes.failed,error,status",
        })

        def observe(status: int | None, error: BaseException | None = None) -> str:
            line = diagnostic("读取负载计数", "GET", display_path, status=status, error=error,
                              setting="cluster:monitor/nodes/stats")
            if trace is not None:
                trace(line)
            return line

        status = None
        try:
            status, headers, text, _ = self.send("GET", path, None, {"Accept": "application/json"},
                                               timeout_s, retry_nodes=False)
            try:
                body = json.loads(text) if text else None
            except ValueError:
                body = None
            error = parse_error(status, body, headers, text=text if body is None else "")
            if error is not None:
                if error.status == 401:
                    raise error
                observe(status, error)
                if is_permission_denied(error) or is_endpoint_missing(error):
                    self._pressure_readable = False
                    self.runtime.pressure_counters_readable = False
                return None
            if not isinstance(body, Mapping) or not isinstance(body.get("nodes"), Mapping):
                raise ValueError
            if body.get("_nodes", {}).get("failed", 0):
                observe(status, EsError(status, "", type="partial_node_stats"))
                return None
            counters = {}
            for node, data in body["nodes"].items():
                if not isinstance(data, Mapping):
                    raise ValueError
                rejected = data.get("thread_pool", {}).get("search", {}).get("rejected")
                breakers = data.get("breakers")
                if type(rejected) is not int or rejected < 0 or not isinstance(breakers, Mapping) or not breakers:
                    raise ValueError
                selected = breakers.values() if all_breakers else (breakers.get("request"),)
                trips = [breaker.get("tripped") if isinstance(breaker, Mapping) else None for breaker in selected]
                if any(type(tripped) is not int or tripped < 0 for tripped in trips):
                    raise ValueError
                counters[node] = (rejected, sum(trips))
            if not counters:
                raise ValueError
            observe(status)
            return counters
        except AuthRejected as error:
            observe(getattr(error, "status", status), error)
            raise
        except PermissionDenied as error:
            observe(getattr(error, "status", status), error)
            self._pressure_readable = False
            self.runtime.pressure_counters_readable = False
            return None
        except EsError as error:
            line = observe(status if status is not None else error.status, error)
            if error.status == 401:
                error.diagnostic = line
                raise
            return None
        except (ConnectError, OSError) as error:
            observe(status, error)
            return None
        except (ValueError, TypeError, AttributeError):
            observe(status, EsError(status or 200, "", type="unexpected_node_stats"))
            return None

    def send(self, method: str, path: str, body: bytes | None, headers: Mapping[str, str], timeout_s: float,
             *, retry_nodes: bool, reserve_sql_failover: bool = False,
             native_scroll_node: tuple[str, int] | None = None) -> tuple[int, Mapping[str, str], str, tuple[str, int] | None]:
        import requests
        from urllib3.util import Timeout
        from .auth import authenticated_request

        runtime = self.runtime
        concurrency = getattr(runtime, "build_concurrency", None)
        guard = _transport_guard
        guard_token = None
        if guard is not None:
            path, body, guard_token = guard.before_request(method, path, body, timeout_s)
        deadline = time.monotonic() + timeout_s
        reserve_sql_failover = reserve_sql_failover and retry_nodes and len(runtime.nodes.nodes) > 1
        first = True
        reserved = False
        last_rejected = False
        call_started = time.monotonic()

        def attempt(node: tuple[str, int]) -> tuple[int, Mapping[str, str], str, tuple[str, int]]:
            nonlocal first, reserved, last_rejected
            # Keep enough of a fixed SQL window for one alternate node to
            # have a larger timeout if the first node exhausts its share.
            reserved, first = first and reserve_sql_failover, False
            limit = min(deadline, time.monotonic() + timeout_s / 3) if reserved else deadline
            host, port = node
            url = runtime.base_url(node) + path
            started = time.monotonic()
            session = self.session
            if getattr(runtime, "auth_method", None) == "kerberos":
                if node not in self._kerberos_sessions:
                    self._kerberos_sessions[node] = runtime.new_session() if self._kerberos_sessions else self.session
                session = self._kerberos_sessions[node]
                runtime.prepare_kerberos_node(node, limit - time.monotonic())

            def send_request(verb: str, endpoint: str, payload: bytes | None, request_headers: Mapping[str, str]) -> Any:
                remaining = limit - time.monotonic()
                if remaining <= 0:
                    raise EsTimeout("Elasticsearch 请求超过超时时间")
                return authenticated_request(runtime, session, host, verb, endpoint, node=node, data=payload,
                                             headers=dict(request_headers),
                                             timeout=Timeout(total=remaining, connect=min(10.0, remaining), read=remaining),
                                             allow_redirects=False)

            def record_identity(content: str) -> None:
                validate = getattr(runtime, "check_node_identity", None)
                if validate is None:
                    return
                try:
                    root = json.loads(content)
                except ValueError:
                    return
                if isinstance(root, Mapping):
                    validate(node, root)

            try:
                needs_identity = getattr(runtime, "node_needs_identity", None)
                root_request = method == "GET" and path == "/"
                if needs_identity is not None and needs_identity(node):
                    if not runtime._cluster_uuid:
                        raise EsNodeIdentityRejected(
                            "Elasticsearch 核对备用地址。主地址的服务标识未确认，已跳过备用地址。"
                            "请先恢复主地址并确认 GET / 可读，核对 cluster:monitor/main 权限。")
                    probe = send_request("GET", runtime.base_url(node) + "/", None, {"Accept": "application/json"})
                    reuse_probe = False
                    try:
                        if probe.status_code == 200:
                            record_identity(probe.content.decode("utf-8", "replace"))
                        if needs_identity(node):
                            raise EsNodeIdentityRejected(
                                f"Elasticsearch 核对备用地址，GET /，HTTP {probe.status_code}。"
                                "无法确认备用地址属于同一个 Elasticsearch 服务，已跳过该地址。"
                                "请核对 HTTP 地址和 cluster:monitor/main 权限。")
                        reuse_probe = root_request
                    finally:
                        if not reuse_probe:
                            probe.close()
                    response = probe if reuse_probe else send_request(method, url, body, headers)
                else:
                    response = send_request(method, url, body, headers)
            except requests.exceptions.SSLError as exc:
                if is_client_certificate_alert(exc):
                    raise EsTlsClientCertificateRequired() from exc
                raise
            except requests.exceptions.ReadTimeout:
                if retry_nodes:
                    runtime.nodes.failed(node)
                raise EsTimeout(f"{host}:{port} 在 {timeout_s / 3 if reserved else timeout_s:g} 秒内没有返回") from None
            seconds = time.monotonic() - started
            text = response.content.decode("utf-8", "replace")
            if response.status_code == 200 and root_request:
                record_identity(text)
            operation_path = path.partition("?")[0]
            error = parse_error(response.status_code, None, response.headers, text=text,
                                flavor=_SQL_FLAVOR_BY_PATH.get(operation_path))
            _mark_mrs_unavailable(error, response.status_code, node, runtime)
            rejected = error is not None and (is_rejected_work(error) or is_memory_protection(error))
            last_rejected = rejected
            query_refused = error is not None and (is_permission_denied(error) or is_sql_duplicate_field_error(error))
            if response.status_code in (502, 503, 504) and not rejected and not query_refused:
                error = error or EsError(response.status_code, text[:300])
                if retry_nodes and _request_timed_out(error):
                    runtime.nodes.failed(node)
                raise error
            # SQLAlchemy's cursor already measures SQL statements. Direct HTTP
            # metadata/count/search calls need their own latency observation.
            if (concurrency is not None and error is None and operation_path not in _SQL_FLAVOR_BY_PATH
                    and operation_path != "/_nodes/stats/thread_pool,breaker"):
                concurrency.observe_http(seconds, group=f"es:http:{operation_path}")
            return response.status_code, dict(response.headers), text, node

        try:
            if native_scroll_node is not None:
                # Reuse the ordinary request/identity checks, but never rotate an
                # already-created native scroll because shared node order changed.
                res = attempt(native_scroll_node)
            elif not retry_nodes:
                node = runtime.nodes.order()[0]
                res = attempt(node)
            else:
                try:
                    res = runtime.nodes.run(attempt, on_switch=self.on_switch,
                                            should_try_next=lambda error: not isinstance(error, EsTlsHandshakeError)
                                            and (not _request_timed_out(error)
                                                 or reserved and deadline - time.monotonic() > timeout_s / 3)
                                            and (isinstance(error, EsNodeIdentityRejected) or should_switch(error)),
                                            should_advance=lambda _res: not last_rejected)
                except AllNodesFailed as failure:
                    if all(isinstance(error, EsNodeIdentityRejected) for _, error in failure.attempts):
                        raise failure.attempts[-1][1] from failure
                    for _, error in reversed(failure.attempts):
                        if isinstance(error, EsError):
                            raise error from failure
                    raise
            if guard is not None:
                guard.after_response(method, path, res[0], res[2], (time.monotonic() - call_started) * 1000.0, None, guard_token)
            return res
        except BaseException as exc:
            if guard is not None:
                guard.after_response(method, path, getattr(exc, "status", None), "", (time.monotonic() - call_started) * 1000.0, exc, guard_token)
            raise

    def close(self) -> None:
        for session in self._kerberos_sessions.values() if self._kerberos_sessions else (self.session,):
            try:
                session.close()
            except Exception:  # noqa: BLE001
                pass


def flatten_source(source: Mapping[str, Any], path: str) -> Any:
    """``_source`` 里按点分路径取值：先整键（``"address.city"`` 作为一个键），再逐层下钻；缺了返回 None。

    多字段子字段（``name.keyword``）不在 ``_source`` 里，取父字段的值。"""
    if path in source:
        return source[path]
    current: Any = source
    parts: Sequence[str] = path.split(".")
    i = 0
    while i < len(parts):
        if not isinstance(current, Mapping):
            # 停在标量上还剩路径：是多字段子字段（name.keyword 不在 _source 里），值就是父字段的值
            return current if i > 0 else None
        # 最长前缀优先：键本身可能含点
        for j in range(len(parts), i, -1):
            key = ".".join(parts[i:j])
            if key in current:
                current = current[key]
                i = j
                break
        else:
            return None
    return current
