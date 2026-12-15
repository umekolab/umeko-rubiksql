"""Allowlist-scoped, same-account Elasticsearch diagnostics without document output.

Only this invocation retains HTTP observations. Independent checks and the real
metadata fallback chain reuse them; cursor requests are never replayed. Doctor
never creates a slow query for cancellation or cancels another process's tasks.
"""

from __future__ import annotations

import email.utils
import json
import re
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

from ..net.tls import TlsOptions
from .client import EsHttpClient, ExistsBatch, ExistsRequest, MatchRequest, Op, SampleRequest, _failed_shards
from .errors import EsError, auth_schemes, classify
from .huawei import LOOPBACK_HINT, MRS_AUTHORIZATION_HINT, MRS_MEMORY_HINT, MRS_TLS_HINT, MRS_VERSION_HINT

__all__ = ["report"]
_ACTION = re.compile(r"(?:indices|cluster):[\w:/*-]+")
_TYPE = re.compile(r"^[A-Za-z0-9_.$-]{1,100}$")


def _failure(exc: Exception) -> str:
    """Keep untrusted reasons, document values, account names and tokens out."""
    from ..net.steps import StepFailure

    if isinstance(exc, StepFailure) and isinstance(exc.cause, Exception):
        return f"步骤 {exc.step}；{_failure(exc.cause)}"
    if isinstance(exc, EsError):
        kind = exc.root_cause_type or exc.type or "EsError"
        kind = kind if _TYPE.fullmatch(kind) else "EsError"
        reason = {"auth": "认证未通过", "permission": "接口或索引权限不足", "timeout": "请求超时",
                  "busy": "服务繁忙", "endpoint": "接口不可用", "sql": "SQL 或索引条件不被支持",
                  "server": "服务端执行失败"}.get(classify(exc), "响应未通过检查")
        actions = sorted(set(_ACTION.findall((exc.reason or "") + " " + (exc.details or ""))))
        return f"HTTP {exc.status} {kind}，{reason}" + (f"；缺少动作 {'、'.join(actions)}" if actions else "")
    kind = type(exc).__name__
    return f"{kind if _TYPE.fullmatch(kind) else 'Exception'}，检查未完成（不输出原始异常正文）"


def _safe(fn: Callable[[], Any], lines: list[str], label: str) -> Any:
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 — keep checking the remaining operations
        lines.append(f"  {label}：失败；{_failure(exc)}")
        return None


def _scale_value(value: Any) -> str:
    return str(value) if type(value) is int and value >= 0 else "未读到"


def _index_scale(client: _ObservedClient, relation: str, mapping: Any,
                 flavor: str, lines: list[str]) -> None:
    from .mapping import _merge_mappings, read_document_count

    tree = _safe(lambda: _merge_mappings(mapping.body)[0], lines,
                 f"{relation} 解析映射字段数") if mapping is not None else None
    fields = len(tree) if tree is not None else None
    mapping_ms = client.duration_ms(relation, Op.MAPPING)
    lines.append(f"  {relation} 映射字段数={_scale_value(fields)}，包含对象和多字段（{mapping_ms} 毫秒）")
    if isinstance(tree, Mapping):
        text_only = {
            name: info.get("analyzer") or info.get("search_analyzer") or "default"
            for name, info in tree.items()
            if info.get("kind") in ("text", "match_only_text", "search_as_you_type") and not info.get("keyword_child")
        }
        if text_only:
            analyzers = sorted({a for a in text_only.values() if isinstance(a, str) and _TYPE.fullmatch(a)})
            analyzer_desc = "、".join(analyzers) if analyzers else "未声明"
            match_function = "MATCH_QUERY" if flavor == "opendistro" else "MATCH"
            lines.append(f"  {relation} 无 keyword 子字段的分词 text 字段数={len(text_only)}（分词器：{analyzer_desc}；等值 = 可能匹配不到原文，建议使用 {match_function}）")
    count = _safe(lambda: read_document_count(client, relation, flavor=flavor), lines, f"{relation} 文档计数备用链")
    count_ms = client.duration_ms(relation, Op.COUNT, Op.SEARCH_COUNT)
    lines.append(f"  {relation} 文档计数：{'取得精确计数' if count is not None else '未取得精确计数'}；"
                 f"当前账号可见文档数={_scale_value(count)}（{count_ms} 毫秒）；"
                 "链为 _count → 必要时固定 _search，实际兼容降级见逐请求记录")
    response = _safe(lambda: client.call(Op.INDEX_STATS, index=relation, retry_window_s=0),
                     lines, f"{relation} 主分片索引统计")
    stats_ms = client.duration_ms(relation, Op.INDEX_STATS)
    stats = {}
    if response is not None and _failed_shards(response.body) == 0:
        stats = response.body
    count_stats = _scale_value(_result_stat(stats, "docs", "count"))
    size = _scale_value(_result_stat(stats, "store", "size_in_bytes"))
    size = f"{size} 字节" if size != "未读到" else size
    lines.append(f"  {relation} 主分片存储大小={size}，主分片统计文档数={count_stats}（{stats_ms} 毫秒）；"
                 "主分片统计可能包含 nested 内部文档")


def _result_stat(stats: Any, statistic: str, property_name: str) -> Any:
    for key in ("_all", "primaries", statistic, property_name):
        if not isinstance(stats, Mapping):
            return None
        stats = stats.get(key)
    return stats


def _endpoint_key(op: Op, kwargs: Mapping[str, Any], default_flavor: str | None) -> tuple[str, str]:
    flavor = kwargs.get("flavor") or default_flavor
    nlpcn_mode = kwargs.get("nlpcn_mode")
    if op in (Op.SQL, Op.SQL_GET):
        if flavor == "opendistro":
            return ("POST", "/_opendistro/_sql")
        if flavor == "opensearch":
            return ("POST", "/_plugins/_sql")
        if flavor == "nlpcn":
            if nlpcn_mode == "sql_query" or op is Op.SQL_GET:
                return ("GET", "/_sql?sql=...")
            if nlpcn_mode in ("sql_json", "sql_text"):
                return ("POST", "/_sql")
            return ("POST", "/_nlpcn/sql")
        return ("POST", "/_sql")
    if op in (Op.NLPCN_EXPLAIN, Op.NLPCN_EXPLAIN_GET):
        if nlpcn_mode == "sql_query" or op is Op.NLPCN_EXPLAIN_GET:
            return ("GET", "/_sql/_explain?sql=...")
        if nlpcn_mode in ("sql_json", "sql_text"):
            return ("POST", "/_sql/_explain")
        return ("POST", "/_nlpcn/sql/explain")
    mapping = {
        Op.ROOT: ("GET", "/"),
        Op.XPACK_INFO: ("GET", "/_xpack"),
        Op.CAT_PLUGINS: ("GET", "/_cat/plugins"),
        Op.AUTHENTICATE: ("GET", "/_security/_authenticate"),
        Op.HAS_PRIVILEGES: ("POST", "/_security/user/_has_privileges"),
        Op.RESOLVE_INDEX: ("GET", "/_resolve/index/{index}"),
        Op.RESOLVE_SCOPE: ("GET", "/_resolve/index/{index}"),
        Op.ALIASES: ("GET", "/{index}/_alias"),
        Op.ALL_ALIASES: ("GET", "/_alias"),
        Op.MAPPING: ("GET", "/{index}/_mapping"),
        Op.FIELD_CAPS: ("GET", "/{index}/_field_caps"),
        Op.COUNT: ("GET", "/{index}/_count"),
        Op.INDEX_SETTINGS: ("GET", "/{index}/_settings"),
        Op.INDEX_STATS: ("GET", "/{index}/_stats"),
        Op.SEARCH_COUNT: ("POST", "/{index}/_search"),
        Op.SEARCH_SAMPLE: ("POST", "/{index}/_search"),
        Op.SEARCH_DATE_COUNTS: ("POST", "/{index}/_search"),
        Op.SEARCH_EXISTS: ("POST", "/{index}/_search"),
        Op.SEARCH_MATCH: ("POST", "/{index}/_search"),
        Op.SEARCH_SIGNALS: ("POST", "/{index}/_search"),
        Op.SEARCH_SCROLL_START: ("POST", "/{index}/_search"),
        Op.SEARCH_SCROLL_NEXT: ("POST", "/_search/scroll"),
        Op.SEARCH_SCROLL_CLEAR: ("DELETE", "/_search/scroll"),
        Op.SEARCH_EXISTS_BATCH: ("POST", "/{index}/_msearch"),
        Op.CLUSTER_SETTINGS: ("GET", "/_cluster/settings"),
        Op.NODES_STATS: ("GET", "/_nodes/stats"),
        Op.TASKS_LIST: ("GET", "/_tasks"),
        Op.TASK_CANCEL: ("POST", "/_tasks/{task}/_cancel"),
        Op.TASK_CANCEL_WAIT: ("POST", "/_tasks/{task}/_cancel"),
        Op.SQL_CLOSE: ("POST", "/_sql/close"),
    }
    return mapping.get(op, (op.method, op.value[1]))


def _desensitized_error(exc: Exception) -> tuple[int | None, str]:
    if isinstance(exc, EsError):
        kind = exc.root_cause_type or exc.type or classify(exc) or "EsError"
        kind = kind if _TYPE.fullmatch(kind) else (classify(exc) or "EsError")
        return exc.status, kind
    kind = type(exc).__name__
    return None, kind if _TYPE.fullmatch(kind) else "Exception"


class _ObservedClient:
    """One report's observations, including denied endpoint results."""

    def __init__(self, client: EsHttpClient, observations: dict[Any, tuple[Any, float]], lines: list[str],
                 endpoints: dict[tuple[str, str], tuple[int | None, str]] | None = None,
                 lock: threading.Lock | None = None) -> None:
        self._client, self._observations = client, observations
        self._endpoints = endpoints if endpoints is not None else {}
        self._lock = lock if lock is not None else threading.Lock()
        self._closed = False
        self.sql_index: str | None = None
        self.stage = "SQL 检查"
        client.trace = lambda line: self._append_trace(lines, line)

    def _append_trace(self, lines: list[str], line: str) -> None:
        with self._lock:
            lines.append("    " + line)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def record_endpoint(self, method: str, endpoint: str, status: int | None, error_type: str) -> None:
        with self._lock:
            existing = self._endpoints.get((method, endpoint))
            if existing is None or (existing[1] != "OK" and error_type == "OK"):
                self._endpoints[(method, endpoint)] = (status, error_type)

    def call(self, op: Op, **kwargs: Any) -> Any:
        body = kwargs.get("body")
        reusable = op not in (Op.SQL_CLOSE, Op.TASK_CANCEL, Op.TASK_CANCEL_WAIT, Op.TASKS_LIST)
        if op is Op.SQL and isinstance(body, Mapping) and "cursor" in body:
            reusable = False
        body_key = json.dumps(body, sort_keys=True, ensure_ascii=False) if isinstance(body, Mapping) else repr(body)
        key = (op, kwargs.get("index"), kwargs.get("flavor"), kwargs.get("nlpcn_mode"), kwargs.get("legacy", False), body_key)
        with self._lock:
            cached = self._observations.get(key) if reusable else None
        if cached is not None:
            result, _ = cached
            if isinstance(result, Exception):
                raise result
            return result
        if op is Op.SQL:
            kwargs.setdefault("stage", self.stage)
            if self.sql_index and not kwargs.get("sql_index"):
                kwargs["sql_index"] = self.sql_index
        ep_method, ep_path = _endpoint_key(op, kwargs, getattr(self._client, "flavor", None))
        started = time.monotonic()
        try:
            result = self._client.call(op, **kwargs)
        except Exception as exc:
            status, error_type = _desensitized_error(exc)
            self.record_endpoint(ep_method, ep_path, status, error_type)
            if reusable:
                with self._lock:
                    self._observations[key] = (exc, time.monotonic() - started)
            raise
        self.record_endpoint(ep_method, ep_path, result.status, "OK")
        if reusable:
            with self._lock:
                self._observations[key] = (result, time.monotonic() - started)
        return result

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._client.close()

    def observations_for(self, op: Op, index: str | None) -> list[Any]:
        """Read only results already obtained for this index and operation."""
        with self._lock:
            return [result for key, (result, _) in self._observations.items() if key[0] is op and key[1] == index]

    def duration_ms(self, index: str, *ops: Op) -> int:
        with self._lock:
            return round(sum(seconds for key, (_, seconds) in self._observations.items()
                             if key[0] in ops and key[1] == index) * 1000)

    def sample(self, index: str, request: SampleRequest, **kwargs: Any) -> Any:
        # Keep the product's random→ordinary fallback, but route both calls
        # through this invocation's observations rather than the wrapped client.
        return EsHttpClient.sample(self, index, request, **kwargs)


def _native_search(client: _ObservedClient, relation: str, sampled: tuple[set[str], int] | None,
                   shape: Any, lines: list[str]) -> None:
    """Exercise each fixed native search shape without copying document values."""
    from .mapping import _merge_mappings

    visible = {name for name in (sampled[0] if sampled is not None else ())
               if isinstance(name, str) and name and not name.startswith("_") and not any(c in name for c in "*?")}
    text_fields: set[str] = set()
    not_searchable: set[str] = set()
    string_types = {"text", "keyword", "constant_keyword", "wildcard", "match_only_text", "search_as_you_type"}
    for result in client.observations_for(Op.FIELD_CAPS, relation):
        if isinstance(result, Exception) or not isinstance(result.body, Mapping):
            continue
        for name, types in (result.body.get("fields") or {}).items():
            if isinstance(types, Mapping) and any(isinstance(info, Mapping) and info.get("searchable") is False for info in types.values()):
                not_searchable.add(name)
            if isinstance(types, Mapping) and any(kind in string_types and isinstance(info, Mapping)
                                                  and info.get("searchable") is not False for kind, info in types.items()):
                text_fields.add(name)
    for result in client.observations_for(Op.MAPPING, relation):
        if isinstance(result, Exception) or not isinstance(result.body, Mapping):
            continue
        try:
            tree, _ = _merge_mappings(result.body)
            text_fields.update(name for name, info in tree.items() if info.get("kind") in string_types)
        except (AttributeError, KeyError, TypeError, ValueError):
            pass  # A malformed metadata reply cannot establish a match field.
    for column in getattr(shape, "columns", ()):
        try:
            if column["type"].python_type is str:
                text_fields.add(column["name"])
        except (AttributeError, KeyError, TypeError, NotImplementedError):
            pass

    def probe(op: Op, **kwargs: Any) -> None:
        prior = client.observations_for(op, relation)
        if prior:
            result = prior[-1]
            detail = f"失败；{_failure(result)}" if isinstance(result, Exception) else f"HTTP {result.status}"
            lines.append(f"  {relation} {op.name}：复用本次已发请求；{detail}（不重复请求，不输出文档值）")
            return
        response = _safe(lambda: client.call(op, index=relation, **kwargs), lines, f"{relation} {op.name}")
        if response is not None:
            lines.append(f"  {relation} {op.name}：HTTP {response.status}（不输出文档值）")

    if client.observations_for(Op.SEARCH_EXISTS, relation):
        probe(Op.SEARCH_EXISTS)
    elif visible:
        probe(Op.SEARCH_EXISTS, body=ExistsRequest(sorted(visible)[0]))
    else:
        lines.append(f"  {relation} SEARCH_EXISTS：跳过，同账号样本未证实有可用于 exists 的可见字段")
    candidates = sorted((visible & text_fields) - not_searchable)
    if client.observations_for(Op.SEARCH_MATCH, relation):
        probe(Op.SEARCH_MATCH)
    elif candidates:
        budget = min(client.timeout_s, 5.0)
        probe(Op.SEARCH_MATCH, body=MatchRequest(field=candidates[0], text="doctor", size=1, timeout_s=budget), timeout_s=budget)
        lines.append(f"  {relation} SEARCH_MATCH 条件：同账号实际可见的文本字段；固定短词 doctor；最多 1 行；超时 {budget:g} 秒（不输出字段名）")
    else:
        lines.append(f"  {relation} SEARCH_MATCH：跳过，未找到同时被样本证实可见、且元数据类型适合 match 的字段")
    probe(Op.SEARCH_SIGNALS)


def _setting_value(body: Mapping[str, Any], scope: str) -> Any:
    node = body.get(scope) or {}
    if not isinstance(node, Mapping):
        return None
    value = node.get("index.max_result_window")
    nested = node.get("index")
    if value is None and isinstance(nested, Mapping):
        value = nested.get("max_result_window")
    return value


def _frozen_flag(body: Mapping[str, Any]) -> bool:
    node = body.get("settings") or {}
    if not isinstance(node, Mapping):
        return False
    val = node.get("index.frozen")
    if val is None and isinstance(node.get("index"), Mapping):
        val = node["index"].get("frozen")
    return str(val).lower() == "true"


def _window(client: Any, relation: str, lines: list[str]) -> None:
    response = client.call(Op.INDEX_SETTINGS, index=relation)
    found = False
    for name, settings in (response.body or {}).items():
        if not isinstance(settings, Mapping):
            continue
        actual, default = _setting_value(settings, "settings"), _setting_value(settings, "defaults")
        value = actual if actual is not None else default
        if value is not None and str(value).isdigit():
            found = True
            lines.append(f"  {relation} → {name}：有效 max_result_window={int(value)}"
                         + ("（索引实际设置）" if actual is not None else "（服务端返回的默认值）"))
        if _frozen_flag(settings):
            lines.append(f"  {relation} → {name}：索引处于冻结状态（index.frozen=true），默认搜索将返回 0 条结果")
    if not found:
        lines.append(f"  {relation}：max_result_window 未读到，实际上限未知；不以产品 SQL 行上限代替")


def _sql_limit(client: _ObservedClient, lines: list[str]) -> None:
    from .flavors import cluster_sql_setting

    for result in client.observations_for(Op.CLUSTER_SETTINGS, None):
        if isinstance(result, Exception):
            lines.append(f"  服务端 SQL 默认行数未知：集群设置未读到；{_failure(result)}")
            return
        value = cluster_sql_setting(result.body, "query.size_limit")
        if value is not None and re.fullmatch(r"[0-9]{1,12}", str(value[2])):
            name, scope, size = value
            origin = {"transient": "临时设置", "persistent": "持久设置", "defaults": "服务端默认"}[scope]
            lines.append(f"  服务端 SQL 未指定 LIMIT 时的默认行数={int(size)}（{name}，{origin}）；查询和分组上限可能另受限制")
            return
    lines.append("  服务端 SQL 默认行数未知：SQL 风味未提供可验证的 query.size_limit 值")


def _partial_policy(client: _ObservedClient, runtime: Any, lines: list[str]) -> None:
    from .partial_results import inspect_partial_setting

    if getattr(runtime, "partial_results_setting_checked", False):
        message = runtime.partial_results_setting_message
    else:
        _, message = inspect_partial_setting(client)
    lines.append("  " + message)


def _sql(client: Any, runtime: Any, relation: str, lines: list[str]) -> bool:
    from sqlglot import exp

    from ....sources.guard import check_sql
    from .pseudo_schema import dialect_of, rewrite_for_wire

    schema = runtime.kd.caps.pseudo_schema
    table = exp.table_(relation, db=schema, quoted=True).sql(dialect=dialect_of(runtime.flavor_name))
    checked = check_sql(f"SELECT * FROM {table} LIMIT 2", traits=runtime.kd.sql,
                        connection={"sql_flavor_resolved": runtime.flavor_name},
                        allowed_tables={f"{schema}.{relation}"}, max_rows=2, label=runtime.kd.label)
    if not checked.ok:
        lines.append(f"  {relation} SQL：跳过，语句未通过当前白名单与只读规则")
        return False
    wire = rewrite_for_wire(checked.execution_sql or checked.sql, schema=schema, flavor=runtime.flavor_name)
    if wire.relations != (relation,):
        lines.append(f"  {relation} SQL：跳过，解析后的关系与白名单目标不一致")
        return False
    client.sql_index, client.stage = relation, "SQL 首页面"
    adapter = runtime.flavor
    page = adapter.start(client, wire, fetch_size=1, timeout_s=runtime.timeout_s,
                         time_zone=runtime.time_zone, opaque_id=runtime.next_opaque_id(), cursor_paging=runtime.cursor_paging)
    lines.append(f"  {relation} SQL 首页面：{len(page.columns)} 列、{len(page.rows)} 行；本次请求 LIMIT 2，"
                 + ("fetch_size=1" if runtime.cursor_paging else "未启用分页，不发送 fetch_size"))
    cursor = page.cursor
    if not cursor:
        lines.append(f"  {relation} SQL 续页/关闭游标：跳过，本次响应没有游标；不能据此断言具备这些权限")
        return True
    try:
        client.stage = "SQL 游标续页"
        next_page = _safe(lambda: adapter.next(client, cursor, columns=page.columns, timeout_s=runtime.timeout_s,
                                               opaque_id=runtime.next_opaque_id(), sql_index=relation), lines, f"{relation} SQL 游标续页")
        if next_page is not None:
            lines.append(f"  {relation} SQL 游标续页：{len(next_page.rows)} 行（未输出文档值）")
            cursor = next_page.cursor
    finally:
        if cursor:
            _safe(lambda: adapter.close(client, cursor, sql_index=relation), lines, f"{relation} SQL 关闭本次游标")
        else:
            lines.append(f"  {relation} SQL 关闭游标：跳过，续页响应已无剩余游标；关闭权限未实测")
    return next_page is not None


def report(connection: Mapping[str, Any], allowlist: tuple[str, ...], *, timeout_s: float,
           outcome: dict[str, Any] | None = None) -> list[str]:
    from ....sources import kinds
    from ....sources.allowlist import expand_rules, parse_rules
    from ..net.errors import AuthRejected, AuthRequired
    from ..net.steps import StepFailure, StepRecorder
    from . import ensure_registered
    from .dbapi import DEFAULT_FETCH
    from .field_discovery import describe_fields, search_fields
    from .flavors import MAX_LIMIT
    from .mapping import list_relations, read_table
    from .runtime import CANCEL_ACTION, EsRuntime

    ensure_registered()
    kd = kinds.get("elasticsearch")
    lines = ["Elasticsearch 专项检查（同一账号；仅访问给定白名单）："]
    observations: dict[Any, tuple[Any, float]] = {}
    endpoints: dict[tuple[str, str], tuple[int | None, str]] = {}
    obs_lock = threading.Lock()
    clients: list[_ObservedClient] = []
    if outcome is not None:
        outcome.update(ok=False, kind="elasticsearch", tables_matched=0)

    class DoctorRuntime(EsRuntime):
        def client(self, **kwargs: Any) -> Any:
            observed = _ObservedClient(super().client(**kwargs), observations, lines, endpoints=endpoints, lock=obs_lock)
            with obs_lock:
                clients.append(observed)
            return observed

    def finish() -> list[str]:
        for observed in clients:
            observed.close()
        if any(runtime.is_mrs_node(node) for node in runtime.nodes.nodes):
            lines.extend(("", "  MRS 版本与配置说明（文档基线，不代表本次已验证配置）：",
                          "    " + MRS_VERSION_HINT, "    " + LOOPBACK_HINT,
                          "    " + MRS_AUTHORIZATION_HINT, "    " + MRS_MEMORY_HINT,
                          "    " + MRS_TLS_HINT))
        return [*lines, "", "可复制回传的纯文本（不含凭据、任务 ID、原始响应或文档值）：",
                "----- BEGIN ELASTICSEARCH DOCTOR -----", *lines, "----- END ELASTICSEARCH DOCTOR -----"]

    tls = TlsOptions.from_connection(kd, connection, source_key="doctor")
    recorder = StepRecorder()
    runtime = DoctorRuntime(connection=connection, kd=kd, timeout_s=timeout_s, source_key="doctor", tls=tls,
                            recorder=recorder, source_allowlist=allowlist)
    runtime.http_trace = lambda line: lines.append("    " + line)
    lines.append(f"  认证类型={runtime.auth_method}；TLS={'开启，校验=' + tls.verify if tls.enabled else '关闭'}；节点数={len(runtime.nodes.nodes)}")
    rules = parse_rules("\n".join(allowlist), kd.allowlist, kd.caps.pseudo_schema)
    if not rules:
        lines.append("  跳过索引检查：没有白名单；不会自动改用 *")
        return finish()

    def anonymous() -> None:
        session = runtime.new_session()
        session.trust_env = False  # Never silently obtain .netrc credentials.
        try:
            response = session.get(runtime.base_url(runtime.nodes.order()[0]) + "/", timeout=(10, timeout_s), allow_redirects=False)
            schemes = auth_schemes(response.headers.get("WWW-Authenticate"))
            lines.append(f"  无 HTTP 认证头 GET /：HTTP {response.status_code}；认证方案={','.join(schemes) or '未声明'}"
                         + ("；TLS 客户端证书仍按连接配置发送" if runtime.auth_method == "pki" else ""))
            date = response.headers.get("Date")
            if date:
                skew = time.time() - email.utils.parsedate_to_datetime(date).timestamp()
                lines.append(f"  服务端 Date 与本机时钟差={skew:+.0f} 秒（只比较 HTTP 节点，不能证明 KDC 时钟一致）")
            else:
                lines.append("  时钟比较：跳过，响应没有 Date 头")
            response.close()
        finally:
            session.close()
    _safe(anonymous, lines, "无 HTTP 认证头 GET /")

    if runtime.auth_method == "kerberos":
        credential = str(connection.get("krb_credential") or "password")
        credential = credential if credential in ("password", "keytab") else "未安全识别"
        template = str(connection.get("krb_service") or "")
        service = template.partition("/")[0]
        service = service if re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,40}", service) else "<未识别服务>"
        form = f"{service}/hadoop.<REALM 小写>@<REALM>" if "/hadoop." in template else f"{service}/<主机或服务实例>@<REALM>"
        selection = (f"手工 SPN 格式={form}；_HOST 自动替换={'是' if '_HOST' in template else '否'}"
                     if template else "自动选择 SPN，优先探测 FusionInsight，其次使用 HTTP/_HOST@REALM")
        lines.append(f"  Kerberos 配置：取票方式={credential}；主体已提供={'是' if connection.get('krb_principal') else '否'}；"
                     f"{selection}；票据剩余四分之一时重新取票（不输出主体或票据）")
        lines.append("  SPN 对照：标准 Elasticsearch 为 HTTP/_HOST@REALM；FusionInsight 安全模式为 elasticsearch/hadoop.<REALM 小写>@<REALM>；以管理员实际服务主体为准")

    auth_rejected = False

    def establish() -> bool:
        nonlocal auth_rejected
        try:
            runtime.establish()
        except StepFailure as error:
            auth_rejected = isinstance(error.cause, (AuthRejected, AuthRequired))
            raise
        return True

    established = _safe(establish, lines, "建连与风味探测")
    records = {record.key: record for record in recorder.records}
    tls_record = records.get("tls")
    if tls.enabled and tls_record is not None and tls_record.status == "ok":
        # The negotiated version comes from this handshake's certificate summary;
        # none of its other (server-controlled) certificate text is printed.
        version = re.match(r"TLSv[0-9.]+", tls_record.detail or "")
        lines.append(f"  本次 TLS 握手：通过；协商={version[0] if version else '未读到版本'}；"
                     f"证书链校验={'未执行' if tls.verify == 'off' else '通过'}；"
                     f"主机名校验={'通过' if tls.verify == 'full' else '未执行'}；客户端证书={'已配置' if tls.client_cert_file else '未配置'}")
    elif tls.enabled:
        lines.append("  本次 TLS 握手：未取得通过证据；不能把校验配置当作校验成功")
    else:
        lines.append("  本次 TLS：关闭，未执行证书链或主机名校验")
    if runtime.auth_method == "kerberos":
        ticket = records.get("ticket")
        lines.append("  Kerberos TGT 与服务票：" + ("本次取票和服务主体检查通过" if ticket and ticket.status == "ok" else "未取得本次通过证据")
                     + "（不输出票据或用户主体）")
    if not established:
        sql_step = records.get("sql")
        if auth_rejected or sql_step is None or sql_step.status != "failed":
            lines.append("  后续索引、SQL 和游标检查：跳过，网络/TLS/取票或认证步骤未完成")
            return finish()
        lines.append("  SQL 风味探测未完成；继续独立检查白名单、字段 HTTP 接口、搜索与计数，避免 SQL 权限掩盖其他操作结果")
    sql_available = bool(established) or runtime.manual_flavor != "auto"
    if established:
        lines.append(f"  风味={runtime.flavor_name}；选择方式={'自动探测' if runtime.manual_flavor == 'auto' else '手动指定并探测'}；"
                     "依据为上方根端点、插件与 SQL 接口的实际响应")
    else:
        lines.append(f"  SQL 风味尚未验证；{'仅按已选风味 ' + runtime.manual_flavor + ' 独立检查索引 SQL' if sql_available else '不猜测 SQL 方言，跳过索引 SQL 操作'}")
    facts = [str(runtime.server.get(key) or '未知') for key in ('distribution', 'version')]
    lines.append("  服务端=" + " ".join(value if re.fullmatch(r"[\w.+-]{1,80}", value) else '未安全识别' for value in facts))
    lines.append(f"  SQL 产品默认页大小={DEFAULT_FETCH}；无游标风味的产品 LIMIT 上限={MAX_LIMIT}；"
                 f"当前分页配置={'开启' if runtime.cursor_paging else '关闭'}。这些是适配器行为，不是服务端 SQL 最大行数的实测值")
    lines.append("  OpenDistro 和 OpenSearch 执行 SQL 时可读取节点负载计数辅助判断繁忙。"
                 "仅列出本次实际发出的请求和状态。接口不可用时仍能执行 SQL，认证被拒绝时停止请求。")
    client = runtime.client()
    _sql_limit(client, lines)
    _partial_policy(client, runtime, lines)
    try:
        if established and runtime.flavor_name == "xpack":
            def whoami() -> None:
                body = client.call(Op.AUTHENTICATE).body or {}
                lines.append(f"  当前账号身份接口：成功；认证类型已返回={'是' if body.get('authentication_type') else '否'}（不输出账号、角色）")
            _safe(whoami, lines, "身份检查")

        relations: dict[str, None] = {}
        for rule in rules:
            # Discovery may itself be forbidden while index reads are allowed.
            # An explicitly approved name is still safe to test independently.
            if rule.literal or not any(char in rule.pattern for char in "*?"):
                relations.setdefault(rule.pattern, None)
            def discover(rule: Any = rule) -> None:
                found = list_relations(client, ((rule.pattern, rule.literal),), scope=True)
                catalog = [(rule.schema, name) for name in found.tables + found.views]
                hits = expand_rules([rule], catalog, case_sensitive=False, allow_empty=True)
                for _, name in hits:
                    relations.setdefault(name, None)
                lines.append(f"  白名单 {rule.text}：匹配 {len(hits)} 个关系；发现链为 resolve → 必要时 alias → mapping → 显式名（见逐请求记录；显式名不会扩大白名单）")
                for name, error in found.rejected.items():
                    lines.append(f"  白名单 {name}：发现失败；{_failure(error)}")
            _safe(discover, lines, f"白名单 {rule.text}")

        if established and runtime.flavor_name == "xpack" and relations:
            def privileges() -> None:
                body = client.call(Op.HAS_PRIVILEGES, body={"cluster": ["monitor", CANCEL_ACTION],
                    "index": [{"names": list(relations), "privileges": ["read", "view_index_metadata"]}]}).body or {}
                cluster = body.get("cluster") or {}
                lines.append(f"  权限声明：monitor={cluster.get('monitor')}；{CANCEL_ACTION}={cluster.get(CANCEL_ACTION)}（不代替实际操作检查）")
                for name in relations:
                    rights = (body.get("index") or {}).get(name) or {}
                    lines.append(f"  {name} 权限声明：read={rights.get('read')}；view_index_metadata={rights.get('view_index_metadata')}")
            _safe(privileges, lines, "白名单权限声明")

        usable: list[bool] = []
        first_visible_field: tuple[str, str] | None = None
        for relation in relations:
            lines.append(f"  索引/关系 {relation}：")
            client.sql_index = relation
            _safe(lambda: client.call(Op.FIELD_CAPS, index=relation), lines, f"{relation} 字段能力")
            mapping = _safe(lambda: client.call(Op.MAPPING, index=relation), lines, f"{relation} 字段映射")
            client.stage = "SQL 列元数据"
            described = _safe(lambda: describe_fields(client, relation, runtime.flavor_name), lines, f"{relation} SQL DESCRIBE") if sql_available else None
            if described is not None:
                lines.append(f"  {relation} SQL DESCRIBE：返回 {len(described)} 个字段名（不输出字段或文档值）")
            sampled = _safe(lambda: search_fields(client, relation), lines, f"{relation} SEARCH_SAMPLE 固定搜索样本")
            if sampled is not None:
                lines.append(f"  {relation} SEARCH_SAMPLE 固定搜索样本：{sampled[1]} 条文档、{len(sampled[0])} 个字段路径（不输出字段名或文档值）")
                if first_visible_field is None:
                    safe_fields = sorted(n for n in sampled[0] if isinstance(n, str) and n and not n.startswith("_") and not any(c in n for c in "*?"))
                    if safe_fields:
                        first_visible_field = (relation, safe_fields[0])
            shape = _safe(lambda: read_table(client, relation, flavor=runtime.flavor_name), lines, f"{relation} 真实字段备用链") if sql_available else None
            if shape is not None:
                lines.append(f"  {relation} 字段备用链：实际选用 {shape.columns_source or '未得到可查询列'}；可查询列={len(shape.columns)}；"
                             "已复用本次元数据结果；备用读取及同账号可见性检查见逐请求记录")
            _safe(lambda: _native_search(client, relation, sampled, shape, lines), lines, f"{relation} 原生搜索操作检查")
            _index_scale(client, relation, mapping, runtime.flavor_name, lines)
            _safe(lambda: _window(client, relation, lines), lines, f"{relation} 索引窗口设置")
            sql_ok = _safe(lambda: _sql(client, runtime, relation, lines), lines, f"{relation} SQL") if sql_available else False
            if not sql_available:
                lines.append(f"  {relation} SQL 元数据、字段 SQL 备用链及查询：跳过，自动探测未找到可验证的 SQL 风味")
            usable.append(bool(shape is not None and shape.columns and sql_ok))
        if not relations:
            lines.append("  索引操作：跳过，没有发现白名单内可访问关系；不扩大查询范围")
        lines.append("  全局共同请求仅执行一次；认证、风味、集群分页设置与任务可见性结果适用于上述各索引；不代表各索引权限一致")
        _safe(lambda: client.call(Op.TASKS_LIST), lines, "全局任务可见性")
        lines.append("  取消任务：跳过，没有本进程尚在运行且已确认归属的任务；未发送取消他人任务请求。任务列表成功不等于有取消权限")
        _probe_remaining_endpoints(client, runtime, list(relations), first_visible_field,
                                   established=bool(established), timeout_s=timeout_s, endpoints=endpoints)
        _append_endpoint_table(lines, endpoints)
        if outcome is not None:
            outcome.update(ok=bool(usable) and all(usable), tables_matched=len(relations))
    finally:
        client.close()
    return finish()


def _probe_serverrealm(runtime: Any, timeout_s: float, endpoints: dict[tuple[str, str], tuple[int | None, str]]) -> None:
    if ("GET", "/elasticsearch/serverrealm") in endpoints:
        return
    session = runtime.new_session()
    session.trust_env = False
    try:
        url = runtime.base_url(runtime.nodes.order()[0]) + "/elasticsearch/serverrealm"
        response = session.get(url, timeout=(min(5.0, timeout_s), min(5.0, timeout_s)), allow_redirects=False)
        try:
            status = getattr(response, "status_code", None)
            endpoints[("GET", "/elasticsearch/serverrealm")] = (
                status, "OK" if status == 200 else (f"HTTP_{status}" if status is not None else "unknown"),
            )
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()
    except Exception as exc:  # noqa: BLE001
        status, error_type = _desensitized_error(exc)
        endpoints[("GET", "/elasticsearch/serverrealm")] = (status, error_type)
    finally:
        session.close()


def _probe_remaining_endpoints(
    client: _ObservedClient, runtime: Any, relations: list[str],
    first_visible_field: tuple[str, str] | None, *, established: bool, timeout_s: float,
    endpoints: dict[tuple[str, str], tuple[int | None, str]],
) -> None:
    """Safely record any remaining REST endpoints used by RubikSQL without repeating already-observed calls."""
    probe_timeout = min(timeout_s, 5.0)
    first_relation = relations[0] if relations else None

    def try_call(op: Op, **kwargs: Any) -> None:
        try:
            client.call(op, timeout_s=probe_timeout, retry_window_s=0, max_attempts=1, **kwargs)
        except Exception:  # noqa: BLE001 — status & desensitized error type are already recorded by _ObservedClient
            pass

    if ("GET", "/_cat/plugins") not in endpoints:
        try_call(Op.CAT_PLUGINS)
    if ("GET", "/_nodes/stats") not in endpoints:
        try_call(Op.NODES_STATS)
    if first_relation is not None:
        if ("GET", "/{index}/_alias") not in endpoints:
            try_call(Op.ALIASES, index=first_relation)
        if ("POST", "/{index}/_msearch") not in endpoints and first_visible_field is not None:
            rel, field_name = first_visible_field
            try_call(Op.SEARCH_EXISTS_BATCH, index=rel, body=ExistsBatch((ExistsRequest(field_name),)))
    _probe_serverrealm(runtime, probe_timeout, endpoints)
    if established and first_relation is not None:
        client.sql_index = first_relation
        sql_probes = [
            (("POST", "/_sql"), Op.SQL, {"flavor": "xpack", "body": {"query": "SELECT 1"}, "sql_index": first_relation}),
            (("POST", "/_opendistro/_sql"), Op.SQL, {"flavor": "opendistro", "body": {"query": "SELECT 1"}, "sql_index": first_relation}),
            (("POST", "/_plugins/_sql"), Op.SQL, {"flavor": "opensearch", "body": {"query": "SELECT 1"}, "sql_index": first_relation}),
            (("POST", "/_nlpcn/sql/explain"), Op.NLPCN_EXPLAIN, {"flavor": "nlpcn", "nlpcn_mode": "nlpcn_json", "body": {"sql": "SELECT a FROM rubik_probe LIMIT 1"}}),
            (("POST", "/_sql/_explain"), Op.NLPCN_EXPLAIN, {"flavor": "nlpcn", "nlpcn_mode": "sql_json", "body": {"sql": "SELECT a FROM rubik_probe LIMIT 1"}}),
        ]
        for key, op, kwargs in sql_probes:
            if key not in endpoints:
                try_call(op, **kwargs)


_SUMMARY_ENDPOINTS: tuple[tuple[str, str, str], ...] = (
    ("GET", "/{index}/_field_caps", "_field_caps"),
    ("GET", "/{index}/_mapping", "_mapping"),
    ("POST", "/{index}/_msearch", "_msearch"),
    ("POST", "/{index}/_search", "_search"),
    ("GET", "/{index}/_count", "_count"),
    ("GET", "/_resolve/index/{index}", "_resolve/index"),
    ("GET", "/{index}/_alias", "_alias"),
    ("GET", "/_tasks", "_tasks"),
    ("GET", "/_cluster/settings", "_cluster/settings"),
    ("GET", "/_nodes/stats", "_nodes/stats"),
    ("GET", "/{index}/_stats", "_stats"),
    ("GET", "/_cat/plugins", "_cat/plugins"),
    ("POST", "/_sql", "/_sql"),
    ("POST", "/_opendistro/_sql", "/_opendistro/_sql"),
    ("POST", "/_plugins/_sql", "/_plugins/_sql"),
    ("POST", "/_nlpcn/sql/explain", "/_nlpcn/sql/explain"),
    ("POST", "/_sql/_explain", "/_sql/_explain"),
    ("GET", "/elasticsearch/serverrealm", "/elasticsearch/serverrealm"),
)


def _append_endpoint_table(lines: list[str], endpoints: Mapping[tuple[str, str], tuple[int | None, str]]) -> None:
    lines.append("  REST 接口状态汇总（用于核对网关、当前鉴权模式及权限，不含原始正文；"
                 "MRS Ranger 模式下接口鉴权白名单不生效，仅停用 Ranger 后的 ACL 模式才核对该白名单）：")
    seen: set[tuple[str, str]] = set()
    for method, path, label in _SUMMARY_ENDPOINTS:
        seen.add((method, path))
        entry = endpoints.get((method, path))
        if entry is None:
            lines.append(f"    {method} {label}：未调用")
        else:
            status, error_type = entry
            status_text = f"HTTP {status}" if status is not None else "未收到 HTTP 响应"
            lines.append(f"    {method} {label}：{status_text}（{error_type}）")
    for (method, path), (status, error_type) in sorted(endpoints.items()):
        if (method, path) in seen:
            continue
        status_text = f"HTTP {status}" if status is not None else "未收到 HTTP 响应"
        lines.append(f"    {method} {path}：{status_text}（{error_type}）")
