"""SQL 接口的适配器与探测。

| 风味 | 端点 | 响应 | 分页 |
| xpack | ``POST /_sql?format=json`` | ``{columns, rows, cursor?}``，续页没有 columns | cursor；GROUP BY 在 7.10 上取完也回 cursor，须 close |
| root_jdbc | ``POST /_sql?format=jdbc`` | ``{schema, datarows, total, cursor?}`` | cursor；``POST /_sql/close`` |
| opensearch / opendistro | ``/_plugins/_sql`` / ``/_opendistro/_sql?format=jdbc`` | ``{schema, datarows, total, size, cursor?}``，列名先取 alias | cursor 由集群开关决定（默认关）|
| nlpcn | ``POST /_nlpcn/sql``，请求体只能是 ``{"sql": …}`` | ES 原生 search 响应：明细在 hits，分组在 aggregations | 不翻页 |

探测（``detect_flavor``）：``GET /`` 的 ``version.distribution`` / ``build_flavor`` → ``_cat/plugins`` 的插件名（403 容忍）→
候选按固定优先级（xpack > opensearch / opendistro > nlpcn）逐个 ``probe``，第一个成功的生效；每一步写进 evidence，在测试的 ``sql`` 步骤与 doctor 里原样回显。
"""

from __future__ import annotations

import datetime as dt
import math
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from ..net.errors import ConnectError
from ..net.failover import AllNodesFailed
from .client import EsHttpClient, Op, ScrollStartRequest, flatten_source
from .errors import EsError, EsSqlProbeNetworkError, classify, diagnostic, is_auth_rejected, is_endpoint_missing, is_permission_denied
from .pseudo_schema import Projection, WireSql, dialect_of
from .partial_results import remember_cluster_settings

if TYPE_CHECKING:
    from ....sources.allowlist import Rule

__all__ = ["FLAVORS", "FlavorDecision", "FlavorMismatch", "Page", "SqlFlavor", "detect_flavor", "server_facts"]

#: limit_required 风味的 LIMIT 上限（适配器限到此值并明确报告实际范围）
MAX_LIMIT = 10_000


def _needs_shard_evidence(client: EsHttpClient, flavor: str) -> bool:
    if flavor != "opendistro":
        return False
    runtime = getattr(getattr(client, "transport", None), "runtime", None)
    server = getattr(runtime, "server", None) or {}
    connection = getattr(runtime, "connection", None) or {}
    return (server.get("version") or connection.get("server_version")) == "7.10.2"


@dataclass(slots=True)
class Page:
    columns: list[tuple[str, str | None]]
    rows: list[list[Any]]
    cursor: str | None = None
    #: 服务端可能静默截断（nlpcn 的 hits.total / sum_other_doc_count，opendistro 分组恰好 1000）
    truncated: bool = False
    truncation_kind: str | None = None
    truncation_limit: int | None = None
    truncation_reason: str | None = None
    value_accuracy: dict[str, str] = field(default_factory=dict)
    #: JDBC SQL total counts the query result, not just this page.
    total: int | None = None
    sql_shard_notice: str | None = None


@dataclass(slots=True)
class FlavorDecision:
    flavor: str
    evidence: list[str] = field(default_factory=list)
    #: opendistro / opensearch 的 cursor 开关（只在这两种风味下有值）
    cursor_paging: bool | None = None


class FlavorMismatch(RuntimeError):
    """探测不出风味，或手动指定的风味不通（``sql`` 步骤失败，归 endpoint）。"""


class FlavorScopeUnavailable(RuntimeError):
    """The SQL parser answered, but the configured scope could not be proven."""


def _brief(err: BaseException) -> str:
    return getattr(err, "diagnostic", None) or "未取得服务端响应"


def _probe_timed_out(error: OSError | AllNodesFailed) -> bool:
    if isinstance(error, AllNodesFailed):
        return all(isinstance(cause, TimeoutError) for _, cause in error.attempts)
    return isinstance(error, TimeoutError)


def _scoped_probe_targets(client: EsHttpClient, rules: Sequence[Rule], evidence: list[str]) -> Iterator[str]:
    explicit = tuple(dict.fromkeys(rule.pattern for rule in rules if "*" not in rule.pattern and "?" not in rule.pattern))
    yield from explicit
    patterns = [rule for rule in rules if rule.is_wildcard]
    if not patterns:
        return

    from ....sources.allowlist import expand_rules
    from .mapping import list_relations

    relations = list_relations(client, ((rule.pattern, rule.literal) for rule in patterns), scope=True)
    evidence.extend(dict.fromkeys(relations.notes.values()))
    catalog = [(patterns[0].schema, name) for name in (*relations.tables, *relations.views)
               if name not in relations.closed and "*" not in name and "?" not in name]
    for _, name in expand_rules(patterns, catalog, case_sensitive=True, allow_empty=True):
        if name not in explicit:
            yield name


class SqlFlavor:
    name: str = ""
    label: str = ""
    identifier_quote: str = '"'
    limit_required: bool = False
    has_cursor: bool = True
    query_key: str = "query"
    metadata_format_fallback: Literal["default"] | None = None

    @property
    def sqlglot_dialect(self) -> str:
        return dialect_of(self.name)

    def probe(self, client: EsHttpClient, *, rules: Sequence[Rule] = (),
              try_other_sql_on_500: bool = False) -> tuple[list[str], bool | None]:
        """最小语句、不读业务数据；返回 (证据, cursor 开关)。失败抛 :class:`EsError`。"""
        # 探测要给其它 SQL 接口留时间，各接口在自己的请求时限内重试。
        response = client.call(Op.SQL, flavor=self.name, body={"query": "SELECT 1"},
                               timeout_s=min(client.timeout_s, 30.0), stage="检查 SQL 接口",
                               sql_format_fallback=self.metadata_format_fallback, retry_window_s=0,
                               try_other_sql_on_500=try_other_sql_on_500)
        evidence = [f"{self.label} POST {client.sql_endpoint(self.name)} SELECT 1 返回 HTTP {response.status}"]
        if client.sql_recovery:
            evidence.insert(0, client.sql_recovery)
        return evidence, None

    def describe(self, client: EsHttpClient, relation: str, *, timeout_s: float) -> Mapping[str, Any]:
        """调用该 SQL 接口的列元数据命令。调用方校验索引表达式。"""
        body = {self.query_key: f"DESCRIBE TABLES LIKE {relation}"}
        return client.call(Op.SQL, flavor=self.name, body=body, timeout_s=timeout_s,
                           stage="用 SQL 读取字段定义", sql_index=relation,
                           sql_format_fallback=self.metadata_format_fallback).body

    def endpoint(self) -> str:
        from .client import SQL_ENDPOINTS

        return SQL_ENDPOINTS[self.name][0]

    def start(self, client: EsHttpClient, wire: WireSql, *, fetch_size: int, timeout_s: float, time_zone: str,
              opaque_id: str | None, cursor_paging: bool) -> Page:
        raise NotImplementedError

    def next(self, client: EsHttpClient, cursor: str, *, columns: list[tuple[str, str | None]], timeout_s: float,
             opaque_id: str | None, sql_index: str | None = None) -> Page:
        raise NotImplementedError

    def close(self, client: EsHttpClient, cursor: str, *, sql_index: str | None = None) -> None:
        client.call(Op.SQL_CLOSE, flavor=self.name, body={"cursor": cursor}, timeout_s=min(client.timeout_s, 15.0),
                    sql_index=sql_index)


class XPackSql(SqlFlavor):
    name = "xpack"
    label = "X-Pack SQL"
    identifier_quote = '"'

    def start(self, client, wire, *, fetch_size, timeout_s, time_zone, opaque_id, cursor_paging):
        body = {
            "query": wire.text,
            "fetch_size": max(1, int(fetch_size)),
            "request_timeout": f"{max(1, math.floor(timeout_s * 1000))}ms",
            "page_timeout": "60s",
            "time_zone": time_zone or "UTC",
            # 多值字段不开 leniency 会报错（7.10 500 / 9.4 400），开了只回第一个值
            "field_multi_value_leniency": True,
        }
        data = client.call(Op.SQL, flavor=self.name, body=body, timeout_s=timeout_s, opaque_id=opaque_id,
                           sql_index=wire.relations[0] if wire.relations else None).body
        columns = [(str(c.get("name")), c.get("type")) for c in data.get("columns") or []]
        return Page(columns=columns, rows=[list(r) for r in data.get("rows") or []], cursor=data.get("cursor") or None)

    def next(self, client, cursor, *, columns, timeout_s, opaque_id, sql_index=None):
        data = client.call(Op.SQL, flavor=self.name, body={"cursor": cursor}, timeout_s=timeout_s, opaque_id=opaque_id,
                           stage="读取 SQL 下一页", sql_index=sql_index).body
        return Page(columns=columns, rows=[list(r) for r in data.get("rows") or []], cursor=data.get("cursor") or None)


def _jdbc_page(data: Mapping[str, Any], columns: list[tuple[str, str | None]] | None = None) -> Page:
    if columns is None:
        columns = [(str(c.get("alias") or c.get("name")), c.get("type")) for c in data.get("schema") or []]
    total = data.get("total")
    return Page(columns=columns, rows=[list(r) for r in data.get("datarows") or []], cursor=data.get("cursor") or None,
                total=total if type(total) is int else None)


class RootJdbcSql(SqlFlavor):
    name = "root_jdbc"
    label = "Elasticsearch JDBC SQL"
    identifier_quote = "`"

    def probe(self, client: EsHttpClient, *, rules: Sequence[Rule] = ()) -> tuple[list[str], bool | None]:
        response = client.call(Op.SQL, flavor=self.name, body={"query": "SELECT 1"},
                               timeout_s=min(client.timeout_s, 15.0), stage="检查 SQL 接口", retry_window_s=0)
        if response.body["datarows"] != [[1]]:
            error = EsError(response.status, "SELECT 1 没有返回单行常量", type="unexpected_response")
            error.diagnostic = diagnostic("检查 SQL 接口", "POST", "/_sql?format=jdbc", status=response.status,
                                          error=error, setting="SQL 接口的 format 参数")
            raise error
        return [f"POST /_sql?format=jdbc SELECT 1 返回 HTTP {response.status}，应答包含 schema 与 datarows。"], True

    def start(self, client, wire, *, fetch_size, timeout_s, time_zone, opaque_id, cursor_paging):
        body = {"query": wire.text}
        if cursor_paging:
            body["fetch_size"] = max(1, int(fetch_size))
        data = client.call(Op.SQL, flavor=self.name, body=body, timeout_s=timeout_s, opaque_id=opaque_id,
                           sql_index=wire.relations[0] if wire.relations else None).body
        return _jdbc_page(data)

    def next(self, client, cursor, *, columns, timeout_s, opaque_id, sql_index=None):
        data = client.call(Op.SQL, flavor=self.name, body={"cursor": cursor}, timeout_s=timeout_s, opaque_id=opaque_id,
                           stage="读取 SQL 下一页", sql_index=sql_index).body
        return _jdbc_page(data, columns)


class NativeScrollCursor(str):
    """Distinguish the local native scroll handle from a SQL plugin cursor."""


def _scroll_id(data: Mapping[str, Any]) -> NativeScrollCursor | None:
    value = data.get("_scroll_id")
    return NativeScrollCursor(value) if isinstance(value, str) and value else None


class _NativeScrollSql(SqlFlavor):
    def _explain_for_scroll(self, client: EsHttpClient, wire: WireSql, *, timeout_s: float,
                            opaque_id: str | None = None) -> Mapping[str, Any]:
        raise NotImplementedError

    def _start_scroll(self, client: EsHttpClient, wire: WireSql, *, fetch_size: int, timeout_s: float,
                      opaque_id: str | None) -> Page:
        index = wire.relations[0]
        deadline = time.monotonic() + timeout_s
        dsl = self._explain_for_scroll(client, wire, timeout_s=min(timeout_s, 30.0), opaque_id=opaque_id)
        remaining_time = deadline - time.monotonic()
        if remaining_time <= 0:
            raise TimeoutError("Elasticsearch 滚动查询的准备时间已用尽")
        batch_size = max(1, min(int(fetch_size), 5000))
        if wire.requested_limit is not None:
            batch_size = max(1, min(batch_size, wire.requested_limit))
        response = client.call(Op.SEARCH_SCROLL_START, index=index, body=ScrollStartRequest(dsl, size=batch_size),
                               timeout_s=remaining_time, opaque_id=opaque_id, sql_index=index, stage="滚动读取查询结果")
        data = response.body
        scroll_id = _scroll_id(data)
        try:
            page = flatten_nlpcn(data, wire, detail_limit=batch_size)
            if self.name == "opendistro" and any(p.kind == "star" for p in wire.projections):
                source = dsl["_source"]
                names = source["includes"] if isinstance(source, Mapping) else source
                hits = data["hits"]["hits"]
                page.columns = [(name, None) for name in names]
                page.rows = [[flatten_source(hit.get("_source") or {}, name) for name in names] for hit in hits]
        except BaseException:
            self._discard_scroll(client, scroll_id, index)
            raise
        rows = page.rows
        if wire.requested_limit is not None and len(rows) > wire.requested_limit:
            rows = rows[:wire.requested_limit]
        total = (data.get("hits") or {}).get("total")
        total_exact = (total if type(total) is int else total.get("value")
                       if isinstance(total, Mapping) and total.get("relation") == "eq" and type(total.get("value")) is int
                       else None)
        remaining = (wire.requested_limit - len(rows)) if wire.requested_limit is not None else None
        done = (not scroll_id or not rows or (remaining is not None and remaining <= 0)
                or (total_exact is not None and len(rows) >= total_exact))
        if done:
            self._discard_scroll(client, scroll_id, index)
            if not scroll_id and page.truncated:
                return replace(page, truncation_reason="Elasticsearch 未返回继续滚动所需的上下文。", total=total_exact)
            return Page(columns=page.columns, rows=rows, cursor=None, truncated=False, total=total_exact)
        client._scroll_states[scroll_id] = (wire, page.columns, remaining)
        return Page(columns=page.columns, rows=rows, cursor=scroll_id, truncated=False, total=total_exact)

    def _next_scroll(self, client, cursor, *, columns, timeout_s, opaque_id, sql_index=None):
        state = getattr(client, "_scroll_states", {}).pop(cursor, None)
        if state is None:
            raise EsError(400, "Elasticsearch 没有可用的滚动游标状态")
        new_scroll_id = cursor
        try:
            data = client.call(Op.SEARCH_SCROLL_NEXT, body={"scroll": "1m", "scroll_id": cursor},
                               timeout_s=timeout_s, opaque_id=opaque_id, stage="读取滚动查询下一页",
                               sql_index=sql_index).body
            new_scroll_id = _scroll_id(data) or cursor
            return self._scroll_page(client, data, new_scroll_id, state, columns, sql_index)
        except BaseException:
            self._discard_scroll(client, new_scroll_id, sql_index)
            raise

    def _scroll_page(self, client, data, new_scroll_id, state, columns, sql_index):
        wire, saved_columns, remaining = state
        # Reuse saved_columns order so SELECT * remains aligned across scroll pages.
        hits = [h for h in (data.get("hits") or {}).get("hits") or [] if isinstance(h, Mapping)]
        if any(p.kind == "star" for p in wire.projections):
            col_names = [name for name, _ in saved_columns]
            rows = [[flatten_source(h.get("_source") or {}, name) for name in col_names] for h in hits]
        else:
            rows = flatten_nlpcn(data, wire).rows
        if remaining is not None and len(rows) > remaining:
            rows = rows[:remaining]
        new_remaining = (remaining - len(rows)) if remaining is not None else None
        if not rows or (new_remaining is not None and new_remaining <= 0):
            self._discard_scroll(client, new_scroll_id, sql_index)
            return Page(columns=columns or saved_columns, rows=rows, cursor=None, truncated=False)
        client._scroll_states[new_scroll_id] = (wire, saved_columns, new_remaining)
        return Page(columns=columns or saved_columns, rows=rows, cursor=new_scroll_id, truncated=False)

    def _close_scroll(self, client: EsHttpClient, cursor: str, *, sql_index: str | None = None) -> None:
        states = getattr(client, "_scroll_states", None)
        if isinstance(states, dict):
            states.pop(cursor, None)
        if not cursor:
            return None
        try:
            client.call(Op.SEARCH_SCROLL_CLEAR, body={"scroll_id": [cursor]},
                        timeout_s=min(client.timeout_s, 15.0), retry_window_s=0, max_attempts=1,
                        sql_index=sql_index)
        except EsError as error:
            if error.status == 404 or "search_context_missing_exception" in error.kinds():
                return None
            raise
        return None

    def _discard_scroll(self, client: EsHttpClient, cursor: str | None, index: str | None) -> None:
        if cursor:
            try:
                self._close_scroll(client, cursor, sql_index=index)
            except (EsError, OSError, ConnectError):
                pass


class OpenDistroSql(_NativeScrollSql):
    name = "opendistro"
    label = "OpenDistro SQL"
    identifier_quote = "`"
    limit_required = True
    metadata_format_fallback = "default"

    def _explain_for_scroll(self, client, wire, *, timeout_s, opaque_id=None):
        from .scroll_plan import opendistro_scroll_body

        response = client.call(Op.OPENDISTRO_EXPLAIN, flavor=self.name, body={"query": wire.text},
                               timeout_s=timeout_s, opaque_id=opaque_id, sql_index=wire.relations[0])
        return opendistro_scroll_body(response.body, wire)

    def probe(self, client: EsHttpClient, *, rules: Sequence[Rule] = ()) -> tuple[list[str], bool | None]:
        if self.name == "opendistro" and rules:
            # A legacy parser may reject SELECT 1 in every response format.
            # Negotiate on a valid, zero-row query inside the configured scope
            # so that syntax rejection cannot consume the source's format probe.
            evidence = self._probe_with_scope(client, rules)
        else:
            try:
                evidence, _ = super().probe(client)
            except EsError as error:
                # The legacy SQL parser (including cursor mode) can reject SELECT 1 without FROM.
                if error.status != 400 or "syntaxanalysisexception" not in error.kinds():
                    raise
                evidence = self._probe_with_scope(client, rules, error)
        enabled: bool | None = None
        try:
            settings = client.call(Op.CLUSTER_SETTINGS, timeout_s=min(client.timeout_s, 15.0),
                                   retry_window_s=0).body or {}
            remember_cluster_settings(client, settings)
            enabled = _cursor_setting(settings)
            evidence.append(f"集群设置 sql.cursor.enabled = {str(enabled).lower()}" if enabled is not None
                            else "集群设置未返回 sql.cursor.enabled，按默认关闭游标处理")
        except (EsError, OSError, ConnectError) as exc:
            remember_cluster_settings(client, None)
            evidence.append(f"{_brief(exc)} 按默认关闭游标处理。")
        return evidence, bool(enabled)

    def _probe_with_scope(self, client: EsHttpClient, rules: Sequence[Rule], first: EsError | None = None) -> list[str]:
        from .field_discovery import READ_ERRORS, scoped_probe_wire

        evidence = [_brief(first)] if first is not None else []
        for name in _scoped_probe_targets(client, rules, evidence):
            wire = scoped_probe_wire(name, self.name, sample=False)
            if wire is None:
                continue
            try:
                response = client.call(Op.SQL, flavor=self.name, body={"query": wire.text},
                                       timeout_s=client.timeout_s, stage="检查 SQL 接口", sql_index=name,
                                       sql_format_fallback=self.metadata_format_fallback, retry_window_s=0)
            except EsError as error:
                if is_auth_rejected(error):
                    raise
                evidence.append(_brief(error))
                continue
            evidence.append(f"Elasticsearch 检查 SQL 接口，POST {self.endpoint()}（索引 {name}），HTTP {response.status}。"
                            "已在白名单内的索引执行 LIMIT 0 探测，未读取业务字段。")
            if client.sql_recovery:
                evidence.append(client.sql_recovery)
            if cursor := response.body.get("cursor"):
                try:
                    self.close(client, cursor, sql_index=name)
                except READ_ERRORS as error:
                    evidence.append(_brief(error))
            return evidence
        reason = "SQL 接口要求在查询中指定索引。" if first is not None else "未能在白名单内完成 SQL 零行探测。"
        raise FlavorScopeUnavailable(" ".join([*evidence, reason]) +
                                     "请在白名单填写至少一个对当前账号开放 SQL 查询的具体索引名，"
                                     "并核对该索引的搜索和映射读取权限。")

    def start(self, client, wire, *, fetch_size, timeout_s, time_zone, opaque_id, cursor_paging):
        if self.name != "opendistro" or cursor_paging or wire.capped_limit is not None:
            return self._start_sql(client, wire, fetch_size, timeout_s, opaque_id, cursor_paging)

        deadline = time.monotonic() + timeout_s
        scroll_reason = None

        def scroll():
            nonlocal scroll_reason
            if not wire.scroll_detail:
                scroll_reason = "该 SQL 含聚合、偏移量、计算列或其他不能用原生滚动查询等价读取的结构。"
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                scroll_reason = "本次查询时限内未能开始原生滚动查询。"
                return None
            try:
                return self._start_scroll(client, wire, fetch_size=max(fetch_size, 1000),
                                          timeout_s=remaining, opaque_id=opaque_id)
            except ValueError:
                scroll_reason = "OpenDistro SQL 的 _explain 未返回可等价执行的明细搜索计划。"
            except (EsError, OSError, ConnectError) as error:
                if isinstance(error, EsError) and is_auth_rejected(error):
                    raise
                scroll_reason = (
                    "未能读取或执行 OpenDistro SQL 的原生滚动搜索计划。"
                    + (f" {_brief(error)}" if getattr(error, "diagnostic", None) else "")
                )
            return None

        if wire.requested_limit is not None and wire.requested_limit > MAX_LIMIT:
            if (page := scroll()) is not None:
                return page
        try:
            page = self._start_sql(client, wire, fetch_size, max(0.001, deadline - time.monotonic()),
                                   opaque_id, cursor_paging)
        except EsError as error:
            if error.result_window and scroll_reason is None and error.result_window[1] > MAX_LIMIT:
                if (page := scroll()) is not None:
                    return page
            if scroll_reason:
                error.scroll_fallback_reason = scroll_reason
                if error.diagnostic:
                    error.diagnostic += " " + scroll_reason
            raise
        runtime = getattr(getattr(client, "transport", None), "runtime", None)
        is_mrs = getattr(runtime, "is_mrs_node", None)
        mrs_node = callable(is_mrs) and client.last_node is not None and is_mrs(client.last_node)
        # MRS SQL and standard OpenDistro 1.13 JDBC can report the capped page
        # size (e.g., 200) as total when sql.cursor.enabled is false. Its fixed
        # boundary does not prove that the table has only those rows, so any
        # scroll-eligible detail query truncated at the row cap needs scroll.
        needs_scroll = page.truncated and (
            mrs_node
            or (page.total or 0) > MAX_LIMIT
            or (page.total or 0) > len(page.rows)
            or (wire.scroll_detail and page.truncation_kind == "rows")
        )
        if needs_scroll and scroll_reason is None:
            if (complete := scroll()) is not None:
                return complete
        if page.truncated:
            page.truncation_reason = "OpenDistro SQL 游标不可用。"
            if scroll_reason:
                page.truncation_reason += scroll_reason
        return page

    def _start_sql(self, client, wire, fetch_size, timeout_s, opaque_id, cursor_paging):
        body: dict[str, Any] = {"query": wire.text}
        if cursor_paging and not wire.aggregate:
            body["fetch_size"] = max(1, min(int(fetch_size), MAX_LIMIT))
        index = wire.relations[0] if wire.relations else None
        group_limit = None
        strict_shards = _needs_shard_evidence(client, self.name)
        count_search_index = (index if strict_shards and index and wire.count_all
                              and any(mark in index for mark in (".", "*", "?")) else None)
        metric_names = {projection.name for projection in wire.projections if projection.kind == "agg"}
        verify_top_n = (strict_shards and wire.group_depth > 0 and wire.requested_limit is not None
                        and len(wire.relations) == 1 and any(name in metric_names for name, _ in wire.sort_columns))
        if wire.simple_count_group:
            if wire.capped_limit is not None:
                body["fetch_size"] = min(wire.capped_limit, MAX_LIMIT)
            else:
                group_limit = max(1, min(int(fetch_size), wire.requested_limit or MAX_LIMIT, MAX_LIMIT))
        verify_native_count = None
        if (wire.simple_count or wire.simple_count_group) and not wire.has_limit and count_search_index is None:
            verify_native_count = lambda raw: _native_count_readable(wire, raw)
        response = client.call(Op.SQL, flavor=self.name, body=body, timeout_s=timeout_s, opaque_id=opaque_id,
                               sql_index=index, sql_format_fallback="json", sql_group_fetch_bound=group_limit,
                               guard_sql_shards=True, require_sql_shard_evidence=strict_shards,
                               sql_count_search_index=count_search_index, sql_top_n_wire=wire if verify_top_n else None,
                               confirm_sql_rows=lambda jdbc, raw: _same_native_rows(wire, jdbc, raw),
                               verify_native_count=verify_native_count)
        data = response.body
        if "hits" in data and "datarows" not in data:
            if wire.aggregate and not isinstance(data.get("aggregations"), Mapping):
                error = EsError(response.status, "JSON 响应未提供 SQL 聚合结果", type="unexpected_response")
                path = f"{self.endpoint()}?format=json" + (f"（索引 {index}）" if index else "")
                error.diagnostic = diagnostic("执行 SQL 查询", "POST", path, status=response.status, error=error,
                                              setting="SQL 接口的 format 参数")
                if client.sql_recovery:
                    error.diagnostic += f" {client.sql_recovery}"
                raise error
            return replace(flatten_nlpcn(data, wire, detail_limit=200, include_script_fields=True),
                           sql_shard_notice=response.sql_shard_notice)
        page = _jdbc_page(data)
        page.sql_shard_notice = response.sql_shard_notice
        # JDBC total may itself equal the server's capped size. Cursor-disabled
        # 1.13 defaults to 200 details; grouped queries commonly stop at 1000.
        # An explicit LIMIT reached in full is intentional, not truncation.
        row_count = len(page.rows)
        intentional_bound = wire.requested_limit is not None and row_count >= wire.requested_limit
        boundary = (response.sql_group_fetch_size or 1000) if wire.group_depth > 0 else 200
        if not page.cursor and not intentional_bound and (
            page.total is not None and page.total > row_count
            or row_count == boundary and (not wire.aggregate or wire.group_depth > 0)
        ):
            page.truncated = True
            page.truncation_kind = "groups" if wire.group_depth else "rows"
            page.truncation_limit = row_count
        return page

    def next(self, client, cursor, *, columns, timeout_s, opaque_id, sql_index=None):
        if isinstance(cursor, NativeScrollCursor):
            return self._next_scroll(client, cursor, columns=columns, timeout_s=timeout_s,
                                     opaque_id=opaque_id, sql_index=sql_index)
        response = client.call(Op.SQL, flavor=self.name, body={"cursor": cursor}, timeout_s=timeout_s, opaque_id=opaque_id,
                               stage="读取 SQL 下一页", sql_index=sql_index, guard_sql_shards=True,
                               require_sql_shard_evidence=_needs_shard_evidence(client, self.name))
        page = _jdbc_page(response.body, columns)
        page.sql_shard_notice = response.sql_shard_notice
        return page

    def close(self, client, cursor, *, sql_index=None):
        if isinstance(cursor, NativeScrollCursor):
            self._close_scroll(client, cursor, sql_index=sql_index)
        else:
            super().close(client, cursor, sql_index=sql_index)


class OpenSearchSql(OpenDistroSql):
    name = "opensearch"
    label = "OpenSearch SQL"


def _nlpcn_mode_order(server_version: str = "", preferred: str | None = None) -> tuple[str, ...]:
    head = (server_version or "").strip().split(".", 1)[0]
    base = ("sql_json", "sql_text", "sql_query", "nlpcn_json") if head.isdigit() and int(head) < 7 else (
        "nlpcn_json", "sql_json", "sql_text", "sql_query"
    )
    if preferred and preferred in base:
        return (preferred, *(m for m in base if m != preferred))
    return base


def _nlpcn_mode_label(mode: str) -> str:
    return {
        "nlpcn_json": "POST /_nlpcn/sql（JSON）",
        "sql_json": "POST /_sql（JSON）",
        "sql_text": "POST /_sql（纯文本）",
        "sql_query": "GET /_sql?sql=...（查询参数）",
    }.get(mode, mode)


def _nlpcn_explain_label(mode: str) -> str:
    return {
        "nlpcn_json": "POST /_nlpcn/sql/explain",
        "sql_json": "POST /_sql/_explain",
        "sql_text": "POST /_sql/_explain（纯文本）",
        "sql_query": "GET /_sql/_explain?sql=...",
    }.get(mode, mode)


_NLPCN_MODE_400_KINDS = frozenset({
    "invalid_index_name_exception",
    "parse_exception",
    "json_parse_exception",
    "x_content_parse_exception",
    "mapper_parsing_exception",
})


def _nlpcn_mode_rejected(error: EsError) -> bool:
    if is_auth_rejected(error) or is_permission_denied(error) or error.request_size_setting:
        return False
    if is_endpoint_missing(error):
        return True
    if error.status in (404, 405, 406, 415):
        return True
    if error.status == 400:
        kinds = error.kinds()
        return bool(kinds & _NLPCN_MODE_400_KINDS) or not kinds
    return False


class NlpcnSql(_NativeScrollSql):
    name = "nlpcn"
    label = "NLPchina SQL"
    identifier_quote = "`"
    limit_required = True
    has_cursor = True
    query_key = "sql"

    @staticmethod
    def _remember_mode(client: EsHttpClient, mode: str) -> None:
        client.nlpcn_mode = mode
        runtime = getattr(getattr(client, "transport", None), "runtime", None)
        if runtime is not None:
            runtime.nlpcn_mode = mode
            runtime._nlpcn_mode_confirmed = True

    @staticmethod
    def _call_explain(client: EsHttpClient, sql_text: str, *, mode: str, timeout_s: float,
                      retry_window_s: float | None = None, opaque_id: str | None = None):
        kwargs: dict[str, Any] = {"flavor": "nlpcn", "nlpcn_mode": mode, "timeout_s": timeout_s, "opaque_id": opaque_id}
        if retry_window_s is not None:
            kwargs["retry_window_s"] = retry_window_s
        if mode == "sql_query":
            return client.call(Op.NLPCN_EXPLAIN_GET, sql_query=sql_text, **kwargs)
        return client.call(Op.NLPCN_EXPLAIN, body={"sql": sql_text}, **kwargs)

    @staticmethod
    def _call_sql_mode(client: EsHttpClient, sql_text: str, *, mode: str, timeout_s: float,
                       opaque_id: str | None = None, sql_index: str | None = None,
                       stage: str | None = None, retry_window_s: float | None = None):
        kwargs: dict[str, Any] = {"flavor": "nlpcn", "nlpcn_mode": mode, "timeout_s": timeout_s,
                                  "opaque_id": opaque_id, "sql_index": sql_index}
        if stage is not None:
            kwargs["stage"] = stage
        if retry_window_s is not None:
            kwargs["retry_window_s"] = retry_window_s
        if mode == "sql_query":
            return client.call(Op.SQL_GET, sql_query=sql_text, **kwargs)
        return client.call(Op.SQL, body={"sql": sql_text}, **kwargs)

    def _run_sql(self, client: EsHttpClient, sql_text: str, *, timeout_s: float,
                 opaque_id: str | None = None, sql_index: str | None = None, stage: str | None = None):
        runtime = getattr(getattr(client, "transport", None), "runtime", None)
        confirmed = bool(getattr(runtime, "_nlpcn_mode_confirmed", False))
        version = str((getattr(runtime, "server", None) or {}).get("version")
                      or (getattr(runtime, "connection", None) or {}).get("server_version") or "")
        current = client.nlpcn_mode or getattr(runtime, "nlpcn_mode", None)
        modes = (current,) if (confirmed and current) else _nlpcn_mode_order(version, current)
        last_error: EsError | None = None
        for idx, mode in enumerate(modes):
            try:
                response = self._call_sql_mode(client, sql_text, mode=mode, timeout_s=timeout_s,
                                               opaque_id=opaque_id, sql_index=sql_index, stage=stage)
            except EsError as error:
                last_error = error
                if idx + 1 < len(modes) and _nlpcn_mode_rejected(error):
                    continue
                raise
            self._remember_mode(client, mode)
            return response
        assert last_error is not None
        raise last_error

    def probe(self, client: EsHttpClient, *, rules: Sequence[Rule] = (),
              server_version: str = "") -> tuple[list[str], bool | None]:
        # SELECT 1 在 nlpcn 上会 500（必须有 FROM）；explain 只翻译成 DSL、不查索引，索引不存在也回 200
        runtime = getattr(getattr(client, "transport", None), "runtime", None)
        version = server_version or str((getattr(runtime, "server", None) or {}).get("version")
                                        or (getattr(runtime, "connection", None) or {}).get("server_version") or "")
        modes = _nlpcn_mode_order(version, client.nlpcn_mode or getattr(runtime, "nlpcn_mode", None))
        probe_sql = "SELECT a FROM rubik_probe LIMIT 1"
        timeout = min(client.timeout_s, 30.0)
        evidence: list[str] = []
        last_error: EsError | None = None
        sql_explain_missing = False
        for mode in modes:
            if mode == "sql_text" and sql_explain_missing:
                continue
            try:
                result = self._call_explain(client, probe_sql, mode=mode, timeout_s=timeout, retry_window_s=0)
            except EsError as error:
                last_error = error
                if is_auth_rejected(error) or is_permission_denied(error):
                    raise
                if not _nlpcn_mode_rejected(error):
                    raise
                if mode == "sql_json" and error.status in (404, 405):
                    sql_explain_missing = True
                evidence.append(_brief(error))
                continue
            self._remember_mode(client, mode)
            return [*evidence, f"NLPchina SQL {_nlpcn_explain_label(mode)} 返回 HTTP {result.status}（{_nlpcn_mode_label(mode)}）"], None
        # Some gateways/plugins expose only the SQL endpoint without explain; confirm via zero-data SQL probe.
        from .field_discovery import scoped_probe_wire
        scoped = next(iter(_scoped_probe_targets(client, rules, evidence)), None)
        wire = scoped_probe_wire(scoped, self.name, sample=False) if scoped else None
        direct_sql = wire.text if wire is not None else probe_sql
        sql_post_missing = False
        for mode in modes:
            if mode == "sql_text" and sql_post_missing:
                continue
            try:
                result = self._call_sql_mode(client, direct_sql, mode=mode, timeout_s=timeout,
                                             sql_index=scoped if wire is not None else None,
                                             stage="检查 SQL 接口", retry_window_s=0)
            except EsError as error:
                if is_auth_rejected(error) or is_permission_denied(error):
                    raise
                # index_not_found_exception on rubik_probe proves the SQL plugin parsed and routed the query.
                if wire is None and "index_not_found_exception" in error.kinds():
                    self._remember_mode(client, mode)
                    return [*evidence, f"NLPchina SQL {_nlpcn_mode_label(mode)} 解析测试语句通过（HTTP {error.status} index_not_found_exception）"], None
                if not _nlpcn_mode_rejected(error):
                    raise
                if mode == "sql_json" and error.status in (404, 405):
                    sql_post_missing = True
                last_error = error
                evidence.append(_brief(error))
                continue
            self._remember_mode(client, mode)
            return [*evidence, f"NLPchina SQL {_nlpcn_mode_label(mode)} 返回 HTTP {result.status}"], None
        assert last_error is not None
        raise last_error

    def describe(self, client: EsHttpClient, relation: str, *, timeout_s: float) -> Mapping[str, Any]:
        return self._run_sql(client, f"DESCRIBE TABLES LIKE {relation}", timeout_s=timeout_s,
                             sql_index=relation, stage="用 SQL 读取字段定义").body

    def _explain_for_scroll(self, client: EsHttpClient, wire: WireSql, *, timeout_s: float,
                            opaque_id: str | None = None) -> Mapping[str, Any]:
        runtime = getattr(getattr(client, "transport", None), "runtime", None)
        mode = client.nlpcn_mode or getattr(runtime, "nlpcn_mode", None) or "nlpcn_json"
        return self._call_explain(client, wire.text, mode=mode, timeout_s=timeout_s, opaque_id=opaque_id).body

    def start(self, client, wire, *, fetch_size, timeout_s, time_zone, opaque_id, cursor_paging):
        index = wire.relations[0] if wire.relations else None
        can_scroll = not wire.aggregate and len(wire.relations) == 1
        if can_scroll and wire.requested_limit is not None and wire.requested_limit > MAX_LIMIT:
            try:
                return self._start_scroll(client, wire, fetch_size=max(fetch_size, 1000),
                                          timeout_s=timeout_s, opaque_id=opaque_id)
            except (EsError, ConnectError, ValueError) as exc:
                if isinstance(exc, EsError) and (is_auth_rejected(exc) or is_permission_denied(exc)):
                    raise
        try:
            data = self._run_sql(client, wire.text, timeout_s=timeout_s, opaque_id=opaque_id, sql_index=index).body
        except EsError as exc:
            if can_scroll and exc.result_window is not None:
                try:
                    return self._start_scroll(client, wire, fetch_size=max(fetch_size, 1000),
                                              timeout_s=timeout_s, opaque_id=opaque_id)
                except (EsError, ConnectError, ValueError):
                    raise exc from None
            raise
        page = flatten_nlpcn(data, wire)
        if can_scroll and page.truncated and (wire.requested_limit is None or wire.requested_limit > len(page.rows)):
            try:
                return self._start_scroll(client, wire, fetch_size=max(fetch_size, 1000),
                                          timeout_s=timeout_s, opaque_id=opaque_id)
            except (EsError, ConnectError, ValueError):
                return page
        return page

    def next(self, client, cursor, *, columns, timeout_s, opaque_id, sql_index=None):
        return self._next_scroll(client, cursor, columns=columns, timeout_s=timeout_s,
                                 opaque_id=opaque_id, sql_index=sql_index)

    def close(self, client, cursor, *, sql_index=None):
        self._close_scroll(client, cursor, sql_index=sql_index)


FLAVORS: dict[str, SqlFlavor] = {
    f.name: f for f in (XPackSql(), OpenSearchSql(), OpenDistroSql(), NlpcnSql(), RootJdbcSql())
}


def _cursor_setting(settings: Mapping[str, Any]) -> bool | None:
    found = cluster_sql_setting(settings, "sql.cursor.enabled")
    if found is not None:
        value = str(found[2]).lower()
        if value in {"true", "false"}:
            return value == "true"
    return None


def cluster_sql_setting(settings: Mapping[str, Any], suffix: str) -> tuple[str, str, Any] | None:
    """取明确提供的集群值。临时设置优先，其次持久设置，再到服务端默认值。"""
    for scope in ("transient", "persistent", "defaults"):
        node = settings.get(scope)
        if not isinstance(node, Mapping):
            continue
        for namespace in ("opendistro", "plugins", "opensearch"):
            name = f"{namespace}.{suffix}"
            value = node.get(name)
            if value is not None:
                return name, scope, value
            current: Any = node
            for part in name.split("."):
                current = current.get(part) if isinstance(current, Mapping) else None
            if current is not None:
                return name, scope, current
    return None


# --------------------------------------------------------------------------- nlpcn 的 ES 原生响应 → 行


def _bucket_key(bucket: Mapping[str, Any]) -> Any:
    return bucket.get("key_as_string", bucket.get("key"))


def _metric(container: Mapping[str, Any], projection: Projection) -> Any:
    for key in projection.agg_keys:
        found = container.get(key)
        if isinstance(found, Mapping):
            if "value_as_string" in found:
                return found["value_as_string"]
            if "value" in found:
                value = found["value"]
                # 指标一律回浮点（long 列的 MIN / MAX / SUM 也是 1.0）；整数值还原成整数
                return int(value) if isinstance(value, float) and value.is_integer() else value
    if projection.count_star and "doc_count" in container:
        return container["doc_count"]
    return None


def _group_child(bucket: Mapping[str, Any]) -> tuple[str, Mapping[str, Any]] | None:
    """bucket 里下一层分组：值是带 ``buckets`` 的对象。"""
    for key, value in bucket.items():
        if isinstance(value, Mapping) and isinstance(value.get("buckets"), list):
            return key, value
    return None


def flatten_nlpcn(data: Mapping[str, Any], wire: WireSql, *, detail_limit: int = 1000,
                  include_script_fields: bool = False) -> Page:
    """按 SELECT 列表重排、补 NULL；明细在 ``hits.hits[]._source``，分组在 ``aggregations.<列>.buckets[]`` 逐层嵌套。"""
    projections = wire.projections
    hits = data.get("hits") or {}
    aggregations = data.get("aggregations")
    total = hits.get("total")
    total_value = total.get("value") if isinstance(total, Mapping) else total
    total_lower_bound = isinstance(total, Mapping) and total.get("relation") != "eq"
    if isinstance(aggregations, Mapping) and wire.aggregate:
        if wire.group_depth == 0:
            row = [_metric(aggregations, p) if p.kind == "agg" else None for p in projections]
            accuracy = {}
            if any(p.count_star for p in projections) and all(v is None for v in row):
                row = [total_value if p.count_star else None for p in projections]
                if total_lower_bound:
                    accuracy = {p.name: "lower_bound" for p in projections if p.count_star}
            return Page(columns=[(p.name, None) for p in projections], rows=[row], value_accuracy=accuracy)
        rows: list[list[Any]] = []
        truncated = False
        group_limit = None

        def walk(container: Mapping[str, Any], keys: list[Any]) -> None:
            nonlocal truncated, group_limit
            child = _group_child(container)
            if child is None or len(keys) >= wire.group_depth:
                row: list[Any] = []
                for p in projections:
                    if p.kind == "group" and p.group_index is not None and p.group_index < len(keys):
                        row.append(keys[p.group_index])
                    elif p.kind == "agg":
                        row.append(_metric(container, p))
                    else:
                        row.append(None)
                rows.append(row)
                return
            _, group = child
            if int(group.get("sum_other_doc_count") or 0) > 0:
                truncated = True
                group_limit = len(group.get("buckets") or [])
            for bucket in group.get("buckets") or []:
                if isinstance(bucket, Mapping):
                    walk(bucket, [*keys, _bucket_key(bucket)])

        walk(aggregations, [])
        return Page(columns=[(p.name, None) for p in projections], rows=rows, truncated=truncated,
                    truncation_kind="groups" if truncated else None, truncation_limit=group_limit)
    search_rows = [h for h in hits.get("hits") or [] if isinstance(h, Mapping)]
    documents = [h.get("_source") or {} for h in search_rows]
    names: list[str] = []
    paths: list[str | None] = []
    for p in projections:
        if p.kind == "star":
            seen: dict[str, None] = {}
            for doc in documents:
                for key in doc:
                    seen.setdefault(str(key), None)
            names.extend(seen)
            paths.extend(seen)
        else:
            names.append(p.name)
            paths.append(p.path)
    rows: list[list[Any]] = []
    for hit, document in zip(search_rows, documents):
        fields = (hit.get("fields") or {}) if include_script_fields else {}
        row = []
        for name, path in zip(names, paths):
            if name in fields:
                cell = fields[name]
                row.append(cell[0] if isinstance(cell, list) and len(cell) == 1 else cell)
            else:
                row.append(flatten_source(document, path) if path else None)
        rows.append(row)
    intentional_bound = wire.requested_limit is not None and len(rows) >= wire.requested_limit
    truncated = not intentional_bound and (total_lower_bound or
        isinstance(total_value, int) and total_value > len(rows) or not wire.has_limit and len(rows) == detail_limit)
    return Page(columns=[(name, None) for name in names], rows=rows, truncated=truncated,
                truncation_kind="rows" if truncated else None, truncation_limit=len(rows) if truncated else None)


# --------------------------------------------------------------------------- 探测


def _verified_native_page(wire: WireSql, raw: Mapping[str, Any]) -> Page | None:
    if not isinstance(raw.get("hits"), Mapping) or wire.aggregate and not isinstance(raw.get("aggregations"), Mapping):
        return None

    def exact_buckets(value: Any) -> bool:
        if isinstance(value, Mapping):
            if value.get("doc_count_error_upper_bound", 0) != 0:
                return False
            return all(exact_buckets(item) for item in value.values())
        return not isinstance(value, list) or all(exact_buckets(item) for item in value)

    if not exact_buckets(raw.get("aggregations")):
        return None
    try:
        page = flatten_nlpcn(raw, wire, detail_limit=200, include_script_fields=True)
    except (AttributeError, TypeError, ValueError):
        return None
    limited_groups = (
        page.truncation_kind == "groups" and wire.ordered and wire.requested_limit == len(page.rows)
    )
    return page if (not page.truncated or limited_groups) and not page.value_accuracy else None


def _native_count_readable(wire: WireSql, raw: Mapping[str, Any]) -> bool:
    """Accept native counts only for the simple shapes the SQL adapter can decode."""
    page = _verified_native_page(wire, raw)
    if page is None:
        return False
    aggregations = raw["aggregations"]
    if wire.simple_count and _metric(aggregations, wire.projections[0]) is None:
        return False  # Require the SQL metric rather than hits.total.
    group = _group_child(aggregations) if wire.simple_count_group else None
    if wire.simple_count_group and group is None:
        return False
    if group is not None and any(not isinstance(bucket, Mapping) or type(bucket.get("key")) is not str
                                 for bucket in group[1]["buckets"]):
        return False
    count_columns = [i for i, projection in enumerate(wire.projections) if projection.count_star]
    return all(type(row[i]) is int and row[i] >= 0 for row in page.rows for i in count_columns)


def _same_native_rows(wire: WireSql, jdbc: Mapping[str, Any], raw: Mapping[str, Any]) -> bool:
    """A clean second execution only proves a JDBC result if its rows match."""
    page = _verified_native_page(wire, raw)
    if page is None:
        return False
    schema = jdbc.get("schema") or []
    columns = [str(column.get("alias") or column.get("name")) for column in schema]
    if [name for name, _ in page.columns] != columns:
        return False
    jdbc_rows = jdbc.get("datarows")
    if page.rows == jdbc_rows:
        return True
    if not isinstance(jdbc_rows, list):
        return False
    native_rows = page.rows
    from .dbapi import _DATE_TYPES, convert_value

    if any(str(column.get("type")).lower() in _DATE_TYPES for column in schema):
        date_types = [column.get("type") if str(column.get("type")).lower() in _DATE_TYPES else None for column in schema]
        try:
            native_rows = [[convert_value(value, kind, dt.UTC) for value, kind in zip(row, date_types)]
                           for row in native_rows]
            jdbc_rows = [[convert_value(value, kind, dt.UTC) for value, kind in zip(row, date_types)]
                         for row in jdbc_rows]
        except (OverflowError, OSError, ValueError):
            return False
        if native_rows == jdbc_rows:
            return True
    if wire.ordered:
        return False
    try:
        return Counter(map(tuple, native_rows)) == Counter(map(tuple, jdbc_rows))
    except TypeError:
        return False  # Nested values are comparable in their original row order only.


def server_facts(root: Mapping[str, Any] | None) -> dict[str, Any]:
    """``GET /`` → 版本、发行版、build_flavor、集群名。"""
    version = (root or {}).get("version") or {}
    version = version if isinstance(version, Mapping) else {}
    return {
        "version": str(version.get("number") or ""),
        "distribution": str(version.get("distribution") or "elasticsearch"),
        "build_flavor": str(version.get("build_flavor") or ""),
        "cluster_name": str((root or {}).get("cluster_name") or ""),
        "tagline": str((root or {}).get("tagline") or ""),
    }


#: 自动探测时候选的先后：官方 SQL 最稳，OpenSearch / OpenDistro 次之，NLPchina 只读保证最弱、排最后
_PRIORITY = {"xpack": 0, "opensearch": 1, "opendistro": 1, "nlpcn": 2}


def _candidates_from_plugins(components: Sequence[str]) -> list[str]:
    out: list[str] = []
    for name in components:
        lowered = name.lower()
        if lowered in ("opendistro-sql", "opendistro_sql"):
            out.append("opendistro")
        elif lowered in ("opensearch-sql", "opensearch_sql"):
            out.append("opensearch")
        elif lowered in ("sql", "elasticsearch-sql", "elasticsearch_sql"):
            out.append("nlpcn")
    return out


def detect_flavor(client: EsHttpClient, manual: str, root: Mapping[str, Any] | None, *,
                  root_evidence: str = "", probe_rules: Sequence[Rule] = ()) -> FlavorDecision:
    """风味探测；``manual`` 是用户的选择（``auto`` 或某个风味）。失败抛 :class:`FlavorMismatch`（evidence 在 message 里）。"""
    evidence: list[str] = [root_evidence] if root_evidence else []
    facts = server_facts(root)
    if manual and manual != "auto":
        flavor = FLAVORS.get(manual)
        if flavor is None:
            raise FlavorMismatch(f"未知的 SQL 风味：{manual}")
        try:
            probe_kwargs: dict[str, Any] = {"rules": probe_rules}
            if manual == "nlpcn":
                probe_kwargs["server_version"] = facts["version"]
            found, cursor = flavor.probe(client, **probe_kwargs)
        except (OSError, AllNodesFailed) as exc:
            raise EsSqlProbeNetworkError(_brief(exc), timed_out=_probe_timed_out(exc)) from exc
        except (EsError, ConnectError) as exc:
            if isinstance(exc, EsError) and classify(exc) in ("auth", "permission"):
                raise  # 接口在、身份或权限不够：归 auth / permission，不是风味不对
            if isinstance(exc, EsError) and exc.request_size_setting:
                exc.diagnostic = f"{_brief(exc)} 已尝试手动指定的 {flavor.label} 接口。"
                raise
            raise FlavorMismatch(f"{_brief(exc)} 已尝试手动指定为 {flavor.label} 的接口。") from exc
        return FlavorDecision(manual, [*evidence, f"手动指定为 {flavor.label}", *found], cursor)
    candidates: list[str] = []
    runtime = getattr(client.transport, "runtime", None)
    is_mrs_node = getattr(runtime, "is_mrs_node", None)
    mrs_opendistro = (facts["distribution"] == "elasticsearch" and facts["version"].startswith("7.10.")
                     and client.last_node is not None and callable(is_mrs_node) and is_mrs_node(client.last_node))
    if root is not None:
        evidence.append(f"GET / → 版本 {facts['version'] or '?'}，发行版 {facts['distribution']}，build_flavor={facts['build_flavor'] or '?'}")
        if facts["distribution"] == "opensearch":
            candidates.append("opensearch")
            if facts["version"].startswith("1."):
                candidates.append("opendistro")
        elif mrs_opendistro:
            candidates.append("opendistro")
            evidence.append("已识别华为 MRS Elasticsearch 7.10，先验证 OpenDistro SQL 接口。")
        elif facts["build_flavor"] == "default":
            try:
                info = client.call(Op.XPACK_INFO, timeout_s=min(client.timeout_s, 15.0), retry_window_s=0).body or {}
                features = info.get("features")
                sql = features.get("sql") if isinstance(features, Mapping) else None
                sql = sql if isinstance(sql, Mapping) else {}
                available = sql.get("available")
                evidence.append(f"GET /_xpack → features.sql.available={str(available).lower()}")
                if available is not False:
                    candidates.append("xpack")
            except (EsError, OSError, ConnectError) as exc:
                if isinstance(exc, EsError) and is_auth_rejected(exc):
                    raise
                evidence.append(_brief(exc))
                candidates.append("xpack")
    try:
        plugins = client.call(Op.CAT_PLUGINS, timeout_s=min(client.timeout_s, 15.0), retry_window_s=0).body or []
        components = [str(p.get("component") or "") for p in plugins if isinstance(p, Mapping)]
        evidence.append(f"GET /_cat/plugins → {', '.join(sorted(set(components))) or '无插件'}")
        for name in _candidates_from_plugins(components):
            if name not in candidates:
                candidates.append(name)
    except (EsError, OSError, ConnectError) as exc:
        if isinstance(exc, EsError) and is_auth_rejected(exc):
            raise
        evidence.append(f"{_brief(exc)} 已跳过插件清单，直接试 SQL 接口。")
    candidates.sort(key=lambda name: -1 if mrs_opendistro and name == "opendistro" else _PRIORITY[name])
    candidates += [name for name in FLAVORS if name not in candidates]
    rejected: list[EsError] = []
    probe_failures: list[BaseException] = []
    root_format_rejected = False
    for name in candidates:
        if name == "root_jdbc" and not root_format_rejected:
            continue
        flavor = FLAVORS[name]
        try:
            options: dict[str, Any] = {"try_other_sql_on_500": True} if name == "xpack" else {}
            if name == "nlpcn":
                options["server_version"] = facts["version"]
            found, cursor = flavor.probe(client, rules=probe_rules, **options)
        except FlavorScopeUnavailable as exc:
            evidence.append(str(exc))
            probe_failures.append(exc)
            continue
        except (EsError, OSError, ConnectError) as exc:
            if isinstance(exc, EsError) and is_auth_rejected(exc):
                raise
            if name == "xpack" and isinstance(exc, EsError) and not is_endpoint_missing(exc):
                # A SQL endpoint answered but rejected the request format or used another JSON shape.
                # Select the alternate only when it returns a valid JDBC response to the same read.
                root_format_rejected = (
                    exc.status == 200 and exc.type == "unexpected_response"
                    or exc.status in (400, 406, 415) and classify(exc) not in ("auth", "permission")
                )
            evidence.append(f"{_brief(exc)} {flavor.label} → 探测未通过。")
            probe_failures.append(exc)
            if isinstance(exc, EsError) and classify(exc) in ("auth", "permission") and not is_endpoint_missing(exc):
                rejected.append(exc)
            continue
        evidence.extend(found)
        evidence.append(f"判定为 {flavor.label}")
        return FlavorDecision(name, evidence, cursor)
    attempts = "已尝试 " + " ".join(evidence)
    if rejected:
        error = rejected[0]
        error.diagnostic = f"{_brief(error)} {attempts}"
        raise error
    if scoped := next((error for error in probe_failures if isinstance(error, FlavorScopeUnavailable)), None):
        raise FlavorScopeUnavailable(f"已尝试以下 SQL 接口。{attempts}") from scoped
    if limited := next((error for error in probe_failures if isinstance(error, EsError) and error.request_size_setting), None):
        alternatives = " ".join(dict.fromkeys(_brief(error) for error in probe_failures if error is not limited))
        limited.diagnostic = f"{_brief(limited)} 已尝试自动识别 SQL 接口。"
        if alternatives:
            limited.diagnostic += f" 其他接口的结果。{alternatives}"
        raise limited
    if network := next((error for error in probe_failures if isinstance(error, (OSError, AllNodesFailed))), None):
        other_probes = [_brief(error) for error in probe_failures if error is not network]
        message = _brief(network)
        if other_probes:
            message += " 另外尝试了以下 SQL 接口。" + " ".join(dict.fromkeys(other_probes))
        raise EsSqlProbeNetworkError(message, timed_out=_probe_timed_out(network)) from network
    raise FlavorMismatch(f"Elasticsearch 检查 SQL 接口，没有找到可用的 SQL 接口。{attempts}")
