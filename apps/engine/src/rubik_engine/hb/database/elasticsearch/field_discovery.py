"""同一账号的字段读取证据。SQL 元数据可能把字段级安全策略隐藏的列名也返回。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
import re
import threading
from collections.abc import Callable, Mapping
from fnmatch import fnmatchcase
from typing import Any, TypeVar

from sqlglot import exp

from ..net.errors import AuthRejected, ConnectError, EndpointMissing, PermissionDenied
from .client import EsHttpClient, EsTimeout, ExistsBatch, ExistsRequest, NamedExistsRequest, Op, SampleRequest, _failed_shards, _retry_cause
from .errors import EsError, is_endpoint_missing, is_permission_denied
from .flavors import FLAVORS, Page
from .pseudo_schema import RewriteError, WireSql, dialect_of, rewrite_for_wire


READ_ERRORS = (EsError, EsTimeout, ConnectError)
_ACTION = re.compile(r"\[((?:indices|cluster):[\w:/*-]+)\]")
_DESCRIBE_TARGET = re.compile(r"[\w.*-]+")
_FALLBACK_SAMPLE = 50
_FALLBACK_MAX_WORKERS = 8
_NAMED_EXISTS_TIMEOUT_S = 5.0
_T = TypeVar("_T")


def error_detail(error: EsError | EsTimeout | ConnectError) -> str:
    if diagnostic := getattr(error, "diagnostic", None):
        return diagnostic
    if isinstance(error, EsError):
        action = _ACTION.search(error.details or error.reason) if error.status in (401, 403) else None
        detail = f"（缺少 {action[1]}）" if action else ""
        return f"返回 HTTP {error.status}{detail}"
    if isinstance(error, EsTimeout):
        return "超时"
    return "连接失败"


def attempt(read: Callable[[], _T], label: str, evidence: list[str]) -> _T | None:
    try:
        return read()
    except READ_ERRORS as error:
        evidence.append(getattr(error, "diagnostic", None) or f"{label}{error_detail(error)}")
    except (KeyError, AttributeError, TypeError, ValueError):
        evidence.append(f"{label}响应无法解析")
    return None


def _sample_paths(value: Any, prefix: str = "") -> set[str]:
    paths: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else key
            paths.add(path)
            paths.update(_sample_paths(child, path))
    elif isinstance(value, list):
        for child in value:
            paths.update(_sample_paths(child, prefix))
    return paths


def search_fields(client: EsHttpClient, relation: str, *, evidence: list[str] | None = None) -> tuple[set[str], int]:
    response = client.sample(relation, SampleRequest(fields=(), size=_FALLBACK_SAMPLE, first_hits=True),
                             evidence=evidence).body
    hits = (response.get("hits") or {}).get("hits") or []
    visible = set()
    for hit in hits:
        visible.update(_sample_paths(hit.get("_source") or {}))
    return visible, len(hits)


def _visible_value(response: Any) -> bool:
    if not isinstance(response, Mapping) or "error" in response or _failed_shards(response) != 0:
        raise ValueError("字段存在检查没有返回完整分片")
    if response.get("timed_out"):
        raise EsTimeout("字段存在检查超时")
    total = response["hits"]["total"]
    count = total.get("value") if isinstance(total, Mapping) else total
    if type(count) is not int or count < 0:
        raise ValueError("字段存在检查没有返回有效的命中数")
    if count > 0:
        return True
    if isinstance(total, Mapping) and total.get("relation") != "eq":
        raise ValueError("字段存在检查没有返回完整分片的零命中结果")
    return False


def _is_msearch_denied(error: BaseException) -> bool:
    if not isinstance(error, EsError):
        return False
    if error.status == 401:
        return False
    return error.status in (400, 403, 404, 405) or is_permission_denied(error) or is_endpoint_missing(error)


def _named_exists_matches(response: Any, request: NamedExistsRequest) -> tuple[set[str], bool]:
    """Only witnessed names are positive; only a complete exact zero is negative."""
    present = _visible_value(response)
    shards = response["_shards"]
    if (response.get("timed_out") is not False or not isinstance(shards, Mapping)
            or any(type(shards.get(key)) is not int or shards[key] < 0 for key in ("total", "successful", "failed"))
            or shards["total"] <= 0 or shards["successful"] != shards["total"]):
        raise ValueError("合并字段检查缺少完整搜索状态")
    hits = response["hits"].get("hits", [])
    if not isinstance(hits, list) or len(hits) > request.SIZE:
        raise ValueError("合并字段检查未返回有限命中列表")
    token_fields = request.token_fields()
    matched = set()
    for hit in hits:
        tokens = hit.get("matched_queries") if isinstance(hit, Mapping) else None
        if (not isinstance(tokens, list) or not tokens
                or any(not isinstance(token, str) or token not in token_fields for token in tokens)):
            raise ValueError("合并字段检查未返回本次查询的命中名称")
        matched.update(token_fields[token] for token in tokens)
    if matched and present:
        return matched, False
    if not hits and not present and response.get("terminated_early") is False:
        return set(), True
    raise ValueError("合并字段检查未能证明字段存在或完整零命中")


class FieldVisibility:
    """在同一个索引内复用可见性结果。样本只能补充已经观察到的字段。"""

    def __init__(self, client: EsHttpClient, relation: str, nested_paths: Mapping[str, tuple[str, ...]]) -> None:
        self.client = client
        self.relation = relation
        self.nested_paths = nested_paths
        self.matches: dict[str, bool] = {}
        self.unverified: dict[str, str] = {}
        self.search_denial: str | None = None
        self.sample: set[str] | None = None
        self.notes: list[str] = []
        self.batch_available = callable(getattr(client, "visibility_fallback", None))
        self.batch_fallback_announced = False

    def _runtime(self) -> Any:
        return getattr(getattr(self.client, "transport", None), "runtime", None)

    def _probe(self, name: str) -> ExistsRequest:
        return ExistsRequest(name, self.nested_paths.get(name, ()))

    def _run_batch(self, batch: list[str]) -> str | None:
        runtime = self._runtime()
        try:
            result = self.client.call(Op.SEARCH_EXISTS_BATCH, index=self.relation,
                                      body=ExistsBatch(tuple(self._probe(name) for name in batch))).body
            replies = result["responses"]
            if len(replies) != len(batch):
                raise ValueError("批量搜索响应的结果数与请求数不同")
        except READ_ERRORS as error:
            reason = _retry_cause(error)
            self.batch_available = False
            if runtime is not None and _is_msearch_denied(error):
                runtime.msearch_available = False
                runtime.msearch_denial_reason = reason
            return reason
        except (AttributeError, KeyError, TypeError, ValueError):
            self.batch_available = False
            return "响应缺少所需的字段检查结果"
        if runtime is not None and getattr(runtime, "msearch_available", None) is None:
            runtime.msearch_available = True
        fallback_reason = None
        for name, reply in zip(batch, replies, strict=True):
            try:
                self.matches[name] = _visible_value(reply)
            except (KeyError, TypeError, ValueError, EsTimeout):
                fallback_reason = fallback_reason or "部分查询未返回完整分片结果"
        return fallback_reason

    def _check_batches(self, names: list[str]) -> None:
        if not self.batch_available or len(names) < 16:
            return
        runtime = self._runtime()
        msearch_lock = getattr(runtime, "_msearch_lock", None)
        if runtime is not None and getattr(runtime, "msearch_available", None) is False:
            self.batch_available = False
            return
        fallback_reason = None
        offset = 0
        if runtime is not None and msearch_lock is not None and getattr(runtime, "msearch_available", None) is None:
            # Single-flight the first _msearch across concurrent indices so a denied
            # _msearch is attempted only once per data source for the session.
            with msearch_lock:
                if getattr(runtime, "msearch_available", None) is False:
                    self.batch_available = False
                    return
                if getattr(runtime, "msearch_available", None) is None:
                    batch = names[:ExistsBatch.LIMIT]
                    fallback_reason = self._run_batch(batch)
                    offset = ExistsBatch.LIMIT
        if self.batch_available:
            for pos in range(offset, len(names), ExistsBatch.LIMIT):
                if runtime is not None and getattr(runtime, "msearch_available", None) is False:
                    self.batch_available = False
                    break
                batch = names[pos:pos + ExistsBatch.LIMIT]
                reason = self._run_batch(batch)
                if reason:
                    fallback_reason = fallback_reason or reason
                if not self.batch_available:
                    break
        if fallback_reason and not self.batch_fallback_announced:
            self.batch_fallback_announced = True
            self.client.visibility_fallback(self.relation, fallback_reason)

    def _check_one(self, client: EsHttpClient, name: str) -> tuple[bool | None, str | None, bool]:
        try:
            response = client.call(Op.SEARCH_EXISTS, index=self.relation, body=self._probe(name),
                                   request_context={"field": name}).body
            return _visible_value(response), None, False
        except READ_ERRORS as error:
            reason = error_detail(error)
            denied = isinstance(error, EsError) and error.status in (401, 403) and (
                error.status == 401 or "indices:data/read/search" in (error.details or error.reason)
            )
            return None, reason, denied
        except (AttributeError, KeyError, TypeError, ValueError):
            return None, "字段存在检查未返回完整、可解析的分片结果", False

    def _check_named(self, names: list[str], runtime: Any) -> None:
        connection = getattr(runtime, "connection", None) or {}
        auth = getattr(runtime, "auth_method", None) or connection.get("auth")
        if (auth != "basic" or getattr(runtime, "flavor_name", None) != "opendistro"
                or getattr(runtime, "msearch_available", None) is not False):
            return
        for pos in range(0, len(names), NamedExistsRequest.LIMIT):
            remaining = names[pos:pos + NamedExistsRequest.LIMIT]
            while remaining:
                request = NamedExistsRequest(tuple(self._probe(name) for name in remaining))
                try:
                    response = self.client.call(Op.SEARCH_EXISTS_NAMED, index=self.relation, body=request,
                                                timeout_s=min(self.client.timeout_s, _NAMED_EXISTS_TIMEOUT_S),
                                                retry_window_s=0, max_attempts=1).body
                    matched, empty = _named_exists_matches(response, request)
                except (EsError, EsTimeout, ConnectError, AttributeError, KeyError, TypeError, ValueError) as error:
                    if isinstance(error, (AuthRejected, EndpointMissing, PermissionDenied)) or (
                        isinstance(error, EsError) and (error.status == 401 or is_permission_denied(error)
                                                         or is_endpoint_missing(error))
                    ):
                        self.notes.append("合并字段检查接口或权限不可用，继续逐字段核对")
                        return
                    # Only unresolved fields in this group need the per-field path.
                    note = "部分字段未能通过合并检查确认，继续逐字段核对"
                    if note not in self.notes:
                        self.notes.append(note)
                    break
                if empty:
                    self.matches.update((name, False) for name in remaining)
                    break
                self.matches.update((name, True) for name in matched)
                remaining = [name for name in remaining if name not in matched]

    def _max_fallback_workers(self, runtime: Any) -> int:
        bc = getattr(runtime, "build_concurrency", None)
        cap = getattr(bc, "manual_cap", None) or getattr(bc, "maximum", None)
        if isinstance(cap, int) and cap > 0:
            return max(1, min(_FALLBACK_MAX_WORKERS, cap))
        return _FALLBACK_MAX_WORKERS

    def _check_remaining_concurrent(self, remaining: list[str], runtime: Any) -> None:
        workers = min(self._max_fallback_workers(runtime), len(remaining))
        lock = threading.Lock()
        stop = threading.Event()
        iterator = iter(remaining)
        progress_cb = getattr(self.client, "progress", None)
        trace_cb = getattr(self.client, "trace", None)
        factory = getattr(runtime, "field_fallback_concurrency", None)
        cm = factory(workers) if callable(factory) else nullcontext()

        def worker() -> None:
            worker_client = runtime.client()
            if progress_cb is not None and getattr(worker_client, "progress", None) is None:
                worker_client.progress = progress_cb
            if trace_cb is not None and getattr(worker_client, "trace", None) is None:
                worker_client.trace = trace_cb
            try:
                while True:
                    with lock:
                        if stop.is_set():
                            return
                        name = next(iterator, None)
                    if name is None:
                        return
                    matched, reason, denied = self._check_one(worker_client, name)
                    with lock:
                        if matched is not None:
                            self.matches[name] = matched
                        elif reason is not None:
                            self.unverified[name] = reason
                            if reason not in self.notes:
                                self.notes.append(reason)
                            if denied:
                                self.search_denial = reason
                                stop.set()
            finally:
                worker_client.close()

        with cm:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="es-field-check") as pool:
                futures = [pool.submit(copy_context().run, worker) for _ in range(workers)]
                for future in futures:
                    future.result()
        if self.search_denial:
            for name in remaining:
                if name not in self.matches and name not in self.unverified:
                    self.unverified[name] = self.search_denial

    def check(self, candidates: Mapping[str, str], *, source_only: set[str],
              sql_values: set[str] | None = None) -> set[str]:
        names = [name for name in candidates if name and not name.startswith("_")]
        pending = []
        for name in names:
            if name in self.matches or name in self.unverified or name in (self.sample or ()):
                continue
            if any(char in name for char in "*?"):
                self.unverified[name] = "字段名会被存在查询当成通配符"
                continue
            if self.search_denial:
                self.unverified[name] = self.search_denial
                continue
            pending.append(name)
        self._check_batches(pending)
        remaining = [name for name in pending if name not in self.matches]
        runtime = self._runtime()
        self._check_named(remaining, runtime)
        remaining = [name for name in remaining if name not in self.matches]
        if (remaining and runtime is not None and callable(getattr(runtime, "client", None))
                and len(remaining) > 1 and self._max_fallback_workers(runtime) > 1):
            self._check_remaining_concurrent(remaining, runtime)
        else:
            for name in remaining:
                if self.search_denial:
                    self.unverified[name] = self.search_denial
                    continue
                matched, reason, denied = self._check_one(self.client, name)
                if matched is not None:
                    self.matches[name] = matched
                elif reason is not None:
                    self.unverified[name] = reason
                    if reason not in self.notes:
                        self.notes.append(reason)
                    if denied:
                        self.search_denial = reason

        sampled_names = {name for name in names if name in self.unverified or self.matches.get(name) is False
                         and (name in source_only or candidates[name] in ("object", "nested"))}
        for name in sampled_names:
            self.unverified.setdefault(name, "存在查询未发现可索引值，文档来源中仍可能有该字段")
        if sampled_names and self.sample is None:
            self.notes.append(f"用最多 {_FALLBACK_SAMPLE} 条同账号搜索样本补充可见字段")
            sampled = attempt(lambda: search_fields(self.client, self.relation, evidence=self.notes), "同账号搜索样本", self.notes)
            self.sample = sampled[0] if sampled is not None else set()
            if sampled is not None:
                self.notes.append(f"搜索样本返回 {sampled[1]} 条文档")

        confirmed = {name for name in names if self.matches.get(name)}
        confirmed.update(set(names) & (self.sample or set()))
        if sql_values:
            confirmed.update(sampled_names & sql_values)
        for name in confirmed:
            self.unverified.pop(name, None)
        return confirmed

    def unverified_note(self) -> str:
        grouped: dict[str, list[str]] = {}
        for name, reason in self.unverified.items():
            grouped.setdefault(reason, []).append(name)
        return "；".join(f"未能确认字段 {'、'.join(names)}（{reason}）" for reason, names in grouped.items())

    def summary(self) -> str:
        notes = []
        if self.matches:
            zeros = sum(not matched for matched in self.matches.values())
            notes.append(f"字段存在检查覆盖 {len(self.matches)} 个候选，{zeros} 个字段匹配文档数为 0")
        if unverified := self.unverified_note():
            notes.append(unverified)
        return "，".join(notes + self.notes)


def describe_fields(client: EsHttpClient, relation: str, flavor: str) -> dict[str, str]:
    # DESCRIBE uses a plugin-specific LIKE grammar. Only pass one validated ES
    # name or pattern, and only accept metadata rows for that name/pattern.
    if not _DESCRIBE_TARGET.fullmatch(relation) or "--" in relation:
        raise ValueError("不能安全传入索引名")
    data = FLAVORS[flavor].describe(client, relation, timeout_s=client.timeout_s)
    names = [str(column.get("name")).upper() for column in data.get("schema") or data.get("columns") or []]
    rows = data.get("datarows") or data.get("rows") or []
    if not rows:
        return {}
    table, column, kind = (names.index(key) for key in ("TABLE_NAME", "COLUMN_NAME", "TYPE_NAME"))
    return {row[column]: row[kind] for row in rows if len(row) > max(table, column, kind)
            and isinstance(row[table], str) and fnmatchcase(row[table], relation)
            and isinstance(row[column], str) and isinstance(row[kind], str)}


def scoped_probe_wire(relation: str, flavor: str, *, sample: bool) -> WireSql | None:
    from ....sources import kinds
    from ....sources.guard import check_sql

    kd = kinds.get("elasticsearch")
    schema = kd.caps.pseudo_schema
    qualified = exp.table_(relation, db=schema, quoted=True).sql(dialect=dialect_of(flavor))
    sql = f"SELECT * FROM {qualified} LIMIT 1" if sample else f"SELECT 1 FROM {qualified} LIMIT 0"
    check = check_sql(sql, traits=kd.sql, connection={"sql_flavor_resolved": flavor},
                      allowed_tables={f"{schema}.{relation}"}, max_rows=1, label=kd.label)
    if not check.ok:
        return None
    try:
        wire = rewrite_for_wire(check.execution_sql or check.sql, schema=schema, flavor=flavor)
    except RewriteError:
        return None
    return wire if wire.relations == (relation,) and (sample or wire.requested_limit == 0) else None


def _select_one(client: EsHttpClient, relation: str, flavor: str) -> Page | None:
    wire = scoped_probe_wire(relation, flavor, sample=True)
    if wire is None:
        return None
    adapter = FLAVORS[flavor]
    page = adapter.start(client, wire, fetch_size=2, timeout_s=client.timeout_s, time_zone="UTC",
                         opaque_id=None, cursor_paging=False)
    if page.cursor is not None:
        try:
            adapter.close(client, page.cursor, sql_index=relation)
        except READ_ERRORS:
            pass
    return page


_SCALAR_TYPES = {bool: "boolean", int: "long", float: "double", str: "keyword"}


def select_fields(client: EsHttpClient, relation: str, flavor: str,
                  visibility: FieldVisibility, source_only: set[str], evidence: list[str]) -> dict[str, str]:
    label = "SQL LIMIT 1"
    count_before = len(evidence)
    page = attempt(lambda: _select_one(client, relation, flavor), label, evidence)
    if page is None:
        if len(evidence) == count_before:
            evidence.append(f"{label}未通过索引范围校验")
        return {}
    row = dict(zip((name for name, _ in page.columns), page.rows[0])) if page.rows else {}
    columns = {
        name: kind or _SCALAR_TYPES.get(type(row.get(name)), "")
        for name, kind in page.columns
    }
    sql_values = {name for name, value in row.items() if value is not None}
    confirmed = visibility.check(columns, source_only=source_only, sql_values=sql_values)
    columns = {name: kind for name, kind in columns.items() if name in confirmed}
    evidence.append(f"{label}返回 {len(page.columns)} 列、{len(page.rows)} 行，证实 {len(columns)} 列可见")
    return columns
