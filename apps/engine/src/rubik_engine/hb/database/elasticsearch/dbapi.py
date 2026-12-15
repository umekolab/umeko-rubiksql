"""只读 DB-API（PEP 249）：游标只放行 SELECT，是只读三层防线的第二层。

``Cursor.execute(sql, parameters)``：参数由客户端渲染成字面量（``paramstyle = "pyformat"``）→ 剥伪 schema、
nlpcn 去引号（见 ``pseudo_schema``）→ 只读检查（第一个关键字必须是 SELECT；实测 NLPchina 与 OpenDistro
都会执行 ``DELETE``）→ 风味适配器原样发出语义部分。服务端明确返回索引窗口时，可重查并标记部分明细。

一个 DB-API 连接一个 ``requests.Session``（SQLAlchemy 池里每个线程一个连接，Session 不跨线程）。正在进行的请求放在
工作线程里等，``cancel()`` 能立刻让 ``execute`` 返回；服务端停不停得下来见 :meth:`Cursor.cancel`。
"""

from __future__ import annotations

import datetime as dt
from contextvars import copy_context
import json
import math
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

from ..net.errors import ConnectError
from .client import EsTimeout, Op, _existing_statement
from .errors import EsError, classify, is_cursor_invalid, is_permission_denied
from .flavors import NativeScrollCursor, Page
from .pseudo_schema import RewriteError, WireSql, rewrite_for_wire

__all__ = [
    "BINARY", "DATETIME", "NUMBER", "ROWID", "STRING",
    "Connection", "Cursor", "DataError", "DatabaseError", "Error", "IntegrityError", "InterfaceError", "InternalError",
    "NotSupportedError", "OperationalError", "ProgrammingError", "Warning",
    "apilevel", "connect", "paramstyle", "render_parameters", "threadsafety",
]

apilevel = "2.0"
threadsafety = 1
paramstyle = "pyformat"


class Warning(Exception):  # noqa: A001 —— PEP 249 规定的名字
    pass


class Error(Exception):
    pass


class InterfaceError(Error):
    pass


class DatabaseError(Error):
    pass


class DataError(DatabaseError):
    pass


class OperationalError(DatabaseError):
    pass


class IntegrityError(DatabaseError):
    pass


class InternalError(DatabaseError):
    pass


class ProgrammingError(DatabaseError):
    pass


class NotSupportedError(DatabaseError):
    pass


class _Type:
    def __init__(self, *names: str) -> None:
        self.names = frozenset(names)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, str) and other.lower() in self.names

    def __hash__(self) -> int:
        return hash(self.names)


STRING = _Type("keyword", "text", "constant_keyword", "wildcard", "match_only_text", "ip", "version", "string", "varchar")
BINARY = _Type("binary")
NUMBER = _Type("long", "integer", "short", "byte", "double", "float", "half_float", "scaled_float", "unsigned_long")
DATETIME = _Type("date", "datetime", "date_nanos", "timestamp", "time")
ROWID = _Type("_id")

_INTEGER_TYPES = frozenset({"long", "integer", "short", "byte", "unsigned_long"})
_DATE_TYPES = frozenset({"date", "datetime", "date_nanos", "timestamp"})
_TEXTUAL_TYPES = frozenset({"ip", "geo_point", "geo_shape", "shape", "point"})
_LEADING = re.compile(r"^(?:\s+|--[^\n]*\n?|/\*.*?\*/)*", re.S)
_PYFORMAT = re.compile(r"%\((\w+)\)s")
_FORMAT = re.compile(r"%s")
#: 每页取多少（xpack 的 fetch_size、opendistro 打开 cursor 时）
DEFAULT_FETCH = 1000


def connect(*, rubik_ref: str, **_ignored: Any) -> Connection:
    from ..refs import RUNTIMES

    runtime = RUNTIMES.get(str(rubik_ref), lambda: OperationalError("Elasticsearch 运行时已释放"))
    return runtime.connect()


# --------------------------------------------------------------------------- 参数渲染


def _literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ProgrammingError("参数不能是 NaN 或无穷大")
        return repr(value)
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, dt.datetime):
        return "'" + value.isoformat(sep="T") + "'"
    if isinstance(value, (dt.date, dt.time)):
        return "'" + value.isoformat() + "'"
    if isinstance(value, str):
        if "\x00" in value:
            raise ProgrammingError("参数不能含 NUL 字符")
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, (list, tuple, set, frozenset)):
        return ", ".join(_literal(item) for item in value)
    raise ProgrammingError(f"不支持的参数类型：{type(value).__name__}")


def render_parameters(operation: str, parameters: Mapping[str, Any] | Sequence[Any] | None) -> str:
    """``%(name)s`` / ``%s`` 换成字面量；没有参数时原样（字面量里的 ``%`` 不受影响）。"""
    if not parameters:
        return operation
    if isinstance(parameters, Mapping):
        def named(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in parameters:
                raise ProgrammingError(f"缺少参数 {key}")
            return _literal(parameters[key])

        return _PYFORMAT.sub(named, operation)
    values = iter(parameters)

    def positional(_match: re.Match[str]) -> str:
        try:
            return _literal(next(values))
        except StopIteration:
            raise ProgrammingError("参数个数不够") from None

    return _FORMAT.sub(positional, operation)


# --------------------------------------------------------------------------- 结果值


def _zone(name: str) -> dt.tzinfo:
    try:
        return ZoneInfo(name)
    except Exception:  # noqa: BLE001
        match = re.fullmatch(r"([+-])(\d{2}):?(\d{2})", name.strip())
        if match:
            sign = 1 if match.group(1) == "+" else -1
            return dt.timezone(sign * dt.timedelta(hours=int(match.group(2)), minutes=int(match.group(3))))
        return dt.UTC


_CUSTOM_DATE_FORMATS = (
    "%Y/%m/%d %H:%M:%S.%f",
    "%Y/%m/%d %H:%M:%S",
    "%Y/%m/%dT%H:%M:%S.%f",
    "%Y/%m/%dT%H:%M:%S",
    "%Y/%m/%d",
    "%Y%m%d%H%M%S",
    "%Y%m%d",
)


def _datetime(value: Any, zone: dt.tzinfo) -> Any:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return dt.datetime.fromtimestamp(value / 1000, dt.UTC).astimezone(zone)
    if not isinstance(value, str):
        return value
    text = value.strip().replace("Z", "+00:00")
    parsed: dt.datetime | None = None
    try:
        parsed = dt.datetime.fromisoformat(text)
    except ValueError:
        raw = value.strip()
        tz_suffix = ""
        if raw.endswith("Z"):
            raw, tz_suffix = raw[:-1], "+00:00"
        elif len(raw) > 6 and raw[-6] in "+-" and raw[-3] == ":" and raw[-5:-3].isdigit() and raw[-2:].isdigit():
            raw, tz_suffix = raw[:-6], raw[-6:]
        for fmt in _CUSTOM_DATE_FORMATS:
            try:
                parsed = dt.datetime.strptime(raw, fmt)
                if tz_suffix:
                    parsed = parsed.replace(tzinfo=_zone(tz_suffix))
                break
            except ValueError:
                continue
        if parsed is None:
            return value
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.UTC)
    return parsed.astimezone(zone)


def convert_value(value: Any, es_type: str | None, zone: dt.tzinfo) -> Any:
    """datetime 按时区转成带时区的 ``datetime``；ip、geo 转字符串；对象与数组转 JSON；整数列的浮点（7.10 的 COUNT(DISTINCT)）取整。"""
    if value is None:
        return None
    kind = (es_type or "").lower()
    if kind in _DATE_TYPES:
        return _datetime(value, zone)
    if kind in _INTEGER_TYPES and isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if kind in _TEXTUAL_TYPES:
        return str(value)
    return value


# --------------------------------------------------------------------------- 连接与游标


class Connection:
    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        self.client = runtime.client()
        self.closed = False
        #: 取消过一次正在进行的请求：底层会话仍被放弃的工作线程占着，池子应丢弃这个连接
        self.broken = False

    def cursor(self) -> Cursor:
        if self.closed:
            raise InterfaceError("连接已关闭")
        return Cursor(self)

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.client.close()


def _translate(exc: BaseException, flavor: str) -> Error:
    """驱动内部异常 → PEP 249 异常（原异常留在 ``__cause__``，连接器归类时沿链找）。"""
    if isinstance(exc, Error):
        return exc
    if isinstance(exc, EsError):
        summary = exc.diagnostic or f"Elasticsearch 执行 SQL，HTTP {exc.status}。请核对接口、查询和账号权限。"
        if is_cursor_invalid(exc):
            return OperationalError(f"游标已失效。{summary}")
        kind = classify(exc, flavor)
        if getattr(exc, "recovery", None) == "reduce_request":
            return OperationalError(summary + " 服务端要求降低单次请求负载；请根据这个具体原因修改 SQL。"
                                    "可选择更窄的条件或更少的列；只有保持原问题语义时才分段查询或降低 LIMIT，"
                                    "分段汇总时需处理去重、排序和聚合口径，不能把局部结果当成完整结果。")
        if kind == "sql":
            text = summary
            if _text_field_error(exc):
                text += " 该字段是 text 全文字段，服务端不支持直接按它分组、排序或聚合。"
            return ProgrammingError(text)
        if kind == "server":
            return InternalError(summary)
        return OperationalError(summary)
    if isinstance(exc, EsTimeout):
        return OperationalError(getattr(exc, "diagnostic", None) or "Elasticsearch 查询超时。请核对请求超时和服务端负载。")
    if isinstance(exc, RewriteError):
        return ProgrammingError(str(exc))
    if isinstance(exc, (ConnectError, OSError)):
        return OperationalError(getattr(exc, "diagnostic", None) or "连不上 Elasticsearch。请核对地址、网络和 TLS 配置。")
    name = type(exc).__name__
    if name in {"ConnectionError", "SSLError", "ConnectTimeout", "ChunkedEncodingError"}:
        return OperationalError(f"连不上 Elasticsearch：{' '.join(str(exc).split())[:400]}")
    return OperationalError(f"{name}: {exc}")


def _text_field_error(error: EsError) -> bool:
    details = "\n".join((error.reason, error.details or ""))
    return bool(re.search(
        r"text fields are not optimi[sz]ed for operations that require per-document field data|"
        r"fielddata=true on \[[\w.\-]{1,120}\]|fielddata is disabled on \[[\w.\-]{1,120}\]",
        details, re.IGNORECASE,
    ))


class Cursor:
    def __init__(self, connection: Connection) -> None:
        self.connection = connection
        self.arraysize = DEFAULT_FETCH
        self.description: list[tuple[Any, ...]] | None = None
        self.rowcount = -1
        #: 服务端报告或已知插件边界表明结果可能被截断
        self.possibly_truncated = False
        self.truncation_kind: str | None = None
        self.truncation_limit: int | None = None
        self.value_accuracy: dict[str, str] = {}
        self.source_result_notice = ""
        self._sql_shard_notice: str | None = None
        self._source_total: int | None = None
        self._received_rows = 0
        self._result_kind = "rows"
        self._requested_limit: int | None = None
        #: 实际发出的 SQL（排障用）
        self.wire_sql: str | None = None
        self._rows: list[list[Any]] = []
        self._types: list[str | None] = []
        self._cursor: str | None = None
        self._columns: list[tuple[str, str | None]] = []
        self._opaque: str | None = None
        self._sql_index: str | None = None
        self._cancelled = threading.Event()
        self._closed = False
        self._query_deadline: float | None = None
        self._cancel_lock = threading.Lock()
        self._cancel_job = None
        self._zone = _zone(connection.runtime.time_zone)

    # ---- 执行 ----

    @property
    def runtime(self) -> Any:
        return self.connection.runtime

    def _check_open(self) -> None:
        if self._closed or self.connection.closed:
            raise InterfaceError("游标已关闭")

    def set_query_timeout(self, seconds: float) -> None:
        """A short probe must have a server cancellation path before it starts."""
        deadline = time.monotonic() + float(seconds)
        confirm = getattr(self.runtime, "confirm_cancel_capability", None)
        if self.runtime.can_cancel is None and callable(confirm):
            confirm(float(seconds))
        if self.runtime.can_cancel is not True:
            raise NotSupportedError("Elasticsearch source cannot cancel a timed value probe without confirmed task-cancellation capability")
        if time.monotonic() >= deadline:
            raise EsTimeout("Elasticsearch cancellation-capability lookup exhausted the query deadline")
        self._query_deadline = deadline

    def _remaining_timeout(self) -> float:
        remaining = self.runtime.timeout_s
        if self._query_deadline is not None:
            remaining = min(remaining, self._query_deadline - time.monotonic())
        if remaining <= 0:
            raise EsTimeout("Elasticsearch query deadline expired")
        return remaining

    def _prepare(self, sql: str) -> WireSql:
        from ....sources.guard import is_select_like
        from .pseudo_schema import dialect_of

        runtime = self.runtime
        flavor = runtime.flavor_name
        text = str(sql or "").strip().rstrip(";").rstrip()
        if not text:
            raise ProgrammingError("SQL 为空")
        if not is_select_like(text, dialect_of(flavor)):
            raise ProgrammingError("Elasticsearch 适配器只执行单条 SELECT 查询")
        try:
            wire = rewrite_for_wire(text, schema=runtime.kd.caps.pseudo_schema or "es", flavor=flavor)
        except RewriteError as exc:
            raise ProgrammingError(str(exc)) from None
        head = _LEADING.sub("", wire.text, count=1)
        if not re.match(r"(?i)select\b", head):
            raise ProgrammingError("Elasticsearch 适配器只执行 SELECT")
        if wire.from_subquery and not runtime.kd.sql.for_connection(runtime.connection).count_wrap:
            raise NotSupportedError(f"{runtime.flavor.label} 不能正确执行 FROM 里的子查询（含 COUNT(*) FROM (…)），已拒绝发出")
        # Send the validated first request with the submitted LIMIT.
        return wire

    def execute(self, operation: str, parameters: Mapping[str, Any] | Sequence[Any] | None = None) -> Cursor:
        self._check_open()
        self._release_server_cursor()
        self._rows, self._types, self._columns, self.description = [], [], [], None
        self.possibly_truncated = False
        self.truncation_kind = self.truncation_limit = None
        self.value_accuracy = {}
        self.source_result_notice = ""
        self._sql_shard_notice = None
        self._source_total = None
        self._received_rows = 0
        self._cancelled.clear()
        with self._cancel_lock:
            self._cancel_job = None
        sql = render_parameters(operation, parameters)
        wire = self._prepare(sql)
        self._sql_index = wire.relations[0] if wire.relations else None
        self._result_kind = "groups" if wire.group_depth else "rows"
        self._requested_limit = wire.requested_limit
        self.value_accuracy = {p.name: p.value_accuracy for p in wire.projections if p.value_accuracy}
        self.wire_sql = wire.text
        runtime = self.runtime
        self._opaque = runtime.next_opaque_id()
        flavor = runtime.flavor
        deadline = time.monotonic() + self._remaining_timeout()
        cap_reason = "索引结果窗口"

        def start() -> Page:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EsTimeout("Elasticsearch query deadline expired")
            return flavor.start(self.connection.client, wire, fetch_size=max(1, min(self.arraysize, DEFAULT_FETCH)),
                                timeout_s=remaining, time_zone=runtime.time_zone, opaque_id=self._opaque,
                                cursor_paging=runtime.cursor_paging)

        scroll_fallback_reason = None
        try:
            page = self._run(start)
        except Error as exc:
            cause = exc.__cause__
            if isinstance(exc, ProgrammingError) and isinstance(cause, EsError) and _text_field_error(cause):
                raise ProgrammingError(self._text_field_feedback(cause, wire)) from cause
            if (not isinstance(cause, EsError) or is_permission_denied(cause) or cause.status == 401
                    or not flavor.limit_required or self._cancelled.is_set()
                    or deadline <= time.monotonic()):
                raise
            window = cause.result_window if not runtime.cursor_paging else None
            bucket = cause.verified_bucket_limit
            if window is None and bucket is None:
                raise
            scroll_fallback_reason = cause.scroll_fallback_reason
            if bucket is not None:
                cap_reason = "聚合桶数上限（search.max_buckets）"
            wire = rewrite_for_wire(sql, schema=runtime.kd.caps.pseudo_schema or "es", flavor=runtime.flavor_name,
                                    verified_window=window, verified_bucket_limit=bucket)
            if wire.capped_limit is None:
                raise
            self.wire_sql = wire.text
            try:
                page = self._run(start)
            except Error as capped:
                raise type(capped)(f"{capped} 已尝试原 LIMIT {wire.requested_limit} 和服务端窗口 LIMIT {wire.capped_limit}。{cause.diagnostic or ''}") from capped
        self._inspect_multivalue(wire, page)
        self._accept(page, first=True)
        if wire.capped_limit is not None:
            self.possibly_truncated = True
            if self._sql_shard_notice is None:
                self.truncation_kind = self._result_kind
                self.truncation_limit = wire.capped_limit
            self.source_result_notice = (f"Elasticsearch 原 LIMIT {wire.requested_limit} 超出{cap_reason}，"
                                         f"已按 LIMIT {wire.capped_limit} 重新查询。"
                                         "结果尚未确认完整，不能用于完整导出或完整汇总。")
            if self._sql_shard_notice:
                self.source_result_notice += " " + self._sql_shard_notice
            if reason := scroll_fallback_reason or page.truncation_reason:
                self.source_result_notice += " " + reason
        return self

    def _text_field_feedback(self, error: EsError, wire: WireSql) -> str:
        """Explain this failed SQL from same-account metadata without resubmitting it."""
        from .mapping import _merge_mappings

        details = "\n".join((error.reason, error.details or ""))
        match = re.search(r"(?:fielddata=true on|fielddata is disabled on) \[([\w.\-]{1,120})\]",
                          details, re.IGNORECASE)
        grouped = {item.path for item in wire.projections if item.kind == "group" and item.path}
        field = match[1] if match else None
        if field is None and len(grouped) == 1:
            field = next(iter(grouped))
        summary = error.diagnostic or f"Elasticsearch 执行 SQL，HTTP {error.status}。"
        if not field:
            return summary + " 分组涉及 text 全文字段，不能直接分组。请由模型核对映射中实际存在的 keyword 子字段。"
        summary += f" {field} 是 text 全文字段，服务端不支持直接按该字段分组、排序或聚合。"
        unknown = summary + " 当前账号未能读取映射，尚未确认 keyword 子字段。请由模型核对该字段的映射后再提交 SQL。"
        if self._cancelled.is_set() or len(wire.relations) != 1:
            return unknown
        try:
            body = self.connection.client.call(
                Op.MAPPING, index=wire.relations[0], timeout_s=min(self._remaining_timeout(), 5.0),
                max_attempts=1, stage="核对全文字段的分组能力",
            ).body
            if not isinstance(body, Mapping) or not body:
                return unknown
            definitions = [_merge_mappings({name: value})[0].get(field) for name, value in body.items()]
        except Exception:
            return unknown
        if not all(isinstance(item, Mapping) and item.get("kind") == "text" for item in definitions):
            return summary + " 当前索引范围的字段映射不一致，请由模型先核对具体索引和字段类型。"
        children = {item.get("keyword_child") for item in definitions}
        if len(children) == 1 and None not in children:
            child = next(iter(children))
            return (summary + f" 映射中有 {child}（keyword），由模型在保持原问题含义时改用 {child}，"
                    "并重新提交 SQL。")
        if children == {None}:
            return (summary + " 当前映射没有 keyword 子字段，不能按该字段分组。"
                    "请由模型说明这个限制，只有存在等价字段时才改写查询。")
        return (summary + " 部分索引没有同名 keyword 子字段，当前范围不能统一按它分组。"
                "请由模型核对各索引映射，只有能保持原问题含义时才缩小索引范围或使用等价字段。")

    def _inspect_multivalue(self, wire: WireSql, page: Page) -> None:
        """Reuse a one-document _source sample; label only arrays actually seen."""
        if self.runtime.flavor_name != "xpack" or wire.aggregate or len(wire.relations) != 1:
            return
        from .client import SampleRequest, flatten_source

        selected = {p.name: p.path for p in wire.projections if p.kind == "field" and p.path}
        if any(p.kind == "star" for p in wire.projections):
            selected.update({name: name for name, _ in page.columns})
        if not selected:
            return
        self.source_result_notice = ("Elasticsearch SQL uses field_multi_value_leniency: multi-valued fields return only "
                                     "their first value. A one-document source sample cannot establish that other fields are single-valued.")
        relation = wire.relations[0]
        fields = tuple(sorted(set(selected.values())))
        sampled = getattr(self.runtime, "multivalue_samples", None)
        known = getattr(self.runtime, "known_multivalue_fields", None)
        if sampled is None or known is None:
            return
        key = (relation, fields)
        if key not in sampled:
            sampled.add(key)
            try:
                data = self._run(lambda: self.connection.client.sample(
                    relation, SampleRequest(fields=fields, size=1),
                    timeout_s=min(self._remaining_timeout(), 5.0), opaque_id=self._opaque)).body
                for hit in (data.get("hits") or {}).get("hits") or []:
                    source = hit.get("_source") or {}
                    for path in fields:
                        if isinstance(flatten_source(source, path), list):
                            known.setdefault(relation, set()).add(path)
            except Error:
                if self._cancelled.is_set():
                    raise
                # Preserve the successful SQL result and its conditional notice;
                # unavailable sampling must never invent known array fields.
                return
        for name, path in selected.items():
            if path in known.get(relation, set()):
                self.value_accuracy[name] = "first_value_only"

    def executemany(self, operation: str, seq_of_parameters: Any) -> None:
        raise NotSupportedError("Elasticsearch 适配器只读，不支持 executemany")

    def _accept(self, page: Page, *, first: bool) -> None:
        if first:
            self._columns = list(page.columns)
            self._types = [kind for _, kind in self._columns]
            self.description = [(name, kind, None, None, None, None, True) for name, kind in self._columns]
        self._received_rows += len(page.rows)
        if page.total is not None:
            self._source_total = page.total
        self.value_accuracy.update(page.value_accuracy)
        # An intentional LIMIT is complete when satisfied; source boundaries
        # and total-vs-received evidence remain distinct from local previews.
        if page.truncated:
            self.possibly_truncated = True
            self.truncation_kind = page.truncation_kind
            self.truncation_limit = page.truncation_limit
        elif (not page.cursor and self._source_total is not None and self._source_total > self._received_rows
              and (self._requested_limit is None or self._received_rows < self._requested_limit)):
            self.possibly_truncated = True
            self.truncation_kind = self._result_kind
            self.truncation_limit = self._received_rows
        if self.truncation_kind in {"groups", "rows"}:
            unit = "个分组" if self.truncation_kind == "groups" else "行明细"
            self.source_result_notice = (f"Elasticsearch 可能只返回了 {self.truncation_limit} {unit}。"
                                         "结果尚未确认完整，无法用于完整导出或汇总。"
                                         "请根据原问题改写 SQL，使用明确的合理 LIMIT、聚合，或语义等价且边界不重叠的分段查询。")
            if page.truncation_reason:
                self.source_result_notice += " " + page.truncation_reason
        if page.sql_shard_notice:
            self._sql_shard_notice = page.sql_shard_notice
        if self._sql_shard_notice:
            self.possibly_truncated = True
            self.truncation_kind = "shards"
            self.truncation_limit = None
            if self._sql_shard_notice not in self.source_result_notice:
                self.source_result_notice = (self.source_result_notice + " " + self._sql_shard_notice).strip()
        width = len(self._columns)
        for row in page.rows:
            values = list(row)[:width] + [None] * max(0, width - len(row))
            self._rows.append([convert_value(v, self._types[i] if i < len(self._types) else None, self._zone)
                               for i, v in enumerate(values)])
        self._cursor = page.cursor

    def _run(self, call: Callable[[], Page]) -> Page:
        """在工作线程里发请求、本线程等；``cancel()`` 让等待立刻结束。"""
        box: dict[str, Any] = {}
        done = threading.Event()
        flavor = self.runtime.flavor_name

        def work() -> None:
            try:
                box["page"] = call()
            except BaseException as exc:  # noqa: BLE001 —— 交回调用线程
                box["error"] = exc
            finally:
                with self._cancel_lock:
                    abandoned = box.get("page") if self._cancelled.is_set() else None
                    if abandoned is not None and isinstance(abandoned.cursor, NativeScrollCursor):
                        box.pop("page")
                    done.set()
                if abandoned is not None and isinstance(abandoned.cursor, NativeScrollCursor):
                    self._discard_abandoned_scroll(abandoned.cursor)

        # Builder's SQLAlchemy hook owns admission in this caller thread. The
        # es-sql worker must inherit that exact controller ownership instead of
        # demanding a second permit from a thread-local reentrancy guard.
        with _existing_statement(getattr(self.runtime, "build_concurrency", None)):
            context = copy_context()
        worker = threading.Thread(target=lambda: context.run(work), name="es-sql", daemon=True)
        worker.start()
        while not done.wait(0.05) and not self._cancelled.is_set():
            pass
        if self._cancelled.is_set():
            self.connection.broken = True
            with self._cancel_lock:
                abandoned = box.pop("page", None)
            if abandoned is not None and isinstance(abandoned.cursor, NativeScrollCursor):
                self._discard_abandoned_scroll(abandoned.cursor)
            raise OperationalError("Elasticsearch 取消查询，客户端已停止等待。服务端未确认取消时，查询可能继续运行至超时。")
        if "error" in box:
            error = box["error"]
            if isinstance(error, EsTimeout) or (isinstance(error, EsError) and classify(error, flavor) == "timeout"):
                self.cancel(wait=self._query_deadline is not None)
            raise _translate(error, flavor) from error
        return box["page"]

    def _discard_abandoned_scroll(self, cursor: NativeScrollCursor) -> None:
        runtime = self.runtime
        self.connection.client._scroll_states.pop(cursor, None)
        client = None
        try:
            client = runtime.client()
            runtime.flavor.close(client, cursor, sql_index=self._sql_index)
        except (EsError, ConnectError, OSError):
            pass
        finally:
            if client is not None:
                client.close()

    # ---- 取数 ----

    def _fill(self) -> bool:
        """缓冲空了而服务端还有下一页：取一页。返回是否取到了行。"""
        if self._rows or not self._cursor or self._cancelled.is_set():
            return bool(self._rows)
        cursor = self._cursor
        runtime = self.runtime
        try:
            page = self._run(lambda: runtime.flavor.next(self.connection.client, cursor, columns=self._columns,
                                                         timeout_s=self._remaining_timeout(), opaque_id=self._opaque,
                                                         sql_index=self._sql_index))
        except ProgrammingError as exc:
            # 续页时的「SQL 错」其实是游标坏了（9.4 的坏 cursor 回 400 illegal_argument，原因里不提 cursor）
            self._cursor = None
            raise OperationalError(f"游标已失效：{exc}") from exc
        except Error as exc:
            self._cursor = None
            cause = exc.__cause__
            if isinstance(cause, EsTimeout) or getattr(cause, "recovery", None) == "restart_query":
                self.possibly_truncated = True
                self.truncation_kind = self._result_kind
                self.truncation_limit = self._received_rows
                self.source_result_notice = ("SQL 游标续页响应未能确认，当前结果不完整。请从原 SQL 重新执行；"
                                             "不能继续使用失效游标，也不能把新查询与已收到的局部页拼接成完整结果。")
                raise OperationalError(f"{exc} {self.source_result_notice}") from exc
            raise
        self._accept(page, first=False)
        if not page.rows and self._cursor:
            self._release_server_cursor()
        return bool(self._rows)

    def fetchone(self) -> tuple[Any, ...] | None:
        self._check_open()
        if not self._rows and not self._fill():
            return None
        return tuple(self._rows.pop(0))

    def fetchmany(self, size: int | None = None) -> list[tuple[Any, ...]]:
        self._check_open()
        size = self.arraysize if size is None else int(size)
        out: list[tuple[Any, ...]] = []
        while len(out) < size:
            if not self._rows and not self._fill():
                break
            take = min(size - len(out), len(self._rows))
            out.extend(tuple(row) for row in self._rows[:take])
            del self._rows[:take]
        return out

    def fetchall(self) -> list[tuple[Any, ...]]:
        self._check_open()
        out: list[tuple[Any, ...]] = []
        while self._rows or self._fill():
            out.extend(tuple(row) for row in self._rows)
            self._rows = []
        return out

    def __iter__(self):
        while (row := self.fetchone()) is not None:
            yield row

    # ---- 结束 ----

    def _release_server_cursor(self) -> None:
        cursor, self._cursor = self._cursor, None
        if cursor and self.runtime.flavor.has_cursor and not self.connection.closed and not self.connection.broken:
            try:
                self.runtime.flavor.close(self.connection.client, cursor, sql_index=self._sql_index)
            except Exception:  # noqa: BLE001 —— 关不掉的游标服务端会按 page_timeout 回收
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._release_server_cursor()
        self._rows = []
        self._closed = True

    def cancel(self, *, wait: bool = False) -> None:
        """立刻让正在等待的 ``execute`` / ``fetch`` 返回，再尽力停下服务端。

        实测：关掉 HTTP 连接停不了服务端的 SQL（7.10 的 SQL 任务不可取消，9.4 断开后也照样跑完）。能停的是按
        ``X-Opaque-Id`` 找到本次请求的 search 任务逐个 ``_tasks/<id>/_cancel``；X-Pack 下这要集群 ``cancel_task`` 权限
        （探测时由 ``_has_privileges`` 查过，没有就不试），没有权限时服务端会跑完当前查询（最长 request_timeout）。
        """
        self._cancelled.set()
        opaque, cursor = self._opaque, self._cursor
        self._cursor = None
        runtime = self.runtime
        # Ordinary user cancellation remains fire-and-forget. Only a timed probe
        # has a completion-confirmation budget; it must not wait past that budget.
        remaining = max(0.0, self._query_deadline - time.monotonic()) if wait and self._query_deadline is not None else 0.0
        confirmation_deadline = time.monotonic() + remaining if remaining > 0 else None

        def stop_server() -> None:
            client = None
            try:
                client = runtime.client()
                if cursor and runtime.flavor.has_cursor:
                    try:
                        runtime.flavor.close(client, cursor, sql_index=self._sql_index)
                    except Exception:  # noqa: BLE001
                        pass
                if opaque:
                    if runtime.can_cancel is False:
                        raise NotSupportedError("Elasticsearch source has no task cancellation permission")
                    try:
                        cancel_tasks(client, opaque, strict=True, deadline=confirmation_deadline)
                    except EsTimeout:
                        # Confirmation can spend its budget listing tasks. Still
                        # send cancellation asynchronously, without extending the
                        # caller's bounded wait or claiming confirmed completion.
                        if confirmation_deadline is not None:
                            cancel_tasks(client, opaque, strict=True)
                        raise
            except Exception as exc:
                job["error"] = exc
            finally:
                if client is not None:
                    client.close()
                job["done"].set()

        with self._cancel_lock:
            if self._cancel_job is None:
                job = {"done": threading.Event(), "error": None}
                self._cancel_job = job
                threading.Thread(target=stop_server, name="es-cancel", daemon=True).start()
            else:
                job = self._cancel_job
        if wait:
            if not job["done"].wait(remaining):
                raise OperationalError("Elasticsearch task cancellation requested; probe completion-confirmation budget exhausted")
            if job["error"] is not None:
                summary = getattr(job["error"], "diagnostic", None) or "Elasticsearch 未能确认服务端任务已取消。"
                raise OperationalError(f"{summary} 客户端已停止等待，请求最多运行到服务端超时。") from job["error"]

    def setinputsizes(self, sizes: Any) -> None:
        return None

    def setoutputsize(self, size: Any, column: Any = None) -> None:
        return None


def cancel_tasks(client: Any, opaque_id: str, *, strict: bool = False, deadline: float | None = None) -> int:
    """取消带这个 opaque id 的读任务（SQL 任务与它下面的 search 子任务）；返回取消了几个。"""
    def remaining():
        if deadline is None:
            return 10.0
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise EsTimeout("Elasticsearch probe cancellation confirmation deadline expired")
        return seconds

    try:
        body = client.call(Op.TASKS_LIST, timeout_s=remaining()).body or {}
    except EsError:
        if strict:
            raise
        return 0
    tasks: list[Mapping[str, Any]] = []
    raw = body.get("tasks")
    if isinstance(raw, list):
        tasks = [t for t in raw if isinstance(t, Mapping)]
    elif isinstance(raw, Mapping):
        tasks = [t for t in raw.values() if isinstance(t, Mapping)]
    for node in (body.get("nodes") or {}).values():
        if isinstance(node, Mapping):
            tasks.extend(t for t in (node.get("tasks") or {}).values() if isinstance(t, Mapping))
    cancelled = 0
    def already_gone(failure):
        while isinstance(failure, Mapping):
            if failure.get("type") == "resource_not_found_exception" and "task [" in str(failure.get("reason") or ""):
                return True
            failure = failure.get("caused_by")
        return False
    for task in tasks:
        if (task.get("headers") or {}).get("X-Opaque-Id") != opaque_id:
            continue
        if not task.get("cancellable", True):
            if strict:
                raise OperationalError("Elasticsearch source task is not cancellable")
            continue
        task_id = f"{task.get('node')}:{task.get('id')}"
        try:
            operation = Op.TASK_CANCEL_WAIT if deadline is not None else Op.TASK_CANCEL
            try:
                response = client.call(operation, task=task_id, timeout_s=remaining()).body or {}
            except EsError as exc:
                # ES 6.x _cancel does not accept wait_for_completion; cancel asynchronously and poll _tasks briefly.
                if (operation is Op.TASK_CANCEL_WAIT and exc.status == 400
                        and ("wait_for_completion" in f"{exc.reason} {exc.details or ''}".lower()
                             or "unrecognized parameter" in f"{exc.reason} {exc.details or ''}".lower())):
                    response = client.call(Op.TASK_CANCEL, task=task_id, timeout_s=remaining()).body or {}
                    while deadline is not None and time.monotonic() < deadline:
                        time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
                        check_body = client.call(Op.TASKS_LIST, timeout_s=remaining()).body or {}
                        still_running = False
                        for node in (check_body.get("nodes") or {}).values():
                            if isinstance(node, Mapping) and task_id in (node.get("tasks") or {}):
                                still_running = True
                                break
                        raw_check = check_body.get("tasks")
                        if not still_running and isinstance(raw_check, Mapping) and task_id in raw_check:
                            still_running = True
                        if not still_running and isinstance(raw_check, list):
                            still_running = any(isinstance(t, Mapping) and f"{t.get('node')}:{t.get('id')}" == task_id
                                                for t in raw_check)
                        if not still_running:
                            break
                else:
                    raise
            failures = list(response.get("node_failures") or []) + list(response.get("task_failures") or [])
            if failures:
                # Cancelling the parent can finish a child from the same LIST
                # snapshot. A missing child is done, not another cancelled task.
                if all(already_gone(failure) for failure in failures):
                    continue
                if strict:
                    raise OperationalError("Elasticsearch server reported a task cancellation failure")
                continue
            cancelled += 1
        except (EsError, ValueError):
            if strict:
                raise
            continue
    return cancelled
