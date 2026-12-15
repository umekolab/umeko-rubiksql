"""封闭的原生日期范围文档计数；保留原索引/别名、账号和完整结果约束。"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .runtime import EsRuntime

__all__ = ["DateCountRequest", "count_documents_by_date"]

_BOUND = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.(?P<fraction>\d{1,9}))?(?:Z|[+-]\d{2}:\d{2})")
_FIELD = re.compile(r"[^\s/\\?#\"<>|,:*\[\]{}]+")
_ZONE = re.compile(r"[A-Za-z][A-Za-z0-9_.+-]*(?:/[A-Za-z0-9_.+-]+)*")
_OFFSET = re.compile(r"[+-](\d{2}):(\d{2})")
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")


def _bound(value: str) -> tuple[datetime, int]:
    match = _BOUND.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise ValueError("日期边界须为含 Z 或 UTC offset 的 RFC3339 时间（最多九位小数）")
    offset = _OFFSET.search(value[-6:])
    if offset and (int(offset[1]) > 23 or int(offset[2]) > 59):
        raise ValueError("日期边界 UTC offset 不合法")
    try:
        instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return instant.replace(microsecond=0), int((match["fraction"] or "0").ljust(9, "0"))
    except ValueError:
        raise ValueError("日期边界不是有效日期时间") from None


def _time_zone(value: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip() or len(value) > 100:
        raise ValueError("时区须为 IANA 名称或固定 UTC offset")
    match = _OFFSET.fullmatch(value)
    if match:
        if int(match[1]) > 18 or int(match[2]) > 59 or int(match[1]) == 18 and int(match[2]) != 0:
            raise ValueError("时区 UTC offset 不合法")
    elif not _ZONE.fullmatch(value):
        raise ValueError("时区须为 IANA 名称或固定 UTC offset")
    # ES owns its installed IANA rules. Unknown names fail at the same read-only
    # request; do not silently substitute UTC or require Windows tzdata locally.
    return value


@dataclass(frozen=True, slots=True)
class DateCountRequest:
    """Only these scalar arguments can enter the fixed search body; never DSL."""

    timestamp_field: str
    start: str
    end: str
    group_by_day: bool
    time_zone: str
    use_legacy_interval: bool = False

    def body(self) -> dict[str, Any]:
        if (not isinstance(self.timestamp_field, str) or not _FIELD.fullmatch(self.timestamp_field)
                or self.timestamp_field.startswith("_") or self.timestamp_field in (".", "..")):
            raise ValueError("日期字段须为明确的源字段名称")
        if type(self.group_by_day) is not bool:
            raise ValueError("group_by_day 须为布尔值")
        if _bound(self.start) >= _bound(self.end):
            raise ValueError("日期范围须满足 start < end")
        zone = _time_zone(self.time_zone)
        body: dict[str, Any] = {
            "size": 0, "track_total_hits": True,
            "query": {"range": {self.timestamp_field: {"gte": self.start, "lt": self.end,
                                                       "format": "strict_date_optional_time"}}},
        }
        if self.group_by_day:
            interval_key, interval_value = ("interval", "1d") if self.use_legacy_interval else ("calendar_interval", "day")
            body["aggs"] = {"days": {"date_histogram": {
                "field": self.timestamp_field, interval_key: interval_value, "time_zone": zone,
                "format": "yyyy-MM-dd", "min_doc_count": 1,
            }}}
        return body


def _exact_hits_total(hits: Mapping[str, Any]) -> int | None:
    total = hits.get("total")
    if type(total) is int and total >= 0:
        return total
    if isinstance(total, Mapping) and total.get("relation") == "eq" and type(total.get("value")) is int and total["value"] >= 0:
        return total["value"]
    return None


def _server_major_version(runtime: EsRuntime) -> int | None:
    server = getattr(runtime, "server", None) or {}
    connection = getattr(runtime, "connection", None) or {}
    raw = str(server.get("version") or connection.get("server_version") or "").strip()
    head = raw.split(".", 1)[0]
    return int(head) if head.isdigit() else None


def _valid_date_response(data: Mapping[str, Any], *, grouped: bool) -> bool:
    """A success means all shards and exact totals, with no omitted day counts."""
    shards, hits = data.get("_shards"), data.get("hits")
    if (data.get("timed_out") is not False or data.get("terminated_early") is True
            or not isinstance(shards, Mapping) or not isinstance(hits, Mapping)):
        return False
    if (any(type(shards.get(key)) is not int for key in ("total", "successful", "failed"))
            or shards["total"] <= 0 or shards["successful"] != shards["total"] or shards["failed"] != 0):
        return False
    if shards.get("failures"):
        return False
    if "skipped" in shards and (type(shards["skipped"]) is not int or not 0 <= shards["skipped"] <= shards["total"]):
        return False
    total_value = _exact_hits_total(hits)
    if total_value is None:
        return False
    if not grouped:
        return True
    aggs = data.get("aggregations")
    days = aggs.get("days") if isinstance(aggs, Mapping) else None
    buckets = days.get("buckets") if isinstance(days, Mapping) else None
    if not isinstance(buckets, list):
        return False
    observed = 0
    previous_key: int | None = None
    previous_day = ""
    for bucket in buckets:
        if not isinstance(bucket, Mapping):
            return False
        key, day, count = bucket.get("key"), bucket.get("key_as_string"), bucket.get("doc_count")
        if (type(key) is not int or not isinstance(day, str) or not _DAY.fullmatch(day)
                or type(count) is not int or count <= 0 or previous_key is not None and key <= previous_key
                or day <= previous_day):
            return False
        try:
            date.fromisoformat(day)
        except ValueError:
            return False
        observed += count
        previous_key, previous_day = key, day
    # Also fail closed for multi-valued dates spanning different days: summing
    # their bucket counts would not represent one document once in this API.
    return observed == total_value


def count_documents_by_date(
    runtime: EsRuntime, index: str, timestamp_field: str, start: str, end: str, *,
    group_by_day: bool, time_zone: str | None = None,
    check: Callable[[], None] | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Count a half-open RFC3339 range, serializing shards without partial data.

    The caller must restrict ``index`` to its current visible tables. This layer
    accepts a single exact target only and keeps alias filter/routing semantics.
    IANA names follow ES's timezone database; omitted zones use source config.
    """
    from .client import Op
    from .errors import EsError

    major = _server_major_version(runtime)
    use_legacy_interval = major is not None and major < 7
    zone = runtime.time_zone if time_zone is None else time_zone
    request = DateCountRequest(timestamp_field, start, end, group_by_day, zone,
                               use_legacy_interval=use_legacy_interval)
    client = runtime.client()
    try:
        try:
            response = client.call(Op.SEARCH_DATE_COUNTS, index=index, body=request,
                                   opaque_id=runtime.next_opaque_id(), check=check, progress=progress,
                                   request_context={"index": index, "field": timestamp_field})
        except EsError as error:
            if not (group_by_day and not use_legacy_interval and error.status == 400
                    and "calendar_interval" in f"{error.reason} {error.details or ''}".lower()):
                raise
            legacy_request = DateCountRequest(timestamp_field, start, end, group_by_day, zone,
                                              use_legacy_interval=True)
            response = client.call(Op.SEARCH_DATE_COUNTS, index=index, body=legacy_request,
                                   opaque_id=runtime.next_opaque_id(), check=check, progress=progress,
                                   request_context={"index": index, "field": timestamp_field})
        body = response.body
        if group_by_day:
            return [{"day": bucket["key_as_string"], "n": bucket["doc_count"]}
                    for bucket in body["aggregations"]["days"]["buckets"]]
        return [{"n": _exact_hits_total(body["hits"])}]
    finally:
        client.close()
