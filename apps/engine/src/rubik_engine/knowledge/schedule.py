"""自动重建计划：关闭，或「从某天起每隔 N 天的某个时刻」，按服务器本地时区计算时间点。

只负责解析、校验与时间计算；到点后由 JobService 的检查协程复用现有重建入口。
错过的时间点不补跑：一个时间点只在其后的 `GRACE` 内有效，服务停机跨过它就等下一个。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

from ..errors import ValidationError

TIME_RE = re.compile(r"(\d{1,2}):(\d{1,2})")
MAX_EVERY_DAYS = 365
#: 到点后多久之内还算「到点」：检查协程每 30 秒跑一次，15 分钟足以覆盖抖动，又不至于补跑停机前的旧点
GRACE = timedelta(minutes=15)
#: 旧格式（daily / weekly）换算用的锚点：2026-01-05 是周一
_LEGACY_MONDAY = date(2026, 1, 5)


@dataclass(frozen=True)
class Schedule:
    enabled: bool = False
    #: 每隔几天一次；1 = 每天，7 = 每周
    every_days: int = 1
    #: "HH:MM"，本地时间
    time: str = "02:00"
    #: "YYYY-MM-DD"，第一次执行的日期，之后每隔 every_days 天；关闭时可以为空
    start_date: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "every_days": self.every_days,
            "time": self.time,
            "start_date": self.start_date,
        }


def _parse_time(value: Any) -> str:
    matched = TIME_RE.fullmatch(str(value or "02:00").strip())
    if matched is None or int(matched[1]) > 23 or int(matched[2]) > 59:
        raise ValidationError("时间须为 HH:MM 格式，例如 02:00")
    return f"{int(matched[1]):02d}:{int(matched[2]):02d}"


def _parse_date(value: Any) -> str:
    try:
        return date.fromisoformat(str(value).strip()).isoformat()
    except ValueError as exc:
        raise ValidationError("首次执行日期须为 YYYY-MM-DD 格式") from exc


def _from_legacy(raw: dict[str, Any]) -> dict[str, Any]:
    """老记录 off / daily / weekly(weekday) → 新格式；每天 = 每隔 1 天，每周 = 从对应星期起每隔 7 天。"""
    mode = str(raw.get("mode") or "off")
    if mode not in ("off", "daily", "weekly"):
        raise ValidationError("自动重建方式只能是 off / daily / weekly")
    weekday = raw.get("weekday", 1)
    if type(weekday) is not int or not 1 <= weekday <= 7:
        raise ValidationError("星期须为 1（周一）到 7（周日）之间的整数")
    start = _LEGACY_MONDAY + timedelta(days=weekday - 1 if mode == "weekly" else 0)
    return {
        "enabled": mode != "off",
        "every_days": 7 if mode == "weekly" else 1,
        "time": raw.get("time"),
        "start_date": start.isoformat() if mode != "off" else None,
    }


def parse_schedule(raw: dict[str, Any] | None, *, today: date | None = None) -> Schedule:
    """请求体 / 落库 JSON → Schedule；不合法直接拒绝，不静默修正。开启但没给首次日期时默认今天。"""
    if not raw:
        return Schedule()
    if "enabled" not in raw and "mode" in raw:
        raw = _from_legacy(raw)
    enabled = raw.get("enabled", False)
    if type(enabled) is not bool:
        raise ValidationError("enabled 须为布尔值")
    every_days = raw.get("every_days", 1)
    if type(every_days) is not int or not 1 <= every_days <= MAX_EVERY_DAYS:
        raise ValidationError(f"间隔天数须为 1 到 {MAX_EVERY_DAYS} 之间的整数")
    start = raw.get("start_date")
    if start in (None, ""):
        start_date = (today or local_now().date()).isoformat() if enabled else None
    else:
        start_date = _parse_date(start)
    return Schedule(enabled=enabled, every_days=every_days, time=_parse_time(raw.get("time")), start_date=start_date)


def local_now() -> datetime:
    """带时区的本地当前时间；计划里的「几点」都按这个时区解释。"""
    return datetime.now().astimezone()


def _anchor(schedule: Schedule, now: datetime) -> datetime | None:
    """第一个计划时间点（首次日期 + 时间），用 `now` 的时区。"""
    if not schedule.enabled or not schedule.start_date:
        return None
    hour, minute = (int(x) for x in schedule.time.split(":"))
    return datetime.combine(date.fromisoformat(schedule.start_date), datetime.min.time(), tzinfo=now.tzinfo).replace(
        hour=hour, minute=minute
    )


def previous_slot(schedule: Schedule, now: datetime) -> datetime | None:
    """`now` 之前（含）最近的一个计划时间点；关闭或还没到首次日期时为 None。"""
    anchor = _anchor(schedule, now)
    if anchor is None or anchor > now:
        return None
    step = timedelta(days=schedule.every_days)
    return anchor + step * ((now - anchor) // step)


def next_slot(schedule: Schedule, now: datetime) -> datetime | None:
    """`now` 之后的第一个计划时间点；关闭时为 None。"""
    anchor = _anchor(schedule, now)
    if anchor is None:
        return None
    if anchor > now:
        return anchor
    last = previous_slot(schedule, now)
    assert last is not None
    return last + timedelta(days=schedule.every_days)


def due_slot(schedule: Schedule, now: datetime) -> datetime | None:
    """此刻应当触发的时间点：最近一个点落在 `GRACE` 内才算，否则 None。调用方自己去重（同一点只触发一次）。"""
    last = previous_slot(schedule, now)
    if last is None or now - last > GRACE:
        return None
    return last


def schedule_view(schedule: Schedule, note: dict[str, Any] | None, now: datetime | None = None) -> dict[str, Any]:
    """给接口用的投影：配置 + 下次时间 + 最近一次自动触发的结果。"""
    now = now or local_now()
    upcoming = next_slot(schedule, now)
    return {
        **schedule.to_dict(),
        "next_run_at": upcoming.isoformat(timespec="seconds") if upcoming else None,
        "last": note or None,
    }
