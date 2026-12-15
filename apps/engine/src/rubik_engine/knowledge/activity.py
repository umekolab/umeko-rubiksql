"""构建过程的「活动登记」：Builder 与 SQL 钩子随时写「现在在做什么」，watchdog 定时读出来做心跳与停滞判定。

只是进程内的一小块共享状态，不落库、不改构建逻辑；线程安全（SQL 钩子在驱动线程里调用）。
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ActivitySnapshot:
    text: str | None
    #: 当前活动持续了多久（秒）
    seconds: float
    #: 最近一次活动变化的墙钟时间（epoch 秒），None 表示从未登记
    changed_at: float | None
    cancelling: bool
    statements: int
    known_wait: bool = False
    #: SQL 钩子交来的原文，仅供诊断与复制，不放进普通活动文字。
    statement_detail: str | None = None


class ActivityTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._text: str | None = None
        self._since = time.monotonic()
        self._changed_at: float | None = None
        self._statements = 0
        self._active_statements = 0
        self._completed_statements = 0
        self._last_sql_ms: int | None = None
        self._statement_detail: str | None = None
        self.cancelling = False
        self._waiting: str | None = None

    def waiting(self, text: str | None) -> None:
        with self._lock:
            if text != self._waiting:
                self._waiting = text
                self._since = time.monotonic()
                self._changed_at = time.time()

    def enter(self, text: str) -> None:
        """登记一个新活动；同样的文本重复登记不刷新时间（否则轮询式登记会让「已 N 秒」永远归零）。"""
        with self._lock:
            if text == self._text:
                return
            self._text = text
            self._since = time.monotonic()
            self._changed_at = time.time()

    def statement(self, summary: str, started: bool = True, elapsed_ms: int | None = None) -> None:
        """SQL 钩子：开始、结束及失败都更新进行中条数。"""
        with self._lock:
            self._statements += int(started)
            self._active_statements = max(0, self._active_statements + (1 if started else -1))
            active = self._active_statements
            self._statement_detail = summary
            if not started:
                self._completed_statements += 1
                self._last_sql_ms = elapsed_ms
            done = self._completed_statements
            if active:
                self._text = (f"已完成 {done} 条查询，" if done else "") + f"{active} 条查询正在执行"
            else:
                self._text = f"已完成 {done} 条查询，正在处理查询结果"
            if self._last_sql_ms is not None:
                self._text += f"；最近一次查询用时 {self._last_sql_ms / 1000:.3f} 秒"
            self._since = time.monotonic()
            self._changed_at = time.time()

    def snapshot(self) -> ActivitySnapshot:
        with self._lock:
            seconds = time.monotonic() - self._since if self._text is not None else 0.0
            return ActivitySnapshot(text=self._waiting or self._text, seconds=seconds, changed_at=self._changed_at, cancelling=self.cancelling, statements=self._statements, known_wait=self._waiting is not None, statement_detail=self._statement_detail)


def format_duration(seconds: float) -> str:
    """心跳与日志里的时长：「45 秒」「4 分 20 秒」「1 小时 03 分」。"""
    total = max(0, int(seconds))
    if total < 60:
        return f"{total} 秒"
    minutes, sec = divmod(total, 60)
    if minutes < 60:
        return f"{minutes} 分 {sec:02d} 秒"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} 小时 {minutes:02d} 分"


def heartbeat_message(phase: str, label: str, snapshot: ActivitySnapshot, elapsed: float) -> str:
    """A heartbeat describes the running stage, rather than restarting the last activity's clock."""
    activity = snapshot.text or ""
    prefix = "（取消中）" if snapshot.cancelling else ""
    final = {"profile": "表和字段说明已整理并校验", "embedding": "检索向量已生成并校验"}.get(phase)
    if not snapshot.known_wait and final and activity.startswith(final):
        body = f"{label}已完成，正在保存构建进度"
    else:
        pattern = {"profile": r"^已整理说明 (\d+)/(\d+)", "embedding": r"^已生成检索向量 (\d+)/(\d+)"}.get(phase)
        match = re.match(pattern, activity) if pattern else None
        if match:
            done, total = match.groups()
            tail = activity[match.end():]
            next_action = "，正在校验说明" if phase == "profile" else "，正在校验并保存检索结果"
            activity = f"已完成 {done}/{total}" + (next_action if done == total else "") + tail
        body = f"仍在{label}" + (f"：{activity}" if activity and activity != label else "")
    return f"{prefix}{body}；本步骤已用 {format_duration(elapsed)}"


def summarize_sql(sql: str, limit: int = 120) -> str:
    """语句摘要：合并空白、截断；脱敏由调用方按 handle.secrets 做。"""
    text = " ".join(str(sql).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
