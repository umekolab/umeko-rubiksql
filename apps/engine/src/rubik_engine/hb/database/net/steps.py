"""连接测试的步骤记录：发现 → 解析 → 取票 → 建立连接 → TLS → 安全握手 → 打开会话 → 数据库 → SQL 接口 → 表范围。

与协议无关：Hive、ES 这类自己分步建连的连接器直接记；黑盒驱动由目录服务按错误文本补记。

适配器在每一步 ``with recorder.step(key)``；失败时抛 :class:`StepFailure` 携带步骤键，上层据此给建议。
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

__all__ = ["STEP_LABELS", "STEP_ORDER", "NullRecorder", "StepFailure", "StepRecorder", "mark_warn"]

STEP_ORDER: tuple[str, ...] = ("discover", "resolve", "ticket", "tcp", "tls", "handshake", "session", "database", "sql", "scope")
STEP_LABELS: dict[str, str] = {
    "discover": "查找服务",
    "resolve": "查找服务器地址",
    "tcp": "连接服务器",
    "tls": "建立加密连接",
    "ticket": "获取登录凭证",
    "handshake": "登录",
    "session": "确认服务版本",
    "database": "选择数据库",
    "sql": "检查 SQL 接口",
    "scope": "检查可查询的表",
}


def mark_warn(steps: list[dict[str, Any]], key: str, hint: str) -> None:
    """把已通过的那一步改记告警并附上建议（``finish`` 的输出上就地改）；告警不算失败，测试结论不变。"""
    for step in steps:
        if step["key"] == key and step["status"] == "ok":
            step["status"] = "warn"
            step["hint"] = hint


class StepFailure(RuntimeError):
    """某一步失败；``step`` 是步骤键，``cause`` 是原始异常。"""

    def __init__(self, step: str, cause: BaseException, message: str | None = None):
        super().__init__(message or str(cause))
        self.step = step
        self.cause = cause


@dataclass(slots=True)
class StepRecord:
    key: str
    status: str  # ok | warn（通过但有要提醒的风险）| failed | skipped
    ms: int = 0
    detail: str | None = None

    def as_dict(self) -> dict[str, Any]:
        label = STEP_LABELS.get(self.key, self.key)
        if self.key == "handshake" and self.status == "ok":
            auth = (self.detail or "").split(" · ", 1)[0]
            auth = {"NONE（SASL PLAIN）": "无需登录", "NOSASL": "无需登录", "NOSASL（无身份）": "无需登录", "JWT": "访问令牌"}.get(auth, auth)
            if auth in {"LDAP / 口令", "Kerberos", "无需登录", "访问令牌"}:
                label += f"（{auth}）"
        return {"key": self.key, "label": label, "status": self.status, "ms": self.ms, "detail": self.detail}


@dataclass(slots=True)
class StepRecorder:
    records: list[StepRecord] = field(default_factory=list)
    #: 发现结果（ZooKeeper）：{"nodes": [...], "picked": i}
    discovered: dict[str, Any] | None = None

    @contextmanager
    def step(self, key: str, detail: str | None = None):
        """记录一步：正常结束记 ok；异常记 failed 并抛 :class:`StepFailure`（已是 StepFailure 的原样抛）。"""
        record = StepRecord(key=key, status="ok", detail=detail)
        started = time.perf_counter()
        try:
            yield record
        except StepFailure as failure:
            record.ms = int((time.perf_counter() - started) * 1000)
            if failure.step == key:
                record.status = "failed"
                record.detail = str(failure)
                self._append(record)
            else:
                # 内层把失败归到了别的步骤（如打开会话时断开归到 handshake）：那一步改记失败，本步不记
                self._append(StepRecord(key=failure.step, status="failed", ms=record.ms, detail=str(failure)))
            raise
        except BaseException as exc:
            record.ms = int((time.perf_counter() - started) * 1000)
            record.status = "failed"
            record.detail = _brief(exc)
            self._append(record)
            raise StepFailure(key, exc) from exc
        else:
            record.ms = int((time.perf_counter() - started) * 1000)
            self._append(record)

    def ok(self, key: str, detail: str | None = None, ms: int = 0) -> None:
        self._append(StepRecord(key=key, status="ok", ms=ms, detail=detail))

    def fail(self, key: str, exc: BaseException, ms: int = 0) -> None:
        self._append(StepRecord(key=key, status="failed", ms=ms, detail=_brief(exc)))

    def _append(self, record: StepRecord) -> None:
        # 同一步重复记录（换节点重试）时保留最后一次
        self.records = [r for r in self.records if r.key != record.key] + [record]

    def finish(self, failed_step: str | None, expected: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
        """按固定顺序输出；失败步骤之后没有记录的步骤标 skipped；没有涉及的可选步骤不输出。

        ``expected`` 是该类型会出现的步骤（``KindDef.steps``）；给了才会把失败后的 ``sql`` 标 skipped。
        """
        by_key = {r.key: r for r in self.records}
        out: list[dict[str, Any]] = []
        after_failure = False
        for key in STEP_ORDER:
            record = by_key.get(key)
            if record is not None:
                out.append(record.as_dict())
                if record.status == "failed":
                    after_failure = True
                continue
            skippable = ("session", "database", "scope", "sql") if expected else ("session", "database", "scope")
            if after_failure and key in skippable and (not expected or key in expected):
                out.append(StepRecord(key=key, status="skipped").as_dict())
        return out


class NullRecorder(StepRecorder):
    """问答期不记步骤：同样的 ``with`` 写法，什么都不存。"""

    @contextmanager
    def step(self, key: str, detail: str | None = None):
        record = StepRecord(key=key, status="ok", detail=detail)
        try:
            yield record
        except StepFailure:
            raise
        except BaseException as exc:
            raise StepFailure(key, exc) from exc

    def ok(self, key: str, detail: str | None = None, ms: int = 0) -> None:
        return None

    def fail(self, key: str, exc: BaseException, ms: int = 0) -> None:
        return None


def _brief(exc: BaseException) -> str:
    text = str(exc).strip() or type(exc).__name__
    return " ".join(text.split())[:400]
