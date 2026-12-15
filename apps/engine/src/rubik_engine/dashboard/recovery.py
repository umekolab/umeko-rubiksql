"""Bounded fresh-run recovery using only the preceding block's observed failure."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from random import uniform

from ..hb.chat_wire import ChatConnectionError
from ..knowledge.profile_requests import retry_delay
from .models import DashboardBlock

MAX_ATTEMPTS = 3
BLOCK_BUDGET_CODE = "dashboard_block_budget_exhausted"
BLOCK_RESUME_DELAY_S = 30.0
_STOP_CODES = frozenset({
    "cancelled", "canceled", "cancelled_by_user", "user_cancelled",
    "clarification_required", "ticket_budget_exhausted", "daily_budget_exhausted",
    BLOCK_BUDGET_CODE,
})

def model_budget_stop(error):
    body = getattr(error, "body", None)
    response = getattr(error, "response", None)
    if response is not None and body is None:
        try:
            body = response.json()
        except (TypeError, ValueError):
            pass
    detail = body.get("error", body) if isinstance(body, dict) else None
    code = detail.get("code") if isinstance(detail, dict) else None
    return code if code in {"ticket_budget_exhausted", "daily_budget_exhausted"} else None


def retry_backoff(attempt):
    return min(30.0, 2.0 ** min(attempt - 1, 5))


def model_retry_delay(error, attempt):
    if model_budget_stop(error):
        return None
    if getattr(error, "fallback_retry", False):
        return error.delay_s
    delay = retry_delay(error, min(attempt, 6))
    if delay is None and not isinstance(error, ChatConnectionError):
        return None
    # Positive jitter preserves Retry-After as the earliest permitted start.
    delay = retry_backoff(attempt) if delay is None else delay
    return delay + uniform(0, min(.5, delay * .25))


async def wait_for_model_recovery(error, attempt, *, budget=None):
    delay = model_retry_delay(error, attempt)
    if delay is None:
        return False
    if budget is None:
        await asyncio.sleep(delay)
    else:
        await budget.sleep(delay)
    return True


class BlockModelBudget:
    """One active block window and one explicitly deferred continuation."""

    def __init__(self, seconds, cool_down=None):
        self.seconds = seconds
        self.clock = asyncio.get_running_loop().time
        self.deadline = self.clock() + seconds
        self.cool_down = cool_down or asyncio.sleep
        self.resumed = False

    def expired(self):
        return self.clock() >= self.deadline

    def request(self):
        return asyncio.timeout_at(self.deadline)

    async def retry(self, delay, step_budget):
        async with self.request():
            await step_budget.sleep(delay)

    async def resume(self):
        self.resumed = True
        await self.cool_down(BLOCK_RESUME_DELAY_S)
        self.deadline = self.clock() + self.seconds

    @staticmethod
    def failure():
        return {"code": BLOCK_BUDGET_CODE, "message": "本区块已用完生成时间，已停止等待模型。"}


def _timeout_count(facts: dict) -> int:
    count = facts.get("sql_timeout_count")
    return count if isinstance(count, int) and not isinstance(count, bool) and count > 0 else 0


def failure_summary(block: DashboardBlock, facts: dict) -> str:
    """Retain actual feedback verbatim; never infer a business or SQL diagnosis."""
    lines = ["同一区块上一轮运行的实际失败记录：", f"运行 ID：{block.run_id or facts.get('run_id') or '未提供'}",
             f"错误代码：{block.error_code or '未提供'}", f"失败信息：{block.error or '未提供'}"]
    validation = facts.get("validation_message")
    if isinstance(validation, str) and validation:
        lines.append("最后一次提交校验信息：" + validation)
    count = _timeout_count(facts)
    if count:
        lines.append(f"该轮实际 SQL 查询超时次数：{count}")
    return "\n".join(lines)


def retry_label(block: DashboardBlock, facts: dict, attempt: int) -> str:
    code = block.error_code or ""
    reason = block.error or ""
    if (_timeout_count(facts) or code in {"sql_timeout", "query_timeout"}
            or "查询超时" in reason or "查询已执行" in reason):
        action = "换一种查询方式重新生成"
    elif facts.get("validation_message") or code.startswith("dashboard_invalid"):
        action = "根据校验结果重新生成"
    elif (code in {"model_error", "no_submission", "max_steps", "invalid_function_call", "output_truncated", "incomplete_output"}
          or code == "timeout" and "模型" in reason):
        action = "重新请求模型生成"
    elif "sql" in code or "query" in code or "tool" in code or "python" in code:
        action = "重新读取数据并生成"
    else:
        action = "正在重新生成"
    return f"{action}（第 {attempt} 轮）"


async def recover_block(
    request: dict,
    run: Callable[[dict], Awaitable[DashboardBlock]],
    *,
    retry: Callable[[int, str], None],
) -> DashboardBlock:
    """Run the same caller-owned plan at most three times with fresh request state.

    The injected run owns creating and closing each runtime. Cancellation is not
    caught. Explicit budget stops are supplied by the runtime's actual error
    path, rather than guessed from a public model-error message.
    """
    summary = None
    label = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        current = {key: value for key, value in request.items()
                   if key not in {"_recovery_facts", "_recovery_summary", "_recovery_label", "_recovery_attempt"}}
        facts = current["_recovery_facts"] = {}
        current["_recovery_attempt"] = attempt
        if summary is not None:
            current["_recovery_summary"] = summary
            current["_recovery_label"] = label
            retry(attempt, label)
        result = await run(current)
        if (result.status != "error" or attempt == MAX_ATTEMPTS
                or result.error_code in _STOP_CODES or facts.get("stop_code") in _STOP_CODES):
            return result
        summary = failure_summary(result, facts)
        label = retry_label(result, facts, attempt + 1)
    raise AssertionError("bounded recovery did not return")
