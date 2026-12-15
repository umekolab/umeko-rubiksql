"""Public query-step summaries never copy model-facing provider diagnostics."""
from __future__ import annotations

from .sql_connection import is_connection_failure
from .sql_review import looks_like_timeout


def query_error_summary(error: object) -> str:
    """Classify known failure meanings and render only fixed public wording.

    SQL tool results retain their redacted database diagnosis for model repair.
    The summary is a separate customer-facing channel, so unknown diagnostics
    use a conservative fallback rather than displaying arbitrary driver text.
    """
    text = str(error).lower()
    if "cannot cancel a timed value probe without confirmed task-cancellation capability" in text:
        return "数据源尚未确认能取消超时查询，无法执行这次限时查询；请联系管理员检查任务取消支持和权限"
    if looks_like_timeout(text):
        return "查询超时，请缩小查询范围后重试；仍失败请检查数据库是否繁忙"
    if "lost connection to mysql server during query" in text:
        # Error 2013 alone does not establish a network fault or a timeout.
        return "查询期间与数据库的连接中断，请检查数据库是否可用后重试"
    if is_connection_failure(text):
        return "无法连接数据库，请检查数据源连接和访问权限后重试"
    if any(marker in text for marker in ("notsupportederror", "not supported", "unsupported", "不支持")):
        return "数据源不支持这次查询的操作或写法，请调整查询后重试"
    return "查询未能完成，请检查查询写法和数据源状态后重试；仍失败请联系管理员"
