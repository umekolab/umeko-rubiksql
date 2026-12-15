"""Bounded diagnostics for unexpected failures without copying exception payloads.

Credential redaction alone cannot recognize arbitrary database rows. Only known
Python diagnostic grammars may contribute symbols to a response; free-form
messages, source excerpts and exception notes never cross this boundary.
"""
from __future__ import annotations

import errno
import logging
import re
import traceback
from urllib.error import URLError
from uuid import uuid4

import httpx

from .errors import EngineError
from .hb.chat_wire import ChatRequestError
from .hb.embedding_wire import EmbeddingRequestError
from .sources.redact import redact

_SYMBOL = r"[A-Za-z_][A-Za-z0-9_.]{0,79}"
_DIAGNOSTICS = (
    (rf"'({_SYMBOL})' object has no attribute '({_SYMBOL})'", "{0} 对象缺少属性 {1}"),
    (rf"module '({_SYMBOL})' has no attribute '({_SYMBOL})'", "模块 {0} 缺少属性 {1}"),
    (rf"name '({_SYMBOL})' is not defined", "名称 {0} 未定义"),
    (rf"No module named '({_SYMBOL})'", "找不到模块 {0}"),
    (rf"cannot import name '({_SYMBOL})' from '({_SYMBOL})'(?: \(.*\))?", "无法从模块 {1} 导入 {0}"),
    (rf"({_SYMBOL})\(\) got an unexpected keyword argument '({_SYMBOL})'", "{0} 收到不支持的关键字参数 {1}"),
    (rf"'({_SYMBOL})' object is not (callable|iterable|subscriptable)", "{0} 对象不支持操作：{1}"),
    (rf"Argument '({_SYMBOL})' has incorrect type \(expected ({_SYMBOL}), got ({_SYMBOL})\)",
     "参数 {0} 类型不匹配：需要 {1}，实际为 {2}"),
)
_SECRET_SYMBOL = re.compile(r"password|passwd|token|secret|api_?key|access_?key|private_?key", re.I)


def safe_exception_reason(exc: BaseException) -> str:
    """Retain structural Python diagnostics, never arbitrary values or row text."""
    if isinstance(exc, (ChatRequestError, EmbeddingRequestError)):
        # These provider exceptions explicitly store the HTTP status separately
        # from their free-form message and response body. Never read the latter.
        status = exc.status_code
        if type(status) is int and 100 <= status <= 599:
            return f"模型服务返回 HTTP {status}"
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return "操作超时"
    if isinstance(exc, (ConnectionError, httpx.NetworkError)):
        return "网络连接失败"
    if isinstance(exc, URLError):
        return "网络请求失败"
    if isinstance(exc, OSError):
        code = errno.errorcode.get(exc.errno) if type(exc.errno) is int else None
        if isinstance(exc, FileNotFoundError) or code == "ENOENT":
            reason = "文件或目录不存在"
        elif isinstance(exc, PermissionError) or code in {"EACCES", "EPERM"}:
            reason = "文件或系统权限不足"
        else:
            reason = {"ENOSPC": "存储空间不足", "EMFILE": "打开的文件过多",
                      "ENFILE": "系统打开的文件过多", "ENOTDIR": "目标不是目录",
                      "EISDIR": "目标是目录", "ETIMEDOUT": "操作超时",
                      "ECONNREFUSED": "连接被拒绝", "ECONNRESET": "连接已重置",
                      "ENETUNREACH": "网络不可达", "EHOSTUNREACH": "主机不可达"}.get(code, "系统操作失败")
        return f"{reason}（{code}）" if code else reason
    try:
        message = redact(str(exc)).strip()
    except Exception:
        message = ""
    for pattern, template in _DIAGNOSTICS:
        match = re.fullmatch(pattern, message)
        if match:
            symbols = ["<redacted>" if _SECRET_SYMBOL.search(part) else part for part in match.groups()]
            return template.format(*symbols)[:240]
    for kind, reason in (
        (MemoryError, "内存不足"), (RecursionError, "递归深度超出限制"),
        (ZeroDivisionError, "除数为零"), (KeyError, "缺少所需的映射键（键值已脱敏）"),
        (IndexError, "索引超出范围"), (AttributeError, "对象缺少所需属性（异常内容已脱敏）"),
        (TypeError, "操作或参数类型不匹配（异常内容已脱敏）"),
        (ValueError, "操作接收到无效值（值已脱敏）"),
    ):
        if isinstance(exc, kind):
            return reason
    return "内部操作失败（异常内容已脱敏）"


def safe_exception_traceback(exc: BaseException) -> str:
    """Keep every frame and cause/context, without locals, source values or notes.

The normal log redactor still runs at the existing logging handlers. Formatting
before logging also avoids retaining a raw ``exc_info`` payload in log records.
"""
    trace = traceback.TracebackException.from_exception(exc, capture_locals=False, lookup_lines=False)

    def clean(current, original):
        current._str = safe_exception_reason(original)
        current.stack = traceback.StackSummary.from_list([
            traceback.FrameSummary(frame.filename, frame.lineno, frame.name, lookup_line=False, line="")
            for frame in current.stack
        ])
        if getattr(current, "__notes__", None):
            current.__notes__ = ["<redacted>"]
        for name in ("__cause__", "__context__"):
            child, cause = getattr(current, name, None), getattr(original, name, None)
            if child is not None and cause is not None:
                clean(child, cause)
        for child, cause in zip(getattr(current, "exceptions", None) or (), getattr(original, "exceptions", ())):
            clean(child, cause)

    clean(trace, exc)
    return redact("".join(trace.format()))


def unexpected_engine_error(exc: Exception, operation: str) -> EngineError:
    """Correlate a public error number with the existing sanitized full trace."""
    error_id = uuid4().hex
    reason = safe_exception_reason(exc)
    logging.getLogger("rubik_engine").error(
        "未预期的引擎异常 error_id=%s operation=%s\n%s",
        error_id, operation, safe_exception_traceback(exc),
    )
    return EngineError(
        f"服务发生内部错误，请联系管理员并提供错误编号：{error_id}",
        code="internal_error",
        detail={"error_id": error_id, "operation": operation,
                "exception_type": type(exc).__name__, "reason": reason},
    )
