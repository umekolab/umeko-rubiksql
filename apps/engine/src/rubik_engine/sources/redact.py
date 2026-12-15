"""对外文本的脱敏：驱动与 HB 的异常可能回显连接串、密码、令牌。"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from urllib.parse import quote

__all__ = ["RedactingFilter", "install_log_redaction", "public_error", "redact"]

_URL_USERINFO = re.compile(r"(?P<scheme>[A-Za-z][A-Za-z0-9+.\-]*://)(?P<userinfo>[^/@\s]+@)")
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b([a-z0-9_\-]*(?:password|passwd|pwd|token|secret|api[_\-]?key|access[_\-]?token|private[_\-]?key))\b"
    r"(\s*[:=]\s*|\s+is\s+)(?:\"[^\"]*\"|'[^']*'|[^\s,;)&}\]]+)"
)
_SECRET_JSON = re.compile(
    r"(?i)((?:\"|')[a-z0-9_\-]*(?:password|passwd|pwd|token|secret|api[_\-]?key|access[_\-]?token|private[_\-]?key)(?:\"|')\s*:\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;)&}\]]+)"
)
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*")
_BASIC = re.compile(r"(?i)\bBasic\s+[A-Za-z0-9+/]+=*")
_SQLALCHEMY_HELP = re.compile(r"\s*\(Background on this error at: https://sqlalche\.me/[^)]*\)")


def redact(text: str, secrets: Iterable[str] = ()) -> str:
    """去掉 URL userinfo、``password=…`` / ``api_key=…`` 赋值、``Bearer …``，以及给定 secret 的原文与 URL 转义形式。"""
    result = str(text).replace("\x00", "")
    known: set[str] = set()
    for value in secrets:
        if isinstance(value, str) and value:
            known.add(value)
            known.add(quote(value, safe=""))
            known.add(quote(value, safe="/"))
    for value in sorted(known, key=len, reverse=True):
        result = result.replace(value, "<redacted>")
    result = _URL_USERINFO.sub(r"\g<scheme><redacted>@", result)
    result = _BEARER.sub("Bearer <redacted>", result)
    result = _BASIC.sub("Basic <redacted>", result)
    result = _SECRET_JSON.sub(r"\1<redacted>", result)
    result = _SECRET_ASSIGNMENT.sub(r"\1\2<redacted>", result)
    return result


def public_error(exc: BaseException, secrets: Iterable[str] = (), *, max_chars: int = 800) -> str:
    """``类名: 脱敏消息``，≤ ``max_chars`` 字符；去掉 SQLAlchemy 的帮助链接尾巴。"""
    message = _SQLALCHEMY_HELP.sub("", str(exc)).strip()
    text = f"{type(exc).__name__}: {redact(message, secrets)}" if message else type(exc).__name__
    if len(text) > max_chars:
        text = text[: max_chars - 1] + "…"
    return text


class RedactingFilter(logging.Filter):
    """日志出口的统一脱敏：每条日志的正文和异常堆栈都先过一遍 ``redact``。

    报给用户的错误已经各自脱敏，但通用日志和第三方库的 traceback（驱动异常里可能带连接串、口令）没有；
    装在处理器上，子 logger 传上来的记录也会经过。脱敏本身出错时原样放行，不能因此丢日志。
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
            cleaned = redact(message)
            if cleaned != message:
                record.msg, record.args = cleaned, None
            if record.exc_info and not record.exc_text:
                record.exc_text = logging.Formatter().formatException(record.exc_info)
            if record.exc_text:
                record.exc_text = redact(record.exc_text)
        except Exception:  # noqa: BLE001
            pass
        return True


def install_log_redaction(logger_names: Iterable[str] = ("", "uvicorn", "uvicorn.error", "uvicorn.access")) -> None:
    """给根 logger 和 uvicorn 自己的 logger 的每个处理器装上 ``RedactingFilter``（重复调用不会装两遍）。"""
    for name in logger_names:
        for handler in logging.getLogger(name).handlers:
            if not any(isinstance(f, RedactingFilter) for f in handler.filters):
                handler.addFilter(RedactingFilter())
