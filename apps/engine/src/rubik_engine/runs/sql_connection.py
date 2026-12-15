"""Identify connection/authentication failures without blocking ordinary SQL repair."""
from __future__ import annotations

import re

from ..hb.database.connectors import error_pattern

# Generic vocabulary plus every connector's network/auth error codes, narrowed here to
# connection/auth errors. A query timeout (including MySQL's lost-connection read timeout)
# keeps sql_review's existing guidance; it does not prove that the database cannot be reached.
_CONNECTION = error_pattern(
    "network",
    generic=False,
    extra=r"connection refused|can'?t connect|cannot connect|could not connect|unable to connect"
    r"|no route to host|(?:network|host) is unreachable|host unreachable"
    r"|name or service not known|nodename nor servname|getaddrinfo|gaierror"
    r"|connection reset|broken pipe|server closed the connection"
    r"|(?:connect|connection) (?:timeout|timed out)"
    r"|authentication failed|access denied for user|password authentication"
    r"|invalid password|login failed"
    r"|无法连接|连接被拒绝|认证失败|身份验证失败|用户名或密码(?:错误|不正确)"
    r"|WinError (?:10060|10061|10065)|errno (?:101|111|113)",
)
_AUTH_CODES = error_pattern("auth", generic=False)
_TRANSIENT = re.compile(
    r"connection reset|broken pipe|server closed the connection|connection aborted|"
    r"(?:connect|connection)(?: operation)? (?:timeout|timed out)|timed out (?:while )?connect|"
    r"WinError\s+100(?:53|54|60)|errno\s+(?:32|103|104|110)|暂时性?连接失败|连接被重置|连接超时",
    re.I,
)
_PERMANENT = re.compile(
    r"connection refused|no route to host|(?:network|host) is unreachable|host unreachable|"
    r"authentication failed|access denied for user|password authentication|invalid password|login failed|"
    r"连接被拒绝|认证失败|身份验证失败|用户名或密码(?:错误|不正确)|"
    r"WinError\s+100(?:61|65)|errno\s+(?:101|111|113)",
    re.I,
)


def connection_failure(error: BaseException | str) -> str | None:
    """Classify driver failures before deciding whether to retry or cache them."""
    current: BaseException | str | None = error
    seen: set[int] = set()
    transient = False
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = str(current)
        if isinstance(current, ConnectionRefusedError) or _PERMANENT.search(text) or (_AUTH_CODES.pattern and _AUTH_CODES.search(text)):
            return "permanent"
        if isinstance(current, ConnectionError) or _TRANSIENT.search(text) or _CONNECTION.search(text):
            transient = True
        current = (current.__cause__ or current.__context__) if isinstance(current, BaseException) else None
    if transient:
        return "transient"
    return None


def is_connection_failure(error: BaseException | str) -> bool:
    return connection_failure(error) is not None
