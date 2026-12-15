"""连接流程里可对外的失败（message 已是中文且不含凭据），与失败归类的公共词表。

归类分两层：这里只放与驱动无关的说法（英文与中文的通用措辞）；驱动自己的错误码（``ORA-01017``、``28P01``…）
与异常类名由各连接器的 ``error_codes`` / ``error_names`` 声明，``connectors.error_pattern`` 把两层合起来。
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Literal

__all__ = [
    "FAILURE_KINDS",
    "GENERIC",
    "AuthRejected",
    "AuthRequired",
    "ConnectError",
    "EndpointMissing",
    "FailureKind",
    "PermissionDenied",
]

#: 一次失败归到哪一类。``database`` 是「库 / schema 不存在或看不到」（产品失败码里的一类）。
FailureKind = Literal["network", "tls", "auth", "permission", "database", "endpoint", "sql", "timeout", "busy", "server", "unknown"]
FAILURE_KINDS: tuple[str, ...] = ("network", "tls", "auth", "permission", "database", "endpoint", "sql", "timeout", "busy", "server", "unknown")

#: 与驱动无关的通用说法（正则片段，大小写不敏感）。各消费方在此之上加自己的说法，再并上连接器的错误码。
GENERIC: dict[str, str] = {
    "timeout": r"timed? ?out|timeout|超时",
    "auth": r"authentication failed|access denied for user|password authentication|invalid password|login failed|认证失败",
    "permission": r"permission denied|access denied|denied to user|not authorized|insufficient privilege|权限",
    "database": r"unknown (?:database|schema)|(?:database|schema|catalog) [^\n]+ (?:does not exist|not exist)|no such database|(?:数据库|Schema)\s*[^\n，,；;]*不存在",
    "tls": r"\b(?:ssl|tls)(?:\s+(?:error|handshake|connection|alert|protocol)|:)|\bcertificate\b|证书",
    "network": r"connection refused|can'?t connect|could not connect|unable to connect|no route to host|network is unreachable"
               r"|name or service not known|nodename nor servname|gaierror|getaddrinfo|connection reset|broken pipe"
               r"|server closed the connection|无法连接|连接被拒绝",
}


class ConnectError(RuntimeError):
    """某一步连接失败；由 StepRecorder 归到具体步骤。"""


class AuthRejected(ConnectError):
    """服务端拒绝了身份（401、SASL 失败、口令错）。"""


class AuthRequired(AuthRejected):
    """ES 无认证请求收到 401；只保留服务端公布的认证方案名称。"""

    def __init__(self, message: str, accepted_methods: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.accepted_methods = accepted_methods


class PermissionDenied(ConnectError):
    """身份通过但没有权限（403、缺少读权限）。"""


class EndpointMissing(ConnectError):
    """服务端没有这个接口（SQL 插件没装、HTTP 路径不对）。"""


def driver_errors(exc: BaseException) -> Iterator[BaseException]:
    """Follow DBAPI wrappers as well as explicitly chained causes."""
    pending = [exc]
    seen = set()
    while pending:
        error = pending.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        yield error
        pending.extend(next_error for next_error in (
            error.__cause__ or error.__context__, getattr(error, "cause", None), getattr(error, "orig", None),
        ) if isinstance(next_error, BaseException))


def without_driver_labels(message: str) -> str:
    """Ignore exception prefixes such as SQLAlchemy's '(package.module.Error)' in matching."""
    return re.sub(r"\([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\)\s*|\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\s*:\s*", "", message)


def driver_error_kind(exc: BaseException) -> FailureKind | None:
    """Use a driver's structured code before considering its message."""
    for error in driver_errors(exc):
        if isinstance(error, AuthRejected):
            return "auth"
        if isinstance(error, PermissionDenied):
            return "permission"
        if isinstance(error, EndpointMissing):
            return "endpoint"
        if getattr(error, "sqlite_errorname", None) == "SQLITE_INTERRUPT":
            return "timeout"
        module = type(error).__module__.split(".", 1)[0]
        if module == "clickhouse_connect":
            code = getattr(error, "code", None)
            if code is None:
                # Older clickhouse-connect serializes the server code in the DBAPI message.
                match = re.search(r"\bCode:\s*(\d+)\b", str(error))
                code = int(match[1]) if match else None
            kind = {497: "permission", 516: "auth", 194: "auth", 159: "timeout", 81: "database"}.get(code)
            if kind:
                return kind
        sqlstate = getattr(error, "sqlstate", None) or getattr(error, "pgcode", None)
        kind = {"42501": "permission", "28P01": "auth", "3D000": "database", "57014": "timeout"}.get(sqlstate)
        if kind:
            return kind
        if module in {"pymysql", "MySQLdb", "mysql"}:
            code = getattr(error, "errno", None) or (error.args[0] if error.args else None)
            kind = {1044: "permission", 1045: "auth", 1049: "database", 1142: "permission",
                    1143: "permission", 1227: "permission", 3024: "timeout"}.get(code)
            if kind:
                return kind
    return None
