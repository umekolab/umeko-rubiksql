"""连接器共用的小件：打开失败的异常、取字段、主机名加方括号、秘密的脱敏取值。

按类型的配置翻译都在 ``connectors/<kind>.py``。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

if TYPE_CHECKING:
    from ...sources.kinds.model import KindDef

__all__ = ["DatabaseOpenError", "bracket_host", "port_of", "secret_values", "text", "truthy"]


class DatabaseOpenError(RuntimeError):
    """打开来源失败。message 已把已知 secret 替换掉，可直接对外。"""


def text(connection: Mapping[str, Any], key: str, *, required: bool) -> str | None:
    value = connection.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise DatabaseOpenError(f"连接参数缺少 {key}")
        return None
    return str(value) if key == "password" else str(value).strip()


def port_of(kd: KindDef, connection: Mapping[str, Any]) -> int:
    """生效端口（填了用填的，否则按注册表的端口规则）；填写不合法时抛 ``DatabaseOpenError``。"""
    from ...sources.kinds import engine as kinds_engine

    value = connection.get("port")
    if value not in (None, ""):
        try:
            port = int(value)
        except (TypeError, ValueError) as exc:
            raise DatabaseOpenError("端口必须是整数") from exc
        if not 1 <= port <= 65535:
            raise DatabaseOpenError("端口必须在 1–65535 之间")
        return port
    port = kinds_engine.port(kd, connection)
    if port is None:
        raise DatabaseOpenError(f"{kd.label} 没有可用的端口")
    return port


def bracket_host(host: str) -> str:
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


def truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def secret_values(kd: KindDef, connection: Mapping[str, Any]) -> tuple[str, ...]:
    """注册表声明为秘密的字段值，外加它们的 URL 编码形式（驱动报错里常带 URL）。"""
    from ...sources.kinds import engine as kinds_engine

    values: list[str] = []
    for value in kinds_engine.secrets(kd, connection):
        values.append(value)
        escaped = quote(value, safe="")
        if escaped != value:
            values.append(escaped)
    return tuple(dict.fromkeys(values))
