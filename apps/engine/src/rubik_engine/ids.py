"""标识符生成。HeavenBase 的 workspace id 只允许小写字母、数字、-、_，且以字母开头，
所以所有可能拼进 workspace id 的 id（数据源）都用小写字母表。"""

from __future__ import annotations

import secrets

_LOWER = "abcdefghijklmnopqrstuvwxyz0123456789"
_NANO = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"


def new_id(size: int = 21) -> str:
    """通用 id：nanoid 风格。"""
    return "".join(secrets.choice(_NANO) for _ in range(size))


def new_lower_id(prefix: str, size: int = 12) -> str:
    """HB 安全的 id：`<prefix><size 位小写字母数字>`，prefix 必须以字母开头。"""
    return prefix + "".join(secrets.choice(_LOWER) for _ in range(size))
