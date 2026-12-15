"""来源规格：不可变、可校验、可脱敏摘要。

凭据只在 ``engine.db`` 加密存放；这里的 ``connection`` 是解密后的内存对象，从不落盘、不进日志。
类型知识（键、缺省、组合约束、端口、TLS）全在 ``sources/kinds/``，这里只是数据类与委托。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from . import kinds
from .allowlist import AllowlistError, parse_rules
from .kinds import engine as rules
from .kinds.fields import parse_keytab_principals
from .kinds.model import KindDef, SourceSpecError, TlsVerifyMode

__all__ = ["SourceSpec", "SourceSpecError", "connection_fields", "normalize_allowlist", "parse_keytab_principals"]

connection_fields = kinds.connection_fields


def normalize_allowlist(kind: str | None, lines: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """表范围的保存形态：去首尾空白、去空行，一段写法再按类型的 ``AllowlistStyle.normalize`` 去掉前缀（ES 的 ``es.``）。"""
    kd = kinds.REGISTRY.get(kind or "")
    style = kd.allowlist if kd is not None else None
    out = (style.normalize(str(line)) if style is not None else str(line).strip() for line in lines)
    return tuple(line for line in out if line)


@dataclass(frozen=True, slots=True)
class SourceSpec:
    """一个来源的完整描述：``kind`` + 该类型的 ``connection`` 键（见 ``kinds/<kind>.py``）+ 表范围。"""

    kind: str
    connection: Mapping[str, Any] = field(default_factory=dict)
    allowlist: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # 不论从哪儿建（表单、接口、doctor、已保存的行），规格里都只有保存形态：URL 地址已拆成 host:port 且 TLS 跟着协议，
        # 表范围已去掉一段写法的前缀。规整不了的（协议与 TLS 冲突、类型未知）原样留下，由 validate 报错。
        kd = kinds.REGISTRY.get(self.kind)
        if kd is None:
            return
        if isinstance(self.connection, Mapping):
            try:
                object.__setattr__(self, "connection", rules.normalize(kd, self.connection))
            except SourceSpecError:
                pass
        if isinstance(self.allowlist, tuple) and all(isinstance(item, str) for item in self.allowlist):
            object.__setattr__(self, "allowlist", normalize_allowlist(self.kind, self.allowlist))

    @property
    def kind_def(self) -> KindDef:
        return kinds.get(self.kind)

    # ---- 校验 ----

    def validate(self) -> None:
        kd = self.kind_def
        rules.validate(kd, self.connection)
        if not isinstance(self.allowlist, tuple) or not all(isinstance(item, str) for item in self.allowlist):
            raise SourceSpecError("表范围必须是字符串列表")
        try:
            parsed = parse_rules("\n".join(self.allowlist), kd.allowlist, kd.caps.pseudo_schema)
        except AllowlistError as exc:
            raise SourceSpecError(str(exc)) from None
        if kd.remote and not parsed:
            example = kd.allowlist.example if kd.allowlist else ""
            raise SourceSpecError(f"远端数据源必须填写表范围，每行一条，例如 {example}")

    # ---- 派生 ----

    def port(self) -> int | None:
        return rules.port(self.kind_def, self.connection)

    def tls(self) -> bool:
        """这条连接是否走 TLS（各类型的唯一判定在 ``KindDef.tls_when``）。"""
        return rules.uses_tls(self.kind_def, self.connection)

    def tls_verify(self) -> TlsVerifyMode:
        """证书校验档：full / ca / off；没填为 full。"""
        return rules.tls_verify(self.kind_def, self.connection)

    def auth(self) -> str | None:
        """认证维度的生效值（Trino 没写时按有无口令推断）；没有认证维度的类型为 None。"""
        kd = self.kind_def
        return rules.values(kd, self.connection)["auth"] if kd.get_dimension("auth") else None

    def default_name(self) -> str:
        """未填显示名时的缺省名：数据库名 / 服务名 / schema / 文件名。"""
        return self.kind_def.default_name(self.connection)

    def target(self) -> str:
        """不含凭据的一行摘要，用于列表与日志。"""
        kd = self.kind_def
        return kd.target(rules.values(kd, self.connection), self.port(), self.tls())

    def secrets(self) -> tuple[str, ...]:
        return rules.secrets(self.kind_def, self.connection)
