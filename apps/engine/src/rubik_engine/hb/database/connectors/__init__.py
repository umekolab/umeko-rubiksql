"""连接器注册表：kind → :class:`~.base.Connector`。与 ``sources.kinds.REGISTRY`` 按 kind 对键，单测守住两边相同。"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from ..net.errors import GENERIC
from . import clickhouse, elasticsearch, hive, oracle, sql_family, sqlite, trino
from .base import BaseConnector, Connector, FailureKind, OpenContext, Prepared, ProbeResult

__all__ = [
    "CONNECTORS",
    "BaseConnector",
    "Connector",
    "FailureKind",
    "OpenContext",
    "Prepared",
    "ProbeResult",
    "config_for",
    "error_names",
    "error_pattern",
]

CONNECTORS: dict[str, Connector] = {c.kind: c for c in (
    sqlite.CONNECTOR, sql_family.POSTGRESQL, sql_family.MYSQL, oracle.CONNECTOR, clickhouse.CONNECTOR, hive.CONNECTOR, trino.CONNECTOR, elasticsearch.CONNECTOR,
)}


def error_pattern(kind: str, *, extra: str = "", generic: bool = True, connectors: Mapping[str, Connector] | None = None) -> re.Pattern[str]:
    """某一类失败的词表：通用说法（可关）+ 调用方自己的说法 + 全部连接器的驱动错误码。

    失败分类时常常已经不知道是哪种类型（历史行只剩脱敏文本），所以并上所有连接器的错误码。
    """
    parts = [GENERIC[kind]] if generic and kind in GENERIC else []
    if extra:
        parts.append(extra)
    parts += [code for c in (connectors or CONNECTORS).values() if (code := c.error_codes.get(kind))]
    return re.compile("|".join(parts), re.IGNORECASE)


def error_names() -> frozenset[str]:
    """全部连接器声明的驱动异常类名。"""
    return frozenset(name for c in CONNECTORS.values() for name in c.error_names)


def config_for(kind: str, connection: Mapping[str, Any], *, timeout_s: float, sqlite_path: str | None = None,
               ca_file: str | None = None, build: bool = False, source_key: str = "config") -> dict[str, Any]:
    """不建 HB 对象，只看连接器会交给 ``hb.Database`` 的配置（单测与 doctor 排查用）。

    ``ca_file`` 直接给物化好的 CA 路径（省得造一张真 PEM）；运行时登记后立即释放，配置里的 ``rubik_ref`` 只是占位。
    """
    from dataclasses import replace

    from ....sources import kinds
    from ..net.steps import NullRecorder

    kd = kinds.get(kind)
    connector = CONNECTORS[kind]
    ctx = OpenContext(kind=kind, kd=kd, connection=connection, timeout_s=timeout_s, source_key=source_key,
                      steps=NullRecorder(), build=build, sqlite_path=sqlite_path)
    prepared = connector.prepare(ctx)
    try:
        if ca_file is not None and prepared.tls is not None and prepared.tls.enabled:
            prepared.tls = replace(prepared.tls, ca_file=ca_file)
        config = connector.hb_config(ctx, prepared)
        if build:
            connector.tag_build(config)
        return config
    finally:
        connector.release(prepared)
