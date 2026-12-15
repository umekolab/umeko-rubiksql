"""数据源类型注册表：一种类型的知识只在 ``kinds/<kind>.py`` 的一个 ``KindDef`` 里成文。

其余代码问注册表「这个类型能不能 X」，不问「它是不是 Y」。本包是叶子模块，不 import ``hb/``。
web 的表单结构由 ``export.export_schema()`` 生成的 ``web/src/lib/source-kinds/schema.json`` 提供（``task kinds:sync``）。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from . import clickhouse, elasticsearch, hive, mysql, oracle, postgresql, sqlite, trino
from .engine import values
from .model import KindDef, SourceSpecError

__all__ = ["REGISTRY", "KindDef", "SourceSpecError", "all_kinds", "connection_fields", "get", "local_file", "names_case_sensitive", "uses_kerberos"]

#: 顺序即 web 画廊与 CLI 的展示顺序
REGISTRY: dict[str, KindDef] = {kd.kind: kd for kd in (
    sqlite.KIND, postgresql.KIND, mysql.KIND, oracle.KIND, clickhouse.KIND, hive.KIND, trino.KIND, elasticsearch.KIND,
)}


def get(kind: str) -> KindDef:
    kd = REGISTRY.get(kind)
    if kd is None:
        raise SourceSpecError(f"不支持的数据源类型：{kind!r}，可选 {', '.join(REGISTRY)}")
    return kd


def all_kinds() -> tuple[str, ...]:
    return tuple(REGISTRY)


def connection_fields(kind: str) -> set[str]:
    """该类型接受的全部连接键；未知类型为空集。返回独立集合供编辑契约使用。"""
    kd = REGISTRY.get(kind)
    return set(kd.keys()) if kd else set()


def local_file(kind: str | None) -> bool:
    """本地文件库（``KindDef.remote`` 为假：SQLite）；未知类型为假。取代散落各处的 ``kind == "sqlite"``。"""
    kd = REGISTRY.get(kind or "")
    return kd is not None and not kd.remote


def names_case_sensitive(kind: str | None, meta=None) -> bool:
    """Physical catalog names; unknown server rules never widen permissions."""
    from ..identifier_case import case_sensitive
    return case_sensitive(kind, meta=meta) if kind in REGISTRY else False


def uses_kerberos(kind: str, conn: Mapping[str, Any]) -> bool:
    """这条连接用不用 Kerberos（登记票据、受管 krb5.conf 的唯一判定）。"""
    kd = REGISTRY.get(kind)
    if kd is None or not kd.kerberos_when:
        return False
    current = values(kd, conn)
    return any(when.holds(current) for when in kd.kerberos_when)
