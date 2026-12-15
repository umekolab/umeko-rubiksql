"""Read-only, same-account policy diagnostics for Elasticsearch partial shards."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..net.errors import ConnectError
from ..net.failover import AllNodesFailed
from .errors import EsError


PARTIAL_SETTING = "search.default_allow_partial_results"
_ORIGIN = {"transient": "临时设置", "persistent": "持久设置", "defaults": "服务端默认"}


def effective_partial_setting(settings: Any) -> tuple[bool, str] | None:
    """Parse explicit effective values, accepting nested and flat settings only."""
    if not isinstance(settings, Mapping):
        return None
    for scope in ("transient", "persistent", "defaults"):
        values = settings.get(scope)
        if not isinstance(values, Mapping):
            continue
        value = values.get(PARTIAL_SETTING)
        if value is None:
            search = values.get("search")
            value = search.get("default_allow_partial_results") if isinstance(search, Mapping) else None
        if value is None:
            continue
        if isinstance(value, bool):
            return value, scope
        if isinstance(value, str) and value.lower() in {"true", "false"}:
            return value.lower() == "true", scope
        # An invalid higher-priority value must not be replaced by a lower one.
        return None
    return None


def partial_settings_message(value: bool | None, scope: str | None = None) -> str:
    if value is False:
        return (f"集群设置 {PARTIAL_SETTING}=false（{_ORIGIN.get(scope, '本次实际读取')}）。"
                "搜索发生分片失败时服务端会报错，RubikSQL 对临时故障自动重试。")
    observed = (f"集群设置 {PARTIAL_SETTING}=true（{_ORIGIN.get(scope, '本次实际读取')}）。"
                if value is True else f"当前账号未能读到 {PARTIAL_SETTING} 的有效值。")
    return (observed + "Elasticsearch 繁忙时可能返回缺少部分分片的结果，RubikSQL 会在接口允许时检查并恢复。"
            f"请管理员核对 GET /_cluster/settings?include_defaults=true，并将 {PARTIAL_SETTING} 设为 false。"
            "读取节点负载计数需要 cluster:monitor/nodes/stats。")


def remember_cluster_settings(client: Any, settings: Any) -> None:
    """Reuse the SQL probe's optional read during the same connection test."""
    client._partial_settings_observed = settings


def inspect_partial_setting(client: Any) -> tuple[bool | None, str]:
    """Read at most once per diagnostic client, preserving refused reads as unknown."""
    from .client import Op

    if hasattr(client, "_partial_settings_observed"):
        settings = client._partial_settings_observed
    else:
        try:
            settings = client.call(Op.CLUSTER_SETTINGS, timeout_s=min(client.timeout_s, 15.0), retry_window_s=0).body
        except (EsError, OSError, ConnectError, AllNodesFailed):
            settings = None
        remember_cluster_settings(client, settings)
    found = effective_partial_setting(settings)
    value, scope = found if found is not None else (None, None)
    return value, partial_settings_message(value, scope)
