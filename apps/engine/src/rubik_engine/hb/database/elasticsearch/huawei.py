"""MRS endpoint facts used to select an authentication and read strategy."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

_REALM = re.compile(r"[A-Z][A-Z0-9_-]*(?:\.[A-Z0-9_-]+)*", re.ASCII)
_ES_NODE = re.compile(r"Es(?:Node\d+|Client\d*|Master\d*)@[^\s]{1,255}", re.IGNORECASE)
_UUID = re.compile(r"[A-Za-z0-9_-]{1,64}", re.ASCII)
LOOPBACK_HINT = (
    "MRS 3.5.0-ESL 文档规定：Elasticsearch 部件 8.0.2.1 及之后的版本在安全模式下，"
    "禁止使用回环地址（127.0.0.1 / localhost）访问集群，包括节点本机。"
    "请填写 EsNode 或 EsClient 的真实业务 IP 或主机名及 HTTP 端口 SERVER_PORT。"
    "旧版 FusionInsight HD 6.5.1 的本机访问行为请按该版本配置核对，不能套用到新版本。"
)
MRS_AUTHORIZATION_HINT = (
    "MRS 3.5.0-ESL 新安装的安全模式集群默认使用 Ranger：请在 Ranger 中为具体用户（Select User）"
    "授予请求索引的 read 和 view_index_metadata，勿将 elasticsearch 用户组加入业务索引策略，以免权限放大。"
    "Ranger 模式下 Manager 角色和接口鉴权白名单均不生效。"
    "仅在确认已停用 Ranger、使用用户角色（ACL）模式后，才核对 Manager 角色的 Elasticsearch Scope 索引「读」权限"
    "及接口鉴权白名单 customized.authorize.pattern2implementClassName.mapping。"
    "旧版 FusionInsight HD 6.5.1 请按实际鉴权模式与该版本文档核对。"
)
MRS_MEMORY_HINT = (
    "若为 MRS 3.5.0-ESL，请核对 ALM-43201 堆内存告警（默认重要 85%、紧急 90%）、"
    "实例限流 rate.limiter.enable、rate.limiter.node.max_qps、rate.limiter.client.max_qps，"
    "并结合实际 ES breaker 错误核对 indices.breaker.*。"
    "85%/90% 是告警阈值，不是请求熔断阈值；新文档未说明华为专属 95% 堆内存熔断开关。"
)
MRS_TLS_HINT = (
    "MRS 3.5.0-ESL 服务端支持 TLS 1.2 及以上。如需校验服务端证书，可从完整客户端包提取 "
    "FusionInsight_Cluster_1_Services_ClientConfig/ca.crt，挂载到运行环境并配置 CA 路径。"
    "CA 校验与主机名校验是否通过，仍以上方本次握手结果为准。"
)
MRS_VERSION_HINT = (
    "MRS 3.5.0-ESL 文档基线为 Elasticsearch 7.10.2，默认安装 opendistro_sql，"
    "默认未安装 elasticsearch-sql；文档未给出 SQL 插件小版本。"
    "这不是本次服务端版本检测结果，实际版本以上方响应为准。"
)


def mrs_port(port: int) -> bool:
    # The service range also includes transport and HTTP-disabled master ports.
    return 24100 <= port <= 24149 and port not in {24101, 24148}


def loopback(host: str) -> bool:
    if host.rstrip(".").lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def node_name(body: Mapping[str, Any]) -> str:
    name = body.get("name")
    return name if isinstance(name, str) and _ES_NODE.fullmatch(name) else ""


def cluster_uuid(body: Mapping[str, Any]) -> str:
    identity = body.get("cluster_uuid")
    return identity if isinstance(identity, str) and identity != "_na_" and _UUID.fullmatch(identity) else ""


@dataclass(frozen=True)
class RealmProbe:
    status: int | None
    detail: str
    realm: str | None = None


def discover_realm(session: Any, base_url: str, timeout_s: float) -> RealmProbe:
    """Only accept the small unauthenticated text reply; never follow a redirect."""
    from requests import RequestException
    from urllib3.exceptions import HTTPError
    from urllib3.util import Timeout

    status = None
    try:
        with session.get(base_url + "/elasticsearch/serverrealm", allow_redirects=False, stream=True,
                         timeout=Timeout(total=timeout_s, connect=timeout_s, read=timeout_s)) as response:
            status = response.status_code
            if status != 200:
                return RealmProbe(status, "接口未返回可用的 Realm")
            media = response.headers.get("Content-Type", "").partition(";")[0].strip().lower()
            if media not in {"", "text/plain"}:
                return RealmProbe(status, "响应不是纯文本")
            data = response.raw.read(129, decode_content=True)
            if len(data) > 128:
                return RealmProbe(status, "响应超过 Realm 长度上限")
            realm = data.decode("ascii").strip()
            if not _REALM.fullmatch(realm):
                return RealmProbe(status, "响应不符合 Realm 格式")
            return RealmProbe(status, "已读取 Realm", realm)
    except UnicodeDecodeError:
        return RealmProbe(status, "响应不符合 Realm 格式")
    except (RequestException, HTTPError, OSError):
        return RealmProbe(status, "无法读取 Realm 响应")
