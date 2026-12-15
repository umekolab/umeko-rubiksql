"""接入连接测试的步骤建议，以及把能归类的驱动错误翻成一句管理员看得懂的话。"""

from __future__ import annotations

import re

from ..hb.database.connectors import error_pattern
from .kinds import REGISTRY

__all__ = ["explain_failure", "step_hint"]

_TIMEOUT = error_pattern("timeout")
#: 失败码本身已说明原因的，步骤建议直接用失败分类的建议
_CODE_HINTED = frozenset({"source_plaintext_rejected", "source_no_fields", "source_request_size"})


#: 各类型共用的步骤建议；类型自己的措辞在 ``KindDef.diagnostics``（如 Hive 的 HiveServer2 端口、NOSASL 与 QoP），优先取它。
_STEP_HINTS: dict[str, str] = {
    "resolve": "请确认主机名能从引擎所在容器解析：配置 DNS，或在部署里用 extra_hosts 逐条写入。",
    "tcp": "请确认主机、端口与防火墙放行。",
    "tls": "请确认服务端已启用 TLS；自签或企业 CA 签发的证书需要粘贴 CA 证书；证书里的主机名要与所填主机一致。",
    "ticket": "请核对主体、keytab / 口令、REALM 与 KDC 地址；容器与 KDC 的时间偏差要在 5 分钟内。",
    "handshake": "请核对用户名与密码，以及该账号是否允许从引擎所在主机登录。",
    "session": "服务端拒绝打开会话：请查看服务端日志。",
    "database": "请确认数据库（schema）存在，且该账号有权访问。",
    "scope": "表范围没有匹配到任何表：请以数据库名开头（如 sales.*），通配符只用于表名。",
}

#: 能归类的驱动错误 → (失败步骤, 一句中文)。按顺序取第一条；归不了类的由调用方回显脱敏后的原文。
_EXPLAIN: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"Port \d+ is for clickhouse-client program"), "tcp", "这是 ClickHouse 原生协议端口；RubikSQL 走 HTTP 接口，端口请改用 8123（开启 HTTPS 时 8443）。"),
    (re.compile(r"(?i)code: (?:516|194)\b|authentication failed|password is incorrect|access denied for user|password authentication failed|ORA-01017"), "handshake", "用户名或密码不对，服务端拒绝登录。"),
    (re.compile(r"(?i)Database `?([^\s`]+?)`? does not exist|Unknown database '([^']+)'|database \"([^\"]+)\" does not exist"), "database", "数据库 {name} 不存在，或该账号看不到它。"),
    (re.compile(r"(?i)name or service not known|nodename nor servname|getaddrinfo failed|failed to resolve|temporary failure in name resolution"), "resolve", "主机名解析不到。"),
    (re.compile(r"(?i)connection refused|errno 111"), "tcp", "连接被拒绝：这个端口上没有服务在听。"),
    (re.compile(r"(?i)certificate verify failed|wrong version number|ssl: |sslerror|tlsv1 alert"), "tls", "TLS 握手失败：服务端这个端口没开 HTTPS，或证书不受信任 / 与主机名不一致。"),
    (re.compile(r"(?i)connect(?:ion)? timed out|connecttimeout|read timed out"), "tcp", "连接超时：主机不可达，或被防火墙拦下。"),
    (re.compile(r"(?i)remotedisconnected|connection aborted|connection reset by peer"), "tcp", "连接被对端直接断开：主机或端口不对，或途经的网关 / 代理不放行这个地址。"),
)


def explain_failure(text: str) -> tuple[str, str] | None:
    """把一条已脱敏的驱动错误归到某一步并给一句中文；归不了类返回 None（调用方保留原文）。"""
    for pattern, step, message in _EXPLAIN:
        match = pattern.search(text)
        if match is None:
            continue
        name = next((group for group in match.groups() if group), "")
        return step, message.format(name=name)
    return None


def step_hint(step: str, exc: BaseException | None = None, *, kind: str | None = None, error_code: str | None = None) -> str | None:
    """按失败步骤给一条建议：先取类型自己的措辞（``KindDef.diagnostics``），再取共用的；某些错误特征会细化文案。"""
    text = str(exc) if exc is not None else ""
    if step == "tls" and kind == "elasticsearch" and error_code == "source_tls":
        from ..hb.database.elasticsearch.errors import (
            EsTlsClientCertificateRequired, EsTlsHandshakeTimeout, EsTlsHostnameMismatch, EsTlsPeerClosed,
        )

        for error in (EsTlsClientCertificateRequired, EsTlsHandshakeTimeout, EsTlsHostnameMismatch, EsTlsPeerClosed):
            if text.startswith(error.summary):
                return error.hint
    kd = REGISTRY.get(kind) if kind is not None else None
    specific = kd.diagnostics.get(f"{step}:{error_code}") if kd is not None and error_code is not None else None
    if specific is not None:
        return specific
    es_sql_network = (kind == "elasticsearch" and step == "sql"
                      and error_code in {"source_unreachable", "source_connect_timeout"})
    if error_code is not None and (error_code.startswith("kerberos_") and error_code != "kerberos_ticket"
                                   or error_code in _CODE_HINTED or es_sql_network):
        # 原因已经具体到这一类（时间偏差、连不上 KDC、明文连到了 HTTPS 端口…）：建议与失败卡片同一句，不再给笼统的步骤建议
        from ..jobs.failures import failure_hint

        if (hint := failure_hint(error_code)) is not None:
            return hint
    if step in {"tcp", "tls", "handshake", "session"} and (isinstance(exc, TimeoutError) or _TIMEOUT.search(text)):
        return "核对数据库地址、端口和网络，确认数据库服务可用后重试。"
    if step == "handshake" and re.search(r"(?i)expired|过期", text):
        return "令牌或票据已过期，请重新签发后再试。"
    hint = (kd.diagnostics.get(step) if kd is not None else None) or _STEP_HINTS.get(step)
    if step == "tcp" and hint is not None and re.search(r"(?i)refused|拒绝", text):
        return "连接被拒绝：端口没有服务在听。" + hint
    return hint
