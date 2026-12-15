"""TCP 与 TLS：三档证书校验（full / ca / off）、客户端证书（mTLS）、钉 TLS 版本。与协议无关。

- ``full``：校验证书链与主机名；``ca``：只校验证书链（集群自签、证书 CN 是主机名而连接填 IP 时）；``off``：只加密不核验。
- 证书物化见 :mod:`.certs`；连接里的 ``ca_pem`` / ``client_cert_pem`` / ``client_key_pem`` 只在 TLS 开着时生效。
"""

from __future__ import annotations

import socket
import ssl
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from ....sources.kinds.model import KindDef

__all__ = ["OFF_WARNING", "TlsOptions", "open_socket", "ssl_context", "wrap_tls"]

TlsVerify = Literal["full", "ca", "off"]
#: ``off`` 档测试通过时 tls 步的告警建议
OFF_WARNING = "证书校验已关闭：连接只加密、不核验服务端身份，中间人可以冒充数据库。建议上传 CA 证书改为「校验证书」，证书上的名字与地址不同时改为「只校验 CA」。"


@dataclass(frozen=True, slots=True)
class TlsOptions:
    enabled: bool
    verify: TlsVerify = "full"
    ca_file: str | None = None
    #: mTLS：PEM 证书链与私钥（不支持口令加密的私钥）
    client_cert_file: str | None = None
    client_key_file: str | None = None
    #: "1.2" = 最低与最高都钉 TLSv1.2（FI 安全模式默认只开 1.2）
    version: Literal["auto", "1.2"] = "auto"

    @classmethod
    def from_connection(cls, kd: KindDef, conn: Mapping[str, Any], *, source_key: str) -> TlsOptions:
        """按注册表判定走不走 TLS 与校验档，并物化 CA 与客户端证书。"""
        from ....sources.kinds import engine as kinds_engine
        from .certs import materialize_ca, materialize_client_cert

        if not kinds_engine.uses_tls(kd, conn):
            return cls(enabled=False)
        ca_pem = str(conn.get("ca_pem") or "").strip()
        cert_pem = str(conn.get("client_cert_pem") or "").strip()
        key_pem = str(conn.get("client_key_pem") or "").strip()
        cert_file = key_file = None
        if cert_pem and key_pem:
            cert_path, key_path = materialize_client_cert(source_key, cert_pem, key_pem)
            cert_file, key_file = str(cert_path), str(key_path)
        return cls(
            enabled=True,
            verify=kinds_engine.tls_verify(kd, conn),
            ca_file=str(materialize_ca(ca_pem)) if ca_pem else None,
            client_cert_file=cert_file,
            client_key_file=key_file,
            version="1.2" if str(conn.get("tls_version") or "auto") == "1.2" else "auto",
        )

    def describe(self) -> str:
        if not self.enabled:
            return "无 TLS"
        parts = [{"full": "校验证书与主机名", "ca": "只校验证书链", "off": "不校验证书"}[self.verify]]
        if self.client_cert_file:
            parts.append("客户端证书")
        if self.version == "1.2":
            parts.append("TLSv1.2")
        return " · ".join(parts)


def ssl_context(opts: TlsOptions) -> ssl.SSLContext:
    """full: CERT_REQUIRED + check_hostname；ca: CERT_REQUIRED、不查主机名；off: CERT_NONE。"""
    verify = opts.verify != "off"
    context = ssl.create_default_context(cafile=opts.ca_file if verify else None)
    context.check_hostname = opts.verify == "full"
    context.verify_mode = ssl.CERT_REQUIRED if verify else ssl.CERT_NONE
    if opts.client_cert_file and opts.client_key_file:
        context.load_cert_chain(opts.client_cert_file, opts.client_key_file)
    if opts.version == "1.2":
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.maximum_version = ssl.TLSVersion.TLSv1_2
    return context


def open_socket(host: str, port: int, timeout_s: float) -> socket.socket:
    """TCP 连接（不含 TLS）。"""
    sock = socket.create_connection((host, port), timeout=max(1.0, timeout_s))
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock


def wrap_tls(sock: socket.socket, host: str, opts: TlsOptions) -> ssl.SSLSocket:
    return ssl_context(opts).wrap_socket(sock, server_hostname=host)
