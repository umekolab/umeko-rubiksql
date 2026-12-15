"""HTTP 鉴权工厂：Trino、Hive http、Elasticsearch 共用一份「连接字段 → 认证头」。

| method | 连接键 | 线上 |
| none | — | 无头 |
| basic | username, password | ``Authorization: Basic base64(u:p)`` |
| api_key | api_key（``id:key`` 或已编码值） | ``Authorization: ApiKey <encoded>`` |
| bearer | token | ``Authorization: Bearer <token>`` |
| kerberos | krb_*、krb_service | SPNEGO ``Negotiate``，每个请求一个新 token |
| pki | 无（身份来自客户端证书） | 无头 |

不经 requests 的调用方（Hive 的 Thrift ``HttpTransport``）每个请求取一次 :meth:`HttpAuth.header`；经 requests 的用
:meth:`HttpAuth.requests_auth`。
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from . import kerberos
from .errors import ConnectError

if TYPE_CHECKING:
    from .steps import StepRecorder

__all__ = ["AuthMethod", "HttpAuth", "build_http_auth", "encode_api_key"]

AuthMethod = Literal["none", "basic", "api_key", "bearer", "kerberos", "pki"]
_METHODS: frozenset[str] = frozenset({"none", "basic", "api_key", "bearer", "kerberos", "pki"})
_SPNEGO = "1.3.6.1.5.5.2"


def encode_api_key(value: str) -> str:
    """``id:key`` → base64；已是编码值（能解出 ``id:key``）原样返回。"""
    text = value.strip()
    if ":" in text:
        return base64.b64encode(text.encode("utf-8")).decode("ascii")
    return text


@dataclass(frozen=True, slots=True, eq=False)
class HttpAuth:
    method: AuthMethod
    #: 脱敏摘要用：用户名 / API Key id / Kerberos 主体 / 证书
    principal: str | None = None
    #: Kerberos 实际使用的 SPN（步骤详情回显）
    service: str | None = None
    _authorization: str | None = field(default=None, repr=False)
    _creds: Any = field(default=None, repr=False)

    def _negotiate(self) -> str:
        import gssapi

        context = gssapi.SecurityContext(
            name=kerberos.gss_service_name(self.service or ""),
            creds=self._creds,
            mech=gssapi.OID.from_int_seq(_SPNEGO),
            flags=gssapi.RequirementFlag.mutual_authentication | gssapi.RequirementFlag.out_of_sequence_detection,
            usage="initiate",
        )
        token = context.step(None)
        return "Negotiate " + base64.b64encode(token or b"").decode("ascii")

    def header(self) -> dict[str, str]:
        """这一次请求要带的认证头；Kerberos 每次生成新 token。"""
        if self.method == "kerberos":
            return {"Authorization": self._negotiate()}
        if self._authorization:
            return {"Authorization": self._authorization}
        return {}

    def requests_auth(self) -> Any:
        """给 ``requests.Session.auth``：静态头一个 ``AuthBase``；Kerberos 用 requests-gssapi；none / pki 为 None。"""
        if self.method == "kerberos":
            from requests_gssapi import OPTIONAL, HTTPSPNEGOAuth

            return HTTPSPNEGOAuth(creds=self._creds, target_name=kerberos.gss_service_name(self.service or ""),
                                  mutual_authentication=OPTIONAL, opportunistic_auth=True)
        if self._authorization:
            return _HeaderAuth(self._authorization)
        return None

    def describe(self) -> str:
        label = {"none": "无认证", "basic": "账号口令", "api_key": "API Key", "bearer": "访问令牌",
                 "kerberos": "Kerberos", "pki": "客户端证书"}[self.method]
        bits = [label] + [part for part in (self.principal, self.service and f"服务主体 {self.service}") if part]
        return " · ".join(bits)


class _HeaderAuth:
    """``requests`` 的 AuthBase 协议：只设一个固定的 Authorization 头。"""

    def __init__(self, value: str) -> None:
        self._value = value

    def __call__(self, request: Any) -> Any:
        request.headers["Authorization"] = self._value
        return request

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _HeaderAuth) and other._value == self._value

    def __hash__(self) -> int:
        return hash(self._value)


def build_http_auth(
    conn: Mapping[str, Any],
    *,
    source_key: str,
    host: str,
    default_service: str,
    method_aliases: Mapping[str, AuthMethod] | None = None,
    steps: StepRecorder | None = None,
    refresh_fraction: float = 0.0,
    verify_service: bool = False,
) -> HttpAuth:
    """按连接的 ``auth`` 建认证。``host`` 替换 SPN 模板里的 ``_HOST``（小写），多节点时每个节点各调一次。

    有 ``steps`` 时把 Kerberos 取票记成 ``ticket`` 步骤，并在这一步先向 KDC 要一次服务票，GSS 错误（SPN 不存在、
    时钟偏差）留在这一步而不是变成服务端的笼统 401。
    """
    raw = str(conn.get("auth") or "none")
    method = (method_aliases or {}).get(raw, raw)
    if method not in _METHODS:
        raise ConnectError(f"不支持的 HTTP 认证方式：{raw}")
    if method == "basic":
        username, password = str(conn.get("username") or ""), str(conn.get("password") or "")
        token = base64.b64encode(f"{username}:{password}".encode()).decode("ascii")
        return HttpAuth("basic", principal=username or None, _authorization="Basic " + token)
    if method == "bearer":
        return HttpAuth("bearer", _authorization="Bearer " + str(conn.get("token") or "").strip())
    if method == "api_key":
        encoded = encode_api_key(str(conn.get("api_key") or ""))
        try:
            key_id = base64.b64decode(encoded).decode("utf-8").split(":", 1)[0]
        except (binascii.Error, UnicodeDecodeError):
            key_id = None
        return HttpAuth("api_key", principal=key_id, _authorization="ApiKey " + encoded)
    if method in ("none", "pki"):
        return HttpAuth(method)  # type: ignore[arg-type]
    cfg = kerberos.KerberosConfig.from_connection(conn)
    service = kerberos.service_principal(conn.get("krb_service"), host, default_service=default_service, realm=cfg.realm)
    if steps is None:
        renew = {"refresh_fraction": refresh_fraction} if refresh_fraction else {}
        creds = kerberos.credentials(source_key, cfg, **renew)
        if verify_service:
            kerberos.check_service(creds, service)
    else:
        with steps.step("ticket") as record:
            try:
                creds = kerberos.credentials(source_key, cfg)
                kerberos.check_service(creds, service)
            except kerberos.KerberosError as exc:
                raise ConnectError(str(exc)) from exc
            status = kerberos.ticket_status(source_key)
            record.detail = cfg.principal + (f" · 有效至 {status.expires_at}" if status and status.expires_at else "") + f" · 服务主体 {service}"
    return HttpAuth("kerberos", principal=cfg.principal, service=service, _creds=creds)
