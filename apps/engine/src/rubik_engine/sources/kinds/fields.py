"""公共字段组（主机 / 端口、TLS 组、Kerberos 组、凭据）与格式校验器。

各类型的 ``KindDef`` 用这里的构造函数拼字段，错误文案因此只有一份。
"""

from __future__ import annotations

import base64
import binascii
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .model import Choice, FieldDef, Need, SourceSpecError, TlsVerifyMode, When, on

__all__ = [
    "Endpoint",
    "EndpointError",
    "blank",
    "ca_pem",
    "default_name",
    "endpoint_scheme",
    "field_endpoints",
    "host",
    "ident",
    "kerberos_fields",
    "keytab_principal_check",
    "parse_endpoints",
    "parse_host_ports",
    "parse_keytab_principals",
    "port",
    "short_path",
    "tls_fields",
    "truthy",
]

_HOST_RE = re.compile(r"^[A-Za-z0-9._\-]+$|^\[[0-9A-Fa-f:.]+\]$|^[0-9A-Fa-f:.]+$")
_IDENT_RE = re.compile(r"^[^\s/\\'\"`;]+$")
_PRINCIPAL_RE = re.compile(r"^[^\s@/]+(?:/[^\s@/]+)?@[A-Za-z0-9.\-]+$")
_SERVICE_RE = re.compile(r"^[A-Za-z0-9_\-]+/[A-Za-z0-9._\-]+@[A-Za-z0-9.\-]+$")
_CA_PEM_MAX = 64 * 1024
_KEYTAB_MAX = 64 * 1024


# --------------------------------------------------------------------------- 值的判定


def blank(value: Any) -> bool:
    """None、空白串、空列表与空映射都算没填。"""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, dict)):
        return not value
    return False


def truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


# --------------------------------------------------------------------------- 格式检查（返回中文错误或 None）


def host_error(value: Any, label: str) -> str | None:
    text = str(value).strip()
    if "://" in text or "@" in text or "/" in text:
        return f"{label} 的 host 只填主机名或 IP，不要带协议、用户名或路径"
    if not _HOST_RE.match(text):
        return f"{label} 的 host 含有不允许的字符"
    return None


def port_error(value: Any) -> str | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return "端口必须是整数"
    return None if 1 <= number <= 65535 else "端口必须在 1–65535 之间"


class EndpointError(SourceSpecError):
    """地址写法不合法；``code`` 是与 web 共用的错误种类（共用用例按它比对）。"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class Endpoint:
    host: str
    port: int
    #: 写了协议时的协议（小写）；只写 host[:port] 时为 None
    scheme: str | None = None

    def text(self) -> str:
        """规整后的 ``host:port``（IPv6 加方括号）。"""
        return f"[{self.host}]:{self.port}" if ":" in self.host else f"{self.host}:{self.port}"


_SCHEME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.\-]*)://(.*)$", re.S)


def _endpoint_items(raw: Any) -> list[str]:
    items = raw if isinstance(raw, list) else re.split(r"[\s,;]+", str(raw or ""))
    return [str(item).strip() for item in items if str(item).strip()]


def _parse_endpoint(item: str, *, default_port: int, label: str, schemes: Mapping[str, int]) -> Endpoint:
    scheme: str | None = None
    rest = item
    matched = _SCHEME_RE.match(item)
    if matched:
        scheme = matched.group(1).lower()
        if scheme not in schemes:
            if not schemes:
                raise EndpointError("scheme", f"{label} 地址只填 host[:port]，不要带 {matched.group(1)}://")
            allowed = " 或 ".join(f"{s}://" for s in schemes)
            raise EndpointError("scheme", f"{label} 地址只接受 {allowed}，收到 {matched.group(1)}://")
        # 账号、查询参数、片段与路径都不属于「连到哪」：先认出来再给具体说法
        authority, sep, tail = matched.group(2).partition("/")
        if "@" in authority:
            raise EndpointError("userinfo", f"{label} 地址里不要带账号或口令：请填在认证设置里")
        if "?" in matched.group(2) or "#" in matched.group(2):
            raise EndpointError("query", f"{label} 地址里不要带查询参数：只填协议、主机和端口")
        if sep and tail.strip("/"):
            raise EndpointError("path", f"{label} 地址里不要带路径 /{tail.strip('/')}：反向代理的路径请填在「路径前缀」里")
        rest = authority
    elif "@" in item:
        raise EndpointError("userinfo", f"{label} 地址里不要带账号或口令：请填在认证设置里")
    elif "/" in item:
        raise EndpointError("path", f"{label} 地址里不要带路径：反向代理的路径请填在「路径前缀」里")
    if rest.startswith("["):
        bracket = re.fullmatch(r"\[([^\]]+)\](?::(.*))?", rest)
        if not bracket:
            raise EndpointError("ipv6", f"{label} 的 IPv6 地址写成 [fe80::1]:{default_port}")
        host, port_text = bracket.group(1), bracket.group(2) or ""
    elif rest.count(":") > 1:
        raise EndpointError("ipv6", f"{label} 的 IPv6 地址要加方括号，如 [{rest}]:{default_port}")
    else:
        host, _, port_text = rest.partition(":")
    if not host:
        raise EndpointError("host", f"{label} 地址缺少主机名")
    if error := host_error(host, label):
        raise EndpointError("host", error)
    if port_text and (error := port_error(port_text)):
        raise EndpointError("port", error)
    port = int(port_text) if port_text else schemes[scheme] if scheme else default_port
    return Endpoint(host=host, port=port, scheme=scheme)


def parse_endpoints(raw: Any, *, default_port: int, label: str, max_items: int, schemes: Mapping[str, int] | None = None) -> list[Endpoint]:
    """一组地址（逗号、分号、空白或换行分隔，或列表）→ ``[Endpoint]``。

    每项可写 ``host``、``host:port``；``schemes`` 列出的协议还可以写成 ``scheme://host[:port][/]``，没写端口时用该协议的
    缺省端口（https→443），只写主机名时用 ``default_port``。IPv6 要方括号。路径、账号、查询参数一律拒绝；同一组里
    协议混写也拒绝（所有节点只能都加密或都不加密）。
    """
    schemes = dict(schemes or {})
    items = _endpoint_items(raw)
    if not 1 <= len(items) <= max_items:
        raise EndpointError("count", f"{label} 地址应为 1–{max_items} 个 host:port")
    out = [_parse_endpoint(item, default_port=default_port, label=label, schemes=schemes) for item in items]
    used = sorted({e.scheme for e in out if e.scheme})
    if len(used) > 1:
        raise EndpointError("mixed", f"{label} 地址里混写了 {' 与 '.join(f'{s}://' for s in used)}：所有节点只能都加密或都不加密")
    return out


def endpoint_scheme(endpoints: list[Endpoint]) -> str | None:
    """这组地址写明的协议（``parse_endpoints`` 已保证不混写）；都没写为 None。"""
    return next((e.scheme for e in endpoints if e.scheme), None)


def field_endpoints(f: FieldDef, raw: Any) -> list[Endpoint]:
    """按字段声明（缺省端口、条数上限、允许的协议）解析 ``host_port_list`` 字段的值。"""
    return parse_endpoints(raw, default_port=f.limits.get("default_port", 0), label=f.label or f.key,
                           max_items=f.limits.get("max_items", 64), schemes=f.schemes)


def parse_host_ports(raw: Any, *, default_port: int, label: str, max_items: int) -> list[tuple[str, int]]:
    """``h1:p1,h2`` 或列表 → ``[(host, port)]``；IPv6 用方括号；不接受协议。"""
    return [(e.host, e.port) for e in parse_endpoints(raw, default_port=default_port, label=label, max_items=max_items)]


def parse_keytab_principals(raw: Any) -> set[str]:
    """从 base64 的 keytab 内容解析主体列表（MIT keytab 0x0502 / 0x0501 格式）。"""
    if blank(raw):
        raise SourceSpecError("使用 keytab 取票时需要上传 keytab 文件")
    try:
        data = base64.b64decode(str(raw), validate=True)
    except (binascii.Error, ValueError):
        raise SourceSpecError("keytab 内容不是合法的 base64") from None
    if len(data) > _KEYTAB_MAX:
        raise SourceSpecError("keytab 不能超过 64 KiB")
    if len(data) < 2 or data[0] != 0x05 or data[1] not in (0x01, 0x02):
        raise SourceSpecError("不是 keytab 文件（缺少 0x0502 魔数）")
    version = data[1]
    order = "big" if version == 2 else "little"  # 0x0501 是本机字节序的老格式，按小端处理
    principals: set[str] = set()
    offset = 2
    try:
        while offset + 4 <= len(data):
            size = int.from_bytes(data[offset:offset + 4], order, signed=True)
            offset += 4
            if size == 0:
                break
            if size < 0:  # 被删除的槽位
                offset += -size
                continue
            entry = data[offset:offset + size]
            offset += size
            pos = 0
            count = int.from_bytes(entry[pos:pos + 2], order)
            pos += 2
            if version == 1:
                count -= 1  # v1 的计数包含 realm
            realm_len = int.from_bytes(entry[pos:pos + 2], order)
            pos += 2
            realm = entry[pos:pos + realm_len].decode("utf-8", "replace")
            pos += realm_len
            components: list[str] = []
            for _ in range(count):
                length = int.from_bytes(entry[pos:pos + 2], order)
                pos += 2
                components.append(entry[pos:pos + length].decode("utf-8", "replace"))
                pos += length
            if components:
                principals.add("/".join(components) + "@" + realm)
    except (IndexError, ValueError):
        raise SourceSpecError("keytab 文件内容无法解析") from None
    if not principals:
        raise SourceSpecError("keytab 里没有任何主体")
    return principals


def _ident_valid(key: str):
    def check(value: Any, label: str) -> str | None:
        return None if _IDENT_RE.match(str(value).strip()) else f"{label} 的 {key} 含有不允许的字符"

    return check


def _pem_valid(value: Any, _label: str) -> str | None:
    text = str(value)
    if len(text.encode("utf-8")) > _CA_PEM_MAX:
        return "CA 证书不能超过 64 KiB"
    if "-----BEGIN CERTIFICATE-----" not in text or "-----END CERTIFICATE-----" not in text:
        return "CA 证书必须是 PEM 文本（含 BEGIN CERTIFICATE / END CERTIFICATE）"
    return None


def _principal_valid(value: Any, label: str) -> str | None:
    text = str(value).strip()
    if not _PRINCIPAL_RE.match(text):
        return f"{label} Kerberos 需要客户端主体，形如 user@REALM 或 user/host@REALM"
    realm = text.rsplit("@", 1)[1]
    return None if realm == realm.upper() else "Kerberos REALM 应为大写"


def _service_valid(service: str):
    def check(value: Any, _label: str) -> str | None:
        return None if _SERVICE_RE.match(str(value).strip()) else f"服务主体应形如 {service}/_HOST@REALM"

    return check


def _kdc_valid(value: Any, _label: str) -> str | None:
    if not isinstance(value, list) or len(value) > 8:
        return "KDC 地址应为最多 8 项的列表"
    for item in value:
        host_text, _, port_text = str(item).strip().rpartition(":")
        if not host_text:
            host_text, port_text = str(item).strip(), ""
        if error := host_error(host_text, "KDC"):
            return error
        if port_text and (error := port_error(port_text)):
            return error
    return None


def _domain_realm_valid(value: Any, _label: str) -> str | None:
    if not isinstance(value, Mapping) or len(value) > 32:
        return "domain_realm 应为后缀到 REALM 的映射"
    for suffix, mapped in value.items():
        if not re.fullmatch(r"\.?[A-Za-z0-9.\-]+", str(suffix)) or not re.fullmatch(r"[A-Z0-9.\-]+", str(mapped)):
            return "domain_realm 的键是域名后缀、值是大写 REALM"
    return None


def keytab_principal_check(values: Mapping[str, Any]) -> str | None:
    """跨字段：选了 keytab 时，客户端主体必须在 keytab 里（检查拿到的只有活跃字段）。"""
    if blank(values.get("krb_keytab")):
        return None
    principal = str(values.get("krb_principal") or "").strip()
    principals = parse_keytab_principals(values.get("krb_keytab"))
    if principal not in principals:
        return f"keytab 里没有主体 {principal}（含：{', '.join(sorted(principals)[:5]) or '无'}）"
    return None


# --------------------------------------------------------------------------- 字段构造


def host(*, when: When = When(), missing: str = "", rejected: Mapping[str, str] | None = None) -> FieldDef:
    return FieldDef("host", "host", required=True, when=when, missing=missing, rejected=rejected or {}, label="主机",
                    valid=lambda value, label: host_error(value, label))


def port(*, when: When = When(), rejected: Mapping[str, str] | None = None) -> FieldDef:
    return FieldDef("port", "int", when=when, rejected=rejected or {}, label="端口", limits={"min": 1, "max": 65535})


def ident(key: str, *, required: bool | tuple[Need, ...] = False, when: When = When(), default: Any = None,
          rejected: Mapping[str, str] | None = None, valid=None) -> FieldDef:
    """库名、schema、用户名这类会被拼进连接参数的标识：不许空白、引号、斜杠与分号；``valid`` 是额外的检查。"""
    base = _ident_valid(key)

    def check(value: Any, label: str) -> str | None:
        return (valid(value, label) if valid else None) or base(value, label)

    return FieldDef(key, "text", required=required, when=when, default=default, rejected=rejected or {}, valid=check)


def ca_pem(*, when: When) -> FieldDef:
    return FieldDef("ca_pem", "pem", when=when, label="CA 证书", rejected={"*": "{label} 未启用 TLS 时不接受 CA 证书"}, valid=_pem_valid,
                    limits={"max_len": _CA_PEM_MAX})


def tls_fields(*, default: bool, modes: tuple[TlsVerifyMode, ...]) -> tuple[FieldDef, ...]:
    """``tls`` 开关 + 证书校验档 + 自带 CA；后两者只在 TLS 开着时活跃。"""
    tls_on = on(tls=True)
    return (
        FieldDef("tls", "bool", default=default, label="TLS"),
        FieldDef("tls_verify", "enum", default="full", when=tls_on, choices=tuple(Choice(mode) for mode in modes),
                 rejected={"*": "{label} 未启用 TLS 时不接受 tls_verify"}),
        ca_pem(when=tls_on),
    )


def kerberos_fields(*, when: When, service: str, rejected: str, auto_service: bool = False) -> tuple[FieldDef, ...]:
    """Kerberos 组：客户端主体、取票方式、keytab、服务主体模板、KDC 与 domain_realm。口令字段由各类型自己声明。"""
    off = {"*": rejected}
    keytab = When(all={**when.all, "krb_credential": ("keytab",)}, any=when.any)
    return (
        FieldDef("krb_principal", "principal", required=True, when=when, rejected=off, valid=_principal_valid,
                 missing="{label} Kerberos 需要客户端主体，形如 user@REALM 或 user/host@REALM"),
        FieldDef("krb_credential", "enum", default="keytab", when=when, rejected=off,
                 choices=(Choice("keytab", label="使用 keytab 时"), Choice("password", label="使用口令时"))),
        FieldDef("krb_keytab", "keytab", required=True, secret=True, when=keytab, missing="使用 keytab 取票时需要上传 keytab 文件",
                 rejected={"krb_credential": "使用口令时不接受 keytab", "*": rejected}, limits={"max_len": _KEYTAB_MAX},
                 valid=lambda value, _label: _keytab_valid(value)),
        FieldDef("krb_service", "service_principal", default=None if auto_service else f"{service}/_HOST@{{realm}}",
                 when=when, rejected=off, valid=_service_valid(service)),
        FieldDef("krb_realm_kdc", "host_list", when=when, rejected=off, label="KDC", limits={"max_items": 8}, valid=_kdc_valid),
        FieldDef("krb_domain_realm", "domain_realm_map", when=when, rejected=off, limits={"max_items": 32}, valid=_domain_realm_valid),
    )


def _keytab_valid(value: Any) -> str | None:
    try:
        parse_keytab_principals(value)
    except SourceSpecError as exc:
        return exc.message
    return None


# --------------------------------------------------------------------------- 摘要


def default_name(values: Mapping[str, Any]) -> str:
    """未填显示名时的缺省名：数据库名 / 服务名 / schema / 主机。"""
    return str(values.get("database") or values.get("service_name") or values.get("schema") or values.get("host") or "未命名数据库")


def short_path(path: str) -> str:
    parts = [part for part in Path(path).parts if part not in ("/", "\\")]
    if len(parts) <= 3:
        return "/".join(parts)
    return f"{parts[0]}/…/{parts[-1]}"
