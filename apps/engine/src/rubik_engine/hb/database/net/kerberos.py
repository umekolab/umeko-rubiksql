"""Kerberos 运行时：受管 ``krb5.conf``、按数据源隔离的票据缓存、取票与续票、GSS 名字。

- 一个进程只有一份 krb5 配置，但可能连多个 realm：把各数据源的 realm / KDC 合成到 ``<data>/krb/krb5.conf``，
  客户挂载的文件（``RUBIK_KRB5_CONF``）以 ``include`` 放最前、优先生效。
- 票据不进进程默认缓存：keytab 用 ``MEMORY:rubik-<key>`` ccache，口令取票的凭据对象只在内存里。
- 不调用 kinit，不改 ``KRB5CCNAME``。
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..runtime import runtime_dir

__all__ = [
    "KerberosConfig",
    "KerberosError",
    "TicketStatus",
    "check_service",
    "credentials",
    "forget",
    "gss_reason",
    "parse_krb5_conf",
    "register",
    "service_principal",
    "ticket_status",
    "write_krb5_conf",
]

#: 剩余寿命低于这个值就重新取票。
_REFRESH_MARGIN_S = 300.0
_LOCK = threading.Lock()
_REGISTRY: dict[str, KerberosConfig] = {}
_CACHE: dict[str, _Cached] = {}


class KerberosError(RuntimeError):
    """取票失败；message 已翻译成中文并脱敏。"""


@dataclass(frozen=True, slots=True)
class KerberosConfig:
    principal: str
    credential: str  # keytab | password
    keytab_b64: str | None = None
    password: str | None = None
    realm_kdc: tuple[str, ...] = ()
    domain_realm: Mapping[str, str] = field(default_factory=dict)

    @property
    def realm(self) -> str:
        return self.principal.rsplit("@", 1)[1]

    @classmethod
    def from_connection(cls, connection: Mapping[str, Any]) -> KerberosConfig:
        kdcs = connection.get("krb_realm_kdc") or ()
        domain_realm = connection.get("krb_domain_realm") or {}
        return cls(
            principal=str(connection["krb_principal"]).strip(),
            credential=str(connection.get("krb_credential") or "keytab"),
            keytab_b64=connection.get("krb_keytab") or None,
            password=connection.get("password") if connection.get("krb_credential") == "password" else None,
            realm_kdc=tuple(str(item).strip() for item in kdcs if str(item).strip()),
            domain_realm={str(k): str(v) for k, v in dict(domain_realm).items()},
        )

    def fingerprint(self) -> str:
        material = "|".join([self.principal, self.credential, self.keytab_b64 or "", self.password or ""])
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


@dataclass(slots=True)
class TicketStatus:
    """票据现场：``expires_at`` 为空即未取票；``error`` 是最近一次取票失败的译文（成功取票后清空）。"""

    principal: str
    expires_at: str | None
    error: str | None = None
    error_at: str | None = None
    acquired_at: str | None = None


@dataclass(slots=True)
class _Cached:
    fingerprint: str
    creds: Any
    expires_at: float
    generation: int = 0
    acquired_at: float = 0.0


#: 最近一次取票失败：key → (译文, 时间戳)；成功取票后清掉。详情页据此显示「取票失败」。
_LAST_ERROR: dict[str, tuple[str, float]] = {}


# --------------------------------------------------------------------------- krb5.conf


def krb_dir() -> Path:
    directory = runtime_dir() / "krb"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    return directory


def managed_conf_path() -> Path:
    return krb_dir() / "krb5.conf"


def write_krb5_conf(configs: Mapping[str, KerberosConfig] | None = None) -> Path:
    """按注册表（或给定配置）重新生成受管 krb5.conf，并把 ``KRB5_CONFIG`` 指向它。"""
    with _LOCK:
        source = dict(_REGISTRY if configs is None else configs)
    realms: dict[str, list[str]] = {}
    domain_realm: dict[str, str] = {}
    for cfg in source.values():
        entries = realms.setdefault(cfg.realm, [])
        for kdc in cfg.realm_kdc:
            if kdc not in entries:
                entries.append(kdc)
        for suffix, realm in cfg.domain_realm.items():
            domain_realm.setdefault(suffix, realm)
    lines = ["# 由 RubikSQL 生成，勿手改；每次保存或删除带 Kerberos 的数据源都会重新生成。"]
    customer = os.environ.get("RUBIK_KRB5_CONF", "").strip()
    if customer and Path(customer).is_file():
        lines.append(f"include {customer}")
    lines += [
        "[libdefaults]",
        "  dns_lookup_kdc = true",  # 只对没给 KDC 的 realm 起作用：给了 kdc 与 master_kdc 的 realm 不查 DNS
        "  dns_canonicalize_hostname = false",
        "  rdns = false",
        "  kdc_timesync = 0",  # 时间偏差要在取票这一步就报「Clock skew too great」，而不是拿到未来的票后在握手时报一句 GSS initiate failed
        "  udp_preference_limit = 1",
        "  ticket_lifetime = 24h",
        "  forwardable = false",
        "[realms]",
    ]
    for realm, kdcs in sorted(realms.items()):
        if not kdcs:
            continue
        lines.append(f"  {realm} = {{")
        for kdc in kdcs:
            lines.append(f"    kdc = {kdc}")
        # 收到 KDC 的任何错误回复（首个 AS 请求必然先收到 PREAUTH_REQUIRED）时，libkrb5 要判断回复是否来自主 KDC，
        # 以便预认证失败时去主 KDC 重试；realm 里没写主 KDC 就去查 DNS（URI _kerberos + SRV _kerberos-master），
        # DNS 不应答时每次取票白等数十秒。已经明确给了 KDC，就把同一组地址当作主 KDC，不再为此查 DNS。
        # 写 master_kdc 而不是 primary_kdc：1.19 起两者都认，更早的版本只认 master_kdc。
        for kdc in kdcs:
            lines.append(f"    master_kdc = {kdc}")
        lines.append("  }")
    lines.append("[domain_realm]")
    for suffix, realm in sorted(domain_realm.items()):
        lines.append(f"  {suffix} = {realm}")
    text = "\n".join(lines) + "\n"
    path = managed_conf_path()
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".krb5-", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    os.environ["KRB5_CONFIG"] = str(path)
    return path


def register(key: str, cfg: KerberosConfig) -> None:
    """登记（或更新）一个数据源的 Kerberos 配置并重写 krb5.conf；凭据变了则丢弃旧票据。"""
    with _LOCK:
        _REGISTRY[key] = cfg
        cached = _CACHE.get(key)
        if cached is not None and cached.fingerprint != cfg.fingerprint():
            _CACHE.pop(key, None)
    write_krb5_conf()


def forget(key: str) -> None:
    with _LOCK:
        _REGISTRY.pop(key, None)
        _CACHE.pop(key, None)
        _LAST_ERROR.pop(key, None)
    keytab = krb_dir() / f"{_safe(key)}.keytab"
    keytab.unlink(missing_ok=True)
    write_krb5_conf()


# --------------------------------------------------------------------------- 取票


def _renew_before(cached: _Cached, fraction: float) -> float:
    if fraction and cached.acquired_at:
        return (cached.expires_at - cached.acquired_at) * fraction
    return _REFRESH_MARGIN_S


def refresh_due(key: str, *, fraction: float) -> bool:
    with _LOCK:
        cached = _CACHE.get(key)
        return cached is None or cached.expires_at - time.time() <= _renew_before(cached, fraction)


def credentials(key: str, cfg: KerberosConfig, *, force_refresh: bool = False,
                refresh_fraction: float = 0.0) -> Any:
    """返回该数据源可用的 ``gssapi.Credentials``；没有或快过期就重新取。

    先把配置登记进注册表：受管 krb5.conf 的 realm / KDC 来自注册表，连接测试与 doctor 没有事先 register。
    """
    with _LOCK:
        known = _REGISTRY.get(key)
    if known is None or known != cfg:
        register(key, cfg)
    with _LOCK:
        cached = _CACHE.get(key)
        if (not force_refresh and cached is not None and cached.fingerprint == cfg.fingerprint()
                and cached.expires_at - time.time() > _renew_before(cached, refresh_fraction)):
            return cached.creds
        generation = (cached.generation + 1) if cached is not None else 0
    try:
        creds, lifetime = _acquire(key, cfg, generation)
    except KerberosError as exc:
        with _LOCK:
            _LAST_ERROR[key] = (str(exc), time.time())
        raise
    with _LOCK:
        _CACHE[key] = _Cached(fingerprint=cfg.fingerprint(), creds=creds, expires_at=time.time() + lifetime, generation=generation, acquired_at=time.time())
        _LAST_ERROR.pop(key, None)
    return creds


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).isoformat(timespec="seconds")


def ticket_status(key: str) -> TicketStatus | None:
    with _LOCK:
        cached = _CACHE.get(key)
        cfg = _REGISTRY.get(key)
        failure = _LAST_ERROR.get(key)
    error, error_at = (failure[0], _iso(failure[1])) if failure else (None, None)
    if cached is None:
        return TicketStatus(principal=cfg.principal, expires_at=None, error=error, error_at=error_at) if cfg else None
    return TicketStatus(
        principal=cfg.principal if cfg else "",
        expires_at=_iso(cached.expires_at),
        error=error,
        error_at=error_at,
        acquired_at=_iso(cached.acquired_at) if cached.acquired_at else None,
    )


def _acquire(key: str, cfg: KerberosConfig, generation: int) -> tuple[Any, float]:
    write_krb5_conf()  # 保证 KRB5_CONFIG 已指向受管文件
    import gssapi

    name = gssapi.Name(cfg.principal, name_type=gssapi.NameType.kerberos_principal)
    try:
        if cfg.credential == "keytab":
            path = _materialize_keytab(key, cfg.keytab_b64 or "")
            ccache = f"MEMORY:rubik-{_safe(key)}-{generation}"
            creds = gssapi.Credentials(name=name, usage="initiate", store={"client_keytab": str(path), "ccache": ccache})
        else:
            # 口令取票缺省只得到 krb5 机制的凭据，HTTP 的 SPNEGO 会报「SPNEGO cannot find mechanisms」；显式带上 SPNEGO
            mechs = [gssapi.OID.from_int_seq("1.2.840.113554.1.2.2"), gssapi.OID.from_int_seq("1.3.6.1.5.5.2")]
            result = gssapi.raw.acquire_cred_with_password(name, (cfg.password or "").encode("utf-8"), usage="initiate", mechs=mechs)
            creds = gssapi.Credentials(base=result.creds)
        lifetime = creds.lifetime  # 触发真正取票（inquire_cred）
    except gssapi.exceptions.GSSError as exc:
        raise KerberosError(translate_gss_error(exc, cfg)) from None
    if lifetime is None:
        lifetime = 8 * 3600
    if lifetime <= 0:
        raise KerberosError("取到的票据已经过期，请检查 KDC 与本机时间")
    return creds, float(lifetime)


def _materialize_keytab(key: str, b64: str) -> Path:
    data = base64.b64decode(b64)
    path = krb_dir() / f"{_safe(key)}.keytab"
    if path.is_file() and path.read_bytes() == data:
        return path
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".kt-", suffix=".tmp")
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    return path


def _safe(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", key)[:80]


# --------------------------------------------------------------------------- 名字与错误


def service_principal(template: str | None, host: str, *, default_service: str, realm: str) -> str:
    """``svc/_HOST@REALM`` 模板 → 实际服务主体；``_HOST`` 换成连接主机名（小写）。"""
    text = (template or f"{default_service}/_HOST@{realm}").strip()
    if "@" not in text:
        text = f"{text}@{realm}"
    return text.replace("_HOST", host.lower())


def gss_service_name(principal: str) -> Any:
    import gssapi

    return gssapi.Name(principal, name_type=gssapi.NameType.kerberos_principal)


#: (原因, 英文特征, 中文)。原因键给失败分类按具体原因出标题；中文也是 KerberosError 的消息，分类时两者都认。
_GSS_HINTS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("clock_skew", re.compile(r"(?i)clock skew|time skew|skew too great"), "本机与 KDC 时间偏差过大（Kerberos 要求 5 分钟内），请同步宿主机时钟"),
    ("preauth", re.compile(r"(?i)preauthentication failed|password incorrect|decrypt integrity check failed"), "口令或 keytab 不正确（KDC 拒绝预认证）"),
    ("client_missing", re.compile(r"(?i)client .* not found in kerberos database|client not found"), "KDC 里没有这个客户端主体，请核对主体名与 REALM"),
    ("service_missing", re.compile(r"(?i)server .* not found in kerberos database"), "KDC 里没有这个服务主体，请核对服务主体（{service}/<主机名>@REALM）"),
    ("kdc_unreachable", re.compile(r"(?i)cannot find kdc|cannot contact any kdc|no kdc|kdc unreachable|cannot resolve"), "找不到或连不上 KDC：请填写 KDC 地址，或确认 DNS SRV 记录与网络可达"),
    ("unknown_realm", re.compile(r"(?i)cannot determine realm|realm not local|unknown realm"), "无法确定 REALM：请检查主体的 REALM 与 domain_realm 映射"),
    ("keytab_missing", re.compile(r"(?i)no such file|keytab.*not found|key table"), "keytab 文件不可用，请重新上传"),
    ("enctype", re.compile(r"(?i)no supported encryption types|kdc has no support for encryption type|enctype"), "KDC 与 keytab 的加密类型不匹配，请用支持的加密类型重新导出 keytab"),
    ("expired", re.compile(r"(?i)ticket expired|credentials have expired"), "票据已过期"),
)
#: 已翻译的中文 → 原因（KerberosError 只带中文时用）
_ZH_REASONS: tuple[tuple[str, str], ...] = tuple((reason, hint.split("{", 1)[0].split("（", 1)[0].split("：", 1)[0].split("，", 1)[0]) for reason, _, hint in _GSS_HINTS)


def gss_reason(text: str) -> str | None:
    """Kerberos 失败的具体原因键（``clock_skew``、``kdc_unreachable``…）；英文 GSS 原文与已翻译的中文都认，认不出返回 None。"""
    for reason, pattern, _ in _GSS_HINTS:
        if pattern.search(text):
            return reason
    for reason, marker in _ZH_REASONS:
        if marker and marker in text:
            return reason
    return None


def translate_gss_error(exc: BaseException, cfg: KerberosConfig | None = None, *, service: str | None = None) -> str:
    """GSS 异常 → 中文。``service`` 是实际用的服务主体，提示里按它的服务名写（hive/…、HTTP/…、trino/…）。"""
    text = str(exc)
    for _, pattern, hint in _GSS_HINTS:
        if pattern.search(text):
            return hint.replace("{service}", (service or "<服务>").split("/", 1)[0].split("@", 1)[0])
    cleaned = re.sub(r"\s+", " ", text).strip()
    if cfg and cfg.password:
        cleaned = cleaned.replace(cfg.password, "<redacted>")
    return f"Kerberos 失败：{cleaned[:300]}"


def check_service(creds: Any, service: str) -> None:
    """用已取到的凭据向 KDC 要一次服务票（不发给服务端），把真实的 GSS 错误留在取票这一步。

    requests-gssapi 取不到服务票时不报错、只是不带 ``Authorization`` 发出，服务端回一个笼统的 401。
    """
    import gssapi

    try:
        # 这里只向 KDC 核对服务票，不与 HTTP 服务协商。SPNEGO 可能重试多个机制，
        # 并把错误作为 token 延迟到下一次读取；HTTP 登录仍由原 SPNEGO 驱动完成。
        context = gssapi.SecurityContext(name=gss_service_name(service), creds=creds, usage="initiate",
                                         mech=gssapi.OID.from_int_seq("1.2.840.113554.1.2.2"))
        context.step(None)
        _ = context.complete  # 触发 SDK 延迟的 GSS 错误；False 只表示尚未与服务端完成协商
    except gssapi.exceptions.GSSError as exc:
        raise KerberosError(f"{translate_gss_error(exc, service=service)}（服务主体 {service}）") from None


_SECTION = re.compile(r"^\s*\[([^\]]+)\]\s*$")


def parse_krb5_conf(text: str) -> tuple[dict[str, list[str]], dict[str, str]]:
    """krb5.conf 文本 → (realm → KDC 地址列表, domain_realm 映射)。不认识的段与键（FI 的私有键）一律忽略。

    与 web 的 krb5.conf 导入同一规则：``[realms]`` 下每个 ``REALM = { kdc = host:port }``，``[domain_realm]`` 下 ``后缀 = REALM``。
    """
    realms: dict[str, list[str]] = {}
    domain_realm: dict[str, str] = {}
    section = ""
    current: str | None = None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].split(";", 1)[0].strip()
        if not line:
            continue
        match = _SECTION.match(line)
        if match:
            section, current = match.group(1).strip().lower(), None
            continue
        if section == "realms":
            if line.endswith("{") and "=" in line:
                current = line.split("=", 1)[0].strip()
                realms.setdefault(current, [])
            elif line.startswith("}"):
                current = None
            elif current is not None and "=" in line:
                key, value = (part.strip() for part in line.split("=", 1))
                if key.lower() == "kdc" and value and value not in realms[current]:
                    realms[current].append(value)
        elif section == "domain_realm" and "=" in line:
            key, value = (part.strip() for part in line.split("=", 1))
            if key and value:
                domain_realm[key] = value
    return realms, domain_realm
