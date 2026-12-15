"""由 ``KindDef`` 派生的全部规则：校验、清理、活跃字段、缺省值填实、秘密、端口、TLS、Kerberos。

这里不认识任何具体类型；类型知识只在 ``kinds/<kind>.py``。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .fields import EndpointError, blank, endpoint_scheme, field_endpoints, truthy
from .model import FieldDef, KindDef, SourceSpecError, TlsVerifyMode

__all__ = [
    "active_fields",
    "clean",
    "filled_defaults",
    "keep_blank_keys",
    "normalize",
    "port",
    "secrets",
    "tls_verify",
    "uses_tls",
    "validate",
    "values",
]

_BOOL_TEXT = ("true", "false", "1", "0", "yes", "no", "on", "off")


def values(kd: KindDef, conn: Mapping[str, Any]) -> dict[str, Any]:
    """条件求值用的生效值：维度按填写 / 推断 / 缺省，字段按填写 / 静态缺省，布尔归一。函数缺省不参与条件。"""
    out: dict[str, Any] = {}
    for dim in kd.dimensions:
        raw = conn.get(dim.key)
        out[dim.key] = raw if not blank(raw) else dim.infer(conn) if dim.infer else dim.default
    for f in kd.fields:
        raw = conn.get(f.key)
        value = raw if not blank(raw) else (None if callable(f.default) else f.default)
        out[f.key] = truthy(value) if f.type == "bool" and value is not None else value
    return out


def _active(kd: KindDef, current: Mapping[str, Any]) -> tuple[FieldDef, ...]:
    return tuple(f for f in kd.fields if f.when.holds(current))


def active_fields(kd: KindDef, conn: Mapping[str, Any]) -> tuple[FieldDef, ...]:
    return _active(kd, values(kd, conn))


def validate(kd: KindDef, conn: Mapping[str, Any]) -> None:
    """固定顺序：未知键 → 条件字段的类型 → 维度取值与其条件 → 活跃字段的必填与格式 → 不活跃字段出现即拒 → 跨字段检查。

    白名单（远程类型必填）在 ``SourceSpec.validate`` 里按 ``AllowlistStyle`` 解析。
    """
    if not isinstance(conn, Mapping):
        raise SourceSpecError("连接参数必须是对象")
    conn = normalize(kd, conn)  # 没规整过的（直接调用方）也按规整后的形态校验，协议与 TLS 冲突在这里报
    known = set(kd.keys())
    for key in conn:
        if key not in known:
            raise SourceSpecError(f"{kd.label} 数据源不接受连接参数 {key}")
    # 条件里引用的字段先过类型：tls 写错时报「tls 必须是 true 或 false」，而不是按假值去怪认证方式
    condition_keys = {key for f in kd.fields for key in f.when.keys()} | {
        key for d in kd.dimensions for c in d.choices for key in c.when.keys()}
    for f in kd.fields:
        if f.key in condition_keys and not blank(conn.get(f.key)):
            _check_type(kd, f, conn[f.key])
    current = values(kd, conn)
    for dim in kd.dimensions:
        if dim.key in conn and not (blank(conn[dim.key]) and dim.infer):
            if dim.choice(conn[dim.key]) is None:
                raise SourceSpecError(f"{kd.label} {dim.key} 必须是 {' / '.join(c.value for c in dim.choices)}")
        choice = dim.choice(current[dim.key])
        if choice is not None and not choice.when.holds(current):
            raise SourceSpecError(choice.reason or f"{kd.label} 的 {dim.key}={choice.value} 不适用于当前设置")
    active = _active(kd, current)
    for f in active:
        value = conn.get(f.key)
        if blank(value):
            for need in f.needs():
                if need.when.holds(current):
                    raise SourceSpecError((need.message or "{label} 数据源缺少连接参数 {key}").format(label=kd.label, key=f.key))
            continue
        _check_value(kd, f, value, current)
    for f in kd.fields:
        if f not in active and not blank(conn.get(f.key)):
            raise SourceSpecError(_rejected(kd, f, current))
    view = {key: value for key, value in current.items() if kd.get_field(key) is None or kd.get_field(key) in active}
    for check in kd.checks:
        if message := check(view):
            raise SourceSpecError(message)


def _check_type(kd: KindDef, f: FieldDef, value: Any) -> None:
    name = f.label or f.key
    if f.type == "bool":
        if not isinstance(value, bool) and not (isinstance(value, str) and value.strip().lower() in _BOOL_TEXT):
            raise SourceSpecError(f"{kd.label} 的 {f.key} 必须是 true 或 false")
    elif f.type == "int":
        if isinstance(value, bool):
            raise SourceSpecError(f"{name}必须是整数")
        try:
            number = int(value)
        except (TypeError, ValueError):
            raise SourceSpecError(f"{name}必须是整数") from None
        low, high = f.limits.get("min"), f.limits.get("max")
        if (low is not None and number < low) or (high is not None and number > high):
            raise SourceSpecError(f"{name}必须在 {low}–{high} 之间")
    elif f.type == "enum":
        if f.choice(value) is None:
            raise SourceSpecError(f"{f.key} 必须是 {' / '.join(c.value for c in f.choices)}")
    elif f.type in ("text", "host", "principal", "service_principal", "path", "tz"):
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise SourceSpecError(f"{kd.label} 的 {f.key} 必须是字符串")
    elif f.type in ("secret", "pem", "keytab"):
        if not isinstance(value, str):
            raise SourceSpecError(f"{kd.label} 的 {f.key} 必须是字符串")
    elif f.type == "kv_map":
        if not isinstance(value, Mapping):
            raise SourceSpecError(f"{f.key} 必须是对象")


def _check_value(kd: KindDef, f: FieldDef, value: Any, current: Mapping[str, Any]) -> None:
    _check_type(kd, f, value)
    if f.type == "enum":
        choice = f.choice(value)
        if choice is not None and not choice.when.holds(current):
            raise SourceSpecError(choice.reason or f"{kd.label} 的 {f.key}={value} 不适用于当前设置")
    if f.valid is not None and (message := f.valid(value, kd.label)):
        raise SourceSpecError(message)


def _rejected(kd: KindDef, f: FieldDef, current: Mapping[str, Any]) -> str:
    """「X 时不接受 Y」：怪 ``when`` 里没满足的那个键；字段可按键覆盖说法。"""
    culprit = f.when.failing(current) or ""
    template = f.rejected.get(culprit) or f.rejected.get("*")
    if template:
        return template.format(label=kd.label, key=f.key)
    owner = kd.get_dimension(culprit) or kd.get_field(culprit)
    choice = owner.choice(current.get(culprit)) if owner is not None else None
    if choice is not None and choice.label:
        return f"{choice.label}不接受 {f.key}"
    return f"{kd.label} 在 {culprit}={current.get(culprit)} 时不接受 {f.key}"


def clean(kd: KindDef, merged: Mapping[str, Any]) -> dict[str, Any]:
    """切换连接选项后删掉不再活跃的键，以及当前不可用的派生选项（如 auth 不是 Kerberos 时 zk_auth=kerberos）。

    维度是用户的主选择，从不改写；选得不合法由 ``validate`` 报错。删一个键可能让别的条件变化，所以迭代到不动点。
    """
    out = dict(merged)
    while True:
        current = values(kd, out)
        drop = [f.key for f in kd.fields if f.key in out and not f.when.holds(current)]
        drop += [f.key for f in kd.fields if f.key in out and f.key not in drop and f.type == "enum"
                 and (choice := f.choice(out[f.key])) is not None and not choice.when.holds(current)]
        if not drop:
            return out
        for key in drop:
            out.pop(key, None)


def normalize(kd: KindDef, conn: Mapping[str, Any]) -> dict[str, Any]:
    """保存与体检前规整地址，并让协议与 TLS 开关一致；ES 保留 URL 的显式协议。

    写了 https 就打开 TLS；写了 http 却开着 TLS 报配置错误。没写协议的地址原样保留（只去首尾空白），值的形态
    （列表或文本）不变。地址本身写错时不在这里报，留给 ``validate`` 按字段格式检查给出同一句话。
    """
    out = dict(conn)
    for f in kd.fields:
        if f.type != "host_port_list" or not f.schemes or blank(out.get(f.key)):
            continue
        try:
            endpoints = field_endpoints(f, out[f.key])
        except EndpointError:
            continue
        scheme = endpoint_scheme(endpoints)
        if scheme is None:
            if kd.kind == "elasticsearch" and "tls" not in out:
                out["tls"] = True
            continue
        # ES preserves explicit protocol intent through save/reload. A later
        # connection may auto-detect an unqualified address, never an explicit URL.
        texts = [f"{e.scheme}://{e.text()}" if kd.kind == "elasticsearch" and e.scheme else e.text() for e in endpoints]
        out[f.key] = texts if isinstance(out[f.key], list) else "\n".join(texts)
        if kd.get_field("tls") is None:
            continue
        if scheme == "https":
            out["tls"] = True
        elif truthy(out.get("tls")):
            raise EndpointError("tls_mismatch", f"{f.label or f.key}写的是 http://，但又打开了 TLS：走 HTTPS 请把地址写成 https://，不加密请关掉 TLS")
    return out


def filled_defaults(kd: KindDef, conn: Mapping[str, Any]) -> dict[str, Any]:
    """画像用：维度与活跃字段的生效值（缺省值填实，函数缺省按其他生效值算）。"""
    current = values(kd, conn)
    out = {d.key: current[d.key] for d in kd.dimensions}
    for f in _active(kd, current):
        value = current[f.key]
        if value is None and callable(f.default):
            value = f.default(current)
        out[f.key] = value
    return out


def secrets(kd: KindDef, conn: Mapping[str, Any]) -> tuple[str, ...]:
    """秘密字段的原文（日志与错误脱敏用），按字段声明顺序。"""
    return tuple(value for f in kd.fields if f.secret and isinstance(value := conn.get(f.key), str) and value)


def keep_blank_keys(kd: KindDef) -> frozenset[str]:
    """改连接时留空 = 保留旧值的键：秘密与证书。"""
    return frozenset(f.key for f in kd.fields if f.secret or f.type == "pem")


def port(kd: KindDef, conn: Mapping[str, Any]) -> int | None:
    """生效端口：填了用填的；端口字段不活跃（ZooKeeper 发现）或没有端口规则时 None。"""
    if kd.port is None:
        return None
    current = values(kd, conn)
    port_field = kd.get_field("port")
    if port_field is not None and not port_field.when.holds(current):
        return None
    if not blank(conn.get("port")):
        return int(conn["port"])
    return next((number for when, number in kd.port.by if when.holds(current)), kd.port.default)


def uses_tls(kd: KindDef, conn: Mapping[str, Any]) -> bool:
    return kd.tls_when is not None and kd.tls_when.holds(values(kd, conn))


def tls_verify(kd: KindDef, conn: Mapping[str, Any]) -> TlsVerifyMode:
    """证书校验档；没有这个字段或没填时为 full。"""
    value = conn.get("tls_verify")
    return value if value in kd.tls_verify_modes else "full"


def resolve(value: str | Callable[[Mapping[str, Any]], str], conn: Mapping[str, Any]) -> str:
    """``SqlTraits`` 里「固定值或按连接算」的统一取法。"""
    return value(conn) if callable(value) else value
