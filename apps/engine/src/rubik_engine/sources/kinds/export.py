"""把注册表导出成 web 用的 ``schema.json``（只含结构，不含文案）：``python -m rubik_engine kinds export``。

函数形态的知识（跨字段检查、推断、按连接算的缺省）只在引擎里生效，不导出；web 由引擎返回的中文错误兜底。
"""

from __future__ import annotations

import json
from typing import Any

from . import REGISTRY
from .model import AllowlistStyle, Choice, FieldDef, KindDef

__all__ = ["SCHEMA_VERSION", "dumps", "export_schema"]

SCHEMA_VERSION = 1


def _choice(choice: Choice) -> dict[str, Any]:
    return {"value": choice.value, "when": choice.when.to_json()}


def _required(f: FieldDef) -> bool | list[dict[str, Any]]:
    if isinstance(f.required, bool):
        return f.required
    return [need.when.to_json() for need in f.required]


def _field(f: FieldDef) -> dict[str, Any]:
    out: dict[str, Any] = {"key": f.key, "type": f.type, "required": _required(f), "when": f.when.to_json()}
    if f.default is not None and not callable(f.default):
        out["default"] = f.default
    if f.secret:
        out["secret"] = True
    if f.managed:
        out["managed"] = True
    if f.choices:
        out["choices"] = [_choice(choice) for choice in f.choices]
    if f.limits:
        out["limits"] = dict(f.limits)
    if f.schemes:
        out["schemes"] = dict(f.schemes)
    return out


def _allowlist(style: AllowlistStyle | None) -> dict[str, Any] | None:
    if style is None:
        return None
    out: dict[str, Any] = {"levels": style.levels, "case_sensitive": style.case_sensitive}
    if style.levels == 0:
        out.update(name_chars=style.name_chars, quoted_literal=style.quoted_literal, hidden_prefix=style.hidden_prefix)
        if style.prefix:
            out["prefix"] = style.prefix
    return out


def _kind(kd: KindDef) -> dict[str, Any]:
    caps = kd.caps
    return {
        "label": kd.label,
        "family": kd.family,
        "remote": kd.remote,
        "dimensions": [{"key": d.key, "default": d.default, "choices": [_choice(c) for c in d.choices]} for d in kd.dimensions],
        "fields": [_field(f) for f in kd.fields],
        "port": {"default": kd.port.default, "by": [{"when": when.to_json(), "port": number} for when, number in kd.port.by]} if kd.port else None,
        "tls_when": kd.tls_when.to_json() if kd.tls_when is not None else None,
        "tls_verify_modes": list(kd.tls_verify_modes),
        "kerberos_when": [when.to_json() for when in kd.kerberos_when],
        "steps": list(kd.steps),
        "allowlist": _allowlist(kd.allowlist),
        "caps": {"schema_levels": caps.schema_levels, "pseudo_schema": caps.pseudo_schema, "profile": caps.profile, "discovery": caps.discovery},
    }


def export_schema() -> dict[str, Any]:
    return {"version": SCHEMA_VERSION, "kinds": {kind: _kind(kd) for kind, kd in REGISTRY.items()}}


def dumps() -> str:
    """提交进仓的固定格式：两格缩进、保留中文、末尾换行。"""
    return json.dumps(export_schema(), ensure_ascii=False, indent=2) + "\n"
