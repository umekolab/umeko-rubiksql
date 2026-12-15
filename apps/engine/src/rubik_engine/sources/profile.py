"""连接画像：把加密保存的 ``connection`` 变成可以给管理员看的版本（0918-003 §3.1）。

规则：键名沿用 ``connection`` 的 snake_case；只列维度与当前活跃的字段，缺省值填实，管理员看到的是生效值；秘密只保留存在性
（``password_set`` / ``token_set`` / keytab 的大小与主体 / CA 的指纹与张数），原文永不出现；派生事实放 ``derived``。
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from .kinds import engine as rules
from .kinds.fields import field_endpoints
from .spec import SourceSpec, parse_keytab_principals

__all__ = ["connection_profile"]

_KEYTAB_PRINCIPALS_SHOWN = 5


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _ca_summary(pem: str) -> dict[str, Any]:
    count = pem.count("BEGIN CERTIFICATE")
    return {"certificates": max(count, 1), "fingerprint": hashlib.sha256(pem.encode("utf-8")).hexdigest()[:16]}


def _keytab_summary(b64: str) -> dict[str, Any]:
    import base64

    try:
        size = len(base64.b64decode(b64, validate=False))
    except (ValueError, TypeError):
        size = 0
    try:
        principals = sorted(parse_keytab_principals(b64))
    except Exception:  # noqa: BLE001 —— 画像不因坏 keytab 失败；接入校验已经拦过
        principals = []
    return {"bytes": size, "principals": principals[:_KEYTAB_PRINCIPALS_SHOWN], "principals_total": len(principals)}


def _kdc_source(connection: dict[str, Any]) -> str:
    if [x for x in (connection.get("krb_realm_kdc") or ()) if str(x).strip()]:
        return "config"
    mounted = os.environ.get("RUBIK_KRB5_CONF", "").strip()
    if mounted and Path(mounted).is_file():
        return "mounted_conf"
    return "dns_srv"


def _file_facts(path: str) -> dict[str, Any]:
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return {"exists": False, "bytes": None, "readable": False}
    return {"exists": p.is_file(), "bytes": int(st.st_size), "readable": os.access(p, os.R_OK)}


def connection_profile(spec: SourceSpec, *, default_timeout_s: float, uploaded: bool = False) -> dict[str, Any]:
    """脱敏、填实缺省值后的连接画像；``uploaded`` 表示 SQLite 文件来自上传件。

    由注册表派生：维度与活跃字段的生效值（``filled_defaults``），秘密只给存在性，证书与 keytab 给摘要。
    """
    kd = spec.kind_def
    c = dict(spec.connection)
    out: dict[str, Any] = {"kind": spec.kind}
    derived: dict[str, Any] = {"allowlist": list(spec.allowlist)}
    filled = rules.filled_defaults(kd, c)
    active = {f.key: f for f in rules.active_fields(kd, c)}
    if kd.get_dimension("auth") is None and kd.remote:
        out["auth"] = "password"  # 没有认证维度的远程类型都是账号口令
    for key, value in filled.items():
        f = active.get(key)
        if f is None:  # 维度
            out[key] = value
        elif f.type == "path":
            out[key] = str(value or "")
            out["uploaded"] = bool(uploaded)
            out["file"] = _file_facts(str(value or ""))
        elif key == "port":
            out["port"] = spec.port()
            out["port_default"] = _blank(c.get("port"))
        elif key == "tls":
            out["tls"] = spec.tls()
        elif f.type == "pem":
            # 按字段各自回显：ca_pem → ca、client_cert_pem → client_cert（张数与指纹）；私钥是秘密，只给 client_key_pem_set
            pem = str(value or "")
            if f.secret:
                out[f"{key}_set"] = bool(pem.strip())
            else:
                out[key.removesuffix("_pem")] = _ca_summary(pem) if pem.strip() else None
        elif f.type == "keytab":
            out[key] = _keytab_summary(str(value)) if not _blank(value) else None
        elif f.secret:
            out[f"{key}_set"] = not _blank(value)
        elif f.type == "host_port_list":
            try:
                pairs = [(e.host, e.port) for e in field_endpoints(f, value)]
            except Exception:  # noqa: BLE001 —— 旧行格式异常时退回原文拆分
                pairs = [(item.strip(), f.limits.get("default_port", 0)) for item in str(value or "").split(",") if item.strip()]
            derived[key] = [{"host": h, "port": p} for h, p in pairs]
            out[key] = ",".join(f"{h}:{p}" for h, p in pairs)
        elif f.type == "principal":
            principal = str(value or "").strip()
            out[key] = principal
            derived["realm"] = principal.rsplit("@", 1)[1] if "@" in principal else ""
            derived["kdc_source"] = _kdc_source(c)
        elif f.type == "service_principal":
            realm = str(c.get("krb_principal") or "").strip().rpartition("@")[2]
            out[key] = str(value or "").strip().replace("{realm}", realm)
            out[f"{key}_default"] = _blank(c.get(key))
        elif f.type == "host_list":
            out[key] = [str(x).strip() for x in (value or ()) if str(x).strip()]
        elif f.type in ("domain_realm_map", "kv_map", "realm_kdc_map"):
            out[key] = {str(k): str(v) for k, v in dict(value or {}).items()}
        elif key == "query_timeout_s":
            if not _blank(value):
                out[key] = int(value)
        elif key == "http_path":
            out[key] = str(value or "").strip().strip("/") or str(f.default)
        elif f.type == "text":
            out[key] = None if _blank(value) else str(value).strip()
        else:
            out[key] = value
    for key in (key for key, f in active.items() if f.type == "kv_map"):
        try:
            out[key] = {str(k).strip(): str(v) for k, v in dict(c.get(key) or {}).items()}
        except Exception:  # noqa: BLE001 —— 画像不因坏旧行失败
            pass
    timeout = c.get("query_timeout_s") if "query_timeout_s" in active else None
    if _blank(timeout):
        derived["timeout_s"], derived["timeout_source"] = float(default_timeout_s), "global"
    else:
        derived["timeout_s"], derived["timeout_source"] = float(int(timeout)), "source"
    out["derived"] = derived
    return out
