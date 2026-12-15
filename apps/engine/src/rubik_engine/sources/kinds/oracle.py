"""Oracle：只接受 service_name；protocol 缺省 TCPS（2484），选 tcp 走 1521。名字区分大小写。"""

from __future__ import annotations

import re
from typing import Any

from .fields import default_name, host, ident, port
from .model import AllowlistStyle, Capabilities, Choice, Dimension, FieldDef, KindDef, PortRule, SqlTraits, on

__all__ = ["KIND"]

_SERVICE_RE = re.compile(r"^[A-Za-z0-9_.$#\-]+$")


def _service_valid(value: Any, _label: str) -> str | None:
    if _SERVICE_RE.match(str(value).strip()):
        return None
    return "Oracle 只接受 service_name（字母、数字、_ . $ # -），不接受 SID、TNS 别名或描述符"


KIND = KindDef(
    kind="oracle",
    label="Oracle",
    family="relational",
    remote=True,
    dimensions=(Dimension("protocol", (Choice("tcps"), Choice("tcp")), "tcps"),),
    fields=(host(), port(), FieldDef("service_name", "text", required=True, valid=_service_valid), ident("username", required=True),
            FieldDef("password", "secret", required=True, secret=True, label="口令")),
    port=PortRule(2484, by=((on(protocol="tcp"), 1521),)),
    sql=SqlTraits(sqlglot_dialect="oracle", identifier_quote='"', core_identifier_dialect="oracle", scope_provider="oracle",
                  case_insensitive_names=False, identifier_case='upper', ascii_bare_identifiers=False, limit_style="fetch_first",
                  explain_prefix=None),
    caps=Capabilities(schema_levels=1, sample="sample_clause", statistics=True, change_signals=True),
    allowlist=AllowlistStyle(levels=1, case_sensitive=True),
    steps=("resolve", "tcp", "tls", "handshake", "session", "database", "scope"),
    tls_when=on(protocol="tcps"),
    target=lambda v, p, _tls: f"{str(v.get('host') or '').strip()}:{p}/{v.get('service_name') or ''}",
    default_name=default_name,
)
