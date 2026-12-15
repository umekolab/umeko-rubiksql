"""MySQL：账号口令直连；暂停靠另开连接 KILL QUERY。"""

from __future__ import annotations

from .fields import default_name, host, ident, port
from .model import AllowlistStyle, Capabilities, FieldDef, KindDef, PortRule, SqlTraits

__all__ = ["KIND"]

KIND = KindDef(
    kind="mysql",
    label="MySQL",
    family="relational",
    remote=True,
    fields=(host(), port(), ident("database", required=True), ident("username", required=True),
            FieldDef("password", "secret", required=True, secret=True, label="口令")),
    port=PortRule(3306),
    sql=SqlTraits(sqlglot_dialect="mysql", identifier_quote="`", core_identifier_dialect="hive", scope_provider="hive",
                  case_insensitive_names=False, identifier_case='mysql-server', ascii_bare_identifiers=False, limit_style="limit",
                  explain_prefix="EXPLAIN FORMAT=JSON "),
    caps=Capabilities(schema_levels=1, statistics=True, pause="kill_query", change_signals=True),
    allowlist=AllowlistStyle(levels=1, case_sensitive=True),
    steps=("resolve", "tcp", "handshake", "session", "database", "scope"),
    target=lambda v, p, _tls: f"{str(v.get('host') or '').strip()}:{p}/{v.get('database') or ''}",
    default_name=default_name,
)
