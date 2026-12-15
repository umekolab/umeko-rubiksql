"""Read source identity as observations, without changing SQL or session settings."""
from __future__ import annotations

from typing import Any


def empty_source_info(status: str = "not_observed") -> dict[str, Any]:
    return {"product": None, "version": None, "sql_modes": {"server": None, "session": None},
            "status": status, "observation_scope": "initial_connection_session",
            "note": "Source observation at this handle's first connection; pooled queries may use another session. SQL modes are information, not SQL-generation rules."}


def read_source_info(kind: str, dbapi_connection: Any) -> dict[str, Any]:
    """Use one constant read-only metadata query on the connecting DBAPI session.

    Unsupported metadata remains unavailable. Driver exceptions are neither
    exposed nor retried, and no SET or connection retry is performed here.
    """
    from .connectors import CONNECTORS

    result = empty_source_info("unavailable")
    connector = CONNECTORS.get(kind)
    query = connector.source_info_sql if connector is not None else None
    if query is None:
        return result
    cursor = None
    try:
        cursor = dbapi_connection.cursor()
        cursor.execute(query)
        row = cursor.fetchone()
        if not row or row[0] is None:
            return result
        # 身份查询与解析由各类型的连接器给（MySQL 兼容服务端还要认产品、带 SQL mode）
        result.update(connector.parse_source_info(row), status="observed")
    except Exception:
        # Metadata support varies across compatible servers. Do not turn this
        # optional observation into a connection failure or a model repair loop.
        result = empty_source_info("unavailable")
    finally:
        if cursor is not None:
            try:
                cursor.close()
            except Exception:
                pass
    return result
