"""问答期的连接借还：有池的连接器（Hive）从池里借，其余每次开一个新 handle、还的时候 dispose。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["QueryLease", "borrow_query_handle", "close_query_pools"]


class QueryLease:
    def __init__(self, handle, release, discard=None):
        self.handle = handle
        self._release = release
        self._discard = discard

    def discard(self):
        if self._discard is not None:
            self._discard()

    def release(self):
        if self._release is not None:
            release, self._release = self._release, None
            release()


def borrow_query_handle(kind: str, connection: Mapping[str, Any], *, source_id, timeout_s, link=None, max_connections=4,
                        enabled=True, idle_s=300.0, cancelled=None, source_allowlist: tuple[str, ...] = ()) -> QueryLease:
    from .connectors import CONNECTORS
    from .handle import open_database

    if enabled:
        lease = CONNECTORS[kind].borrow(connection, source_id=source_id, timeout_s=timeout_s, link=link,
                                        max_connections=max_connections, idle_s=idle_s, cancelled=cancelled)
        if lease is not None:
            return lease
    handle = open_database(kind, connection, sqlite_path=connection.get("path"), timeout_s=timeout_s,
                           source_key=source_id, link=link, source_allowlist=source_allowlist,
                           **({"max_connections": max_connections} if kind == "elasticsearch" else {}))
    return QueryLease(handle, handle.dispose)


def close_query_pools() -> None:
    from .connectors import CONNECTORS

    for connector in CONNECTORS.values():
        connector.close_pools()
