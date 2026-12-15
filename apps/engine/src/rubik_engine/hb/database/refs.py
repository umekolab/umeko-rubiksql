"""运行时注册表：``rubik_ref`` → 运行时对象（Hive 的连接流程、Trino 的会话工厂、ES 的节点与鉴权）。

HB 配置与 SQLAlchemy URL 里只放一个不透明的 ``rubik_ref``；凭据、步骤记录器与 Kerberos 绑定都在进程内，不进 URL、
不进 HB 配置。驱动在建连时凭 ref 取回运行时。
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from typing import Any

__all__ = ["RUNTIMES", "RuntimeRegistry"]


class RuntimeRegistry:
    def __init__(self) -> None:
        self._items: dict[str, Any] = {}
        self._lock = threading.Lock()

    def register(self, runtime: Any) -> str:
        ref = uuid.uuid4().hex
        with self._lock:
            self._items[ref] = runtime
        return ref

    def unregister(self, ref: str | None) -> None:
        if ref is None:
            return
        with self._lock:
            self._items.pop(ref, None)

    def get(self, ref: str, missing: Callable[[], BaseException]) -> Any:
        """取回运行时；已释放时抛 ``missing()``（各驱动自己的 DB-API 异常）。"""
        with self._lock:
            runtime = self._items.get(ref)
        if runtime is None:
            raise missing()
        return runtime

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


RUNTIMES = RuntimeRegistry()
