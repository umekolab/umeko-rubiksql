"""多地址轮换：正常请求在健康节点间轮流分摊，网络层失败换下一个，失败节点暂避一段时间。

哪些错误换节点：解析、TCP、TLS 失败，HTTP 502 / 503 / 504 / 429。401 / 403 / 400 / 404 不换——同一集群的
同一回答，换了也一样。不做嗅探（节点发布的地址常常不可达）。线程安全：一个 :class:`Nodes` 在同一数据源的所有连接间共享。
"""

from __future__ import annotations

import socket
import ssl
import threading
import time
from collections.abc import Callable, Sequence
from typing import Generic, TypeVar

from .errors import ConnectError

__all__ = ["AllNodesFailed", "Nodes", "should_switch"]

Node = tuple[str, int]
T = TypeVar("T")
_SWITCH_STATUS = frozenset({429, 502, 503, 504})
AVOID_S = 30.0


def _status(exc: BaseException) -> int | None:
    for attr in ("status", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


def should_switch(exc: BaseException) -> bool:
    """这个错误是不是「这个节点不行，换一个试试」。沿异常链找。"""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status = _status(current)
        if status is not None:
            return status in _SWITCH_STATUS
        if isinstance(current, (socket.gaierror, ConnectionError, TimeoutError, ssl.SSLError)):
            return True
        name = type(current).__name__
        if name in {"ConnectionError", "ConnectTimeout", "SSLError", "NewConnectionError", "MaxRetryError", "NameResolutionError"}:
            return True
        current = current.__cause__ or current.__context__
    return False


class AllNodesFailed(ConnectError):
    """全部节点都在网络层失败；``attempts`` 是 (节点, 错误) 列表，message 列出每个节点的错误。"""

    def __init__(self, attempts: list[tuple[Node, BaseException]]):
        self.attempts = attempts
        lines = "；".join(f"{host}:{port} {' '.join(str(error).split())[:200] or type(error).__name__}" for (host, port), error in attempts)
        super().__init__(f"{len(attempts)} 个节点都连不上：{lines}")


class Nodes(Generic[T]):
    def __init__(self, nodes: Sequence[Node], *, avoid_s: float = AVOID_S, clock: Callable[[], float] = time.monotonic):
        if not nodes:
            raise ValueError("至少需要一个节点")
        self.nodes: tuple[Node, ...] = tuple(nodes)
        self.avoid_s = avoid_s
        self._clock = clock
        self._lock = threading.Lock()
        self._cursor = 0
        self._avoid_until: dict[Node, float] = {}

    def _ordered_locked(self, start: int) -> list[Node]:
        now = self._clock()
        rotated = list(self.nodes[start:] + self.nodes[:start])
        fresh = [n for n in rotated if self._avoid_until.get(n, 0.0) <= now]
        return fresh + [n for n in rotated if n not in fresh]

    def order(self) -> list[Node]:
        """当前尝试顺序：从轮询游标起，健康节点优先，暂避中的排到最后（全部暂避时仍然都试）。"""
        with self._lock:
            return self._ordered_locked(self._cursor)

    def _next_order(self) -> tuple[list[Node], int, int]:
        """为一次新请求取节点顺序，并将轮询游标推进到首个健康候选节点的下一位。"""
        with self._lock:
            prev = self._cursor
            ordered = self._ordered_locked(prev)
            nxt = (self.nodes.index(ordered[0]) + 1) % len(self.nodes)
            self._cursor = nxt
            return ordered, prev, nxt

    def _restore_cursor(self, prev: int, expected: int) -> None:
        with self._lock:
            if self._cursor == expected:
                self._cursor = prev

    def succeeded(self, node: Node) -> None:
        with self._lock:
            self._avoid_until.pop(node, None)

    def failed(self, node: Node) -> None:
        with self._lock:
            self._avoid_until[node] = self._clock() + self.avoid_s

    def run(self, attempt: Callable[[Node], T], *, on_switch: Callable[[Node, BaseException], None] | None = None,
            should_try_next: Callable[[BaseException], bool] = should_switch,
            should_advance: Callable[[T], bool] | None = None) -> T:
        """按轮询顺序依次对节点调 ``attempt``；换节点的错误记下来试下一个，别的错误原样抛出；全失败抛 :class:`AllNodesFailed`。"""
        attempts: list[tuple[Node, BaseException]] = []
        ordered, prev_cursor, next_cursor = self._next_order()
        for node in ordered:
            try:
                result = attempt(node)
            except Exception as exc:
                if not should_try_next(exc):
                    self._restore_cursor(prev_cursor, next_cursor)
                    raise
                self.failed(node)
                attempts.append((node, exc))
                if on_switch is not None:
                    on_switch(node, exc)
                continue
            self.succeeded(node)
            if should_advance is not None and not should_advance(result):
                self._restore_cursor(prev_cursor, next_cursor)
            return result
        self._restore_cursor(prev_cursor, next_cursor)
        if len(attempts) == 1:
            raise attempts[0][1]
        raise AllNodesFailed(attempts)
