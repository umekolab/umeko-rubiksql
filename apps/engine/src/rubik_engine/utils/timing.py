"""毫秒计时。`elapsed_ms` 是对外契约里的常见字段，统一在这里算，避免各处手写 `int((monotonic() - t0) * 1000)`。"""

from __future__ import annotations

import time


class Stopwatch:
    """创建即开始；`.ms` 每次读取都返回到当前为止的整毫秒数。"""

    __slots__ = ("_started",)

    def __init__(self) -> None:
        self._started = time.monotonic()

    @property
    def ms(self) -> int:
        return int((time.monotonic() - self._started) * 1000)
