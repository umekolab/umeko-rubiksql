"""HeavenBase 进程默认 Context 的一次性初始化。"""

from __future__ import annotations

import threading
import warnings

_READY = False
_LOCK = threading.Lock()


def ensure_context() -> None:
    """索引 HB 内置模块（新 HOME 必须显式做一次），幂等。"""
    global _READY
    with _LOCK:
        if _READY:
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import heavenbase as hb
            from rubiksql_hb.query_policy import disable_python_queries

            disable_python_queries(hb.DEFAULT_CONTEXT.config)
            hb.DEFAULT_CONTEXT.modules().setup()
        _READY = True
