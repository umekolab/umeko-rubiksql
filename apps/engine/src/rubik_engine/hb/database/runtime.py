"""引擎数据目录下的运行时子目录（证书、Kerberos）。

``RUBIK_DATA_DIR`` 由进程入口 ``__main__`` 设好；测试或脚本里没有时退到 ``./data``。
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["runtime_dir"]


def runtime_dir() -> Path:
    return Path(os.environ.get("RUBIK_DATA_DIR", "./data")).resolve()
