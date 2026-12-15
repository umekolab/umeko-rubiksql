"""产品侧给知识核心的方言特性（``rubiksql_hb.dialect_traits``）：核心按 SQLAlchemy 方言名查，未注册的方言走原分支。

每种需要特性的数据源一个模块；``install()`` 幂等，由对应适配器的注册入口调用（ES：``elasticsearch.ensure_registered``）。
"""

from __future__ import annotations

__all__ = ["install"]


def install() -> None:
    from . import elasticsearch

    elasticsearch.install()
