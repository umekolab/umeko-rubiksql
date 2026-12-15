"""来源库（客户业务库）的 HB 接触面：``sources/`` 包唯一碰 HeavenBase 的地方。

- ``connectors/``：每种类型一个连接器（物化证书、建鉴权、登记运行时、翻译成 ``hb.Database(...)`` 关键字、真分步测试、
  错误归类）；``open_database`` 只做「找连接器 → prepare → hb_config → hb.Database」。
- ``net/``：与协议无关的连接件（步骤、TLS 三档校验、证书、Kerberos、HTTP 鉴权与会话、多节点轮换）。
- ``hive/``：只剩 Hive 协议（Thrift、SASL、HttpTransport、ZK 发现、游标、方言、问答连接池）。
- 只读与超时落在 SQLAlchemy 引擎事件上（``guard``），构建暂停在 ``pause``；不给 HB 对象挂私有属性。
"""


from __future__ import annotations

from .config import DatabaseOpenError
from .handle import DatabaseHandle, RawResult, open_database
from .net.errors import ConnectError
from .net.steps import StepFailure, StepRecorder
from .query_pool import close_query_pools

__all__ = ["ConnectError", "DatabaseHandle", "DatabaseOpenError", "RawResult", "StepFailure", "StepRecorder", "close_query_pools", "open_database"]
