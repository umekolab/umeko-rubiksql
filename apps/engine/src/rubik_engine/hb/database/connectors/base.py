"""连接器协议：一种类型的「实现」——物化证书、建鉴权、登记运行时、翻译成 HB 配置、真分步测试、归类错误。

类型的「声明」（字段、条件、端口、能力位）在 ``sources/kinds/``，按 kind 字符串对上。``open_database`` 只做
「找连接器 → prepare → hb_config → hb.Database」，不认识任何具体类型。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from ..net.errors import GENERIC, FailureKind, driver_error_kind, without_driver_labels
from ..net.steps import NullRecorder, StepFailure, StepRecorder
from ..refs import RUNTIMES

if TYPE_CHECKING:
    from ....sources.kinds.model import KindDef
    from ..handle import DatabaseHandle
    from ..net.http_auth import HttpAuth
    from ..net.tls import TlsOptions
    from ..query_pool import QueryLease

__all__ = ["BaseConnector", "Connector", "FailureKind", "LoadProbe", "OpenContext", "Prepared", "ProbeResult"]


@dataclass(frozen=True, slots=True)
class OpenContext:
    kind: str
    kd: KindDef
    connection: Mapping[str, Any]
    timeout_s: float
    #: 数据源 id；连接测试按凭据指纹（对全部 secret 字段取）
    source_key: str
    #: 问答期是 NullRecorder
    steps: StepRecorder
    build: bool
    sqlite_path: str | None = None
    source_allowlist: tuple[str, ...] = ()

    @property
    def recording(self) -> bool:
        """这次打开是不是连接测试（要如实记步骤）。"""
        return not isinstance(self.steps, NullRecorder)


@dataclass(slots=True)
class Prepared:
    tls: TlsOptions | None = None
    http_auth: HttpAuth | None = None
    #: 在 ``refs.RUNTIMES`` 里登记的运行时（hive、trino、es）
    runtime_ref: str | None = None
    runtime: Any = None
    #: 脱敏用
    secrets: tuple[str, ...] = ()
    #: 连接器改过的 SQL 超时（Hive 的 query_timeout_s）；None = 用调用方给的
    timeout_s: float | None = None


@dataclass(frozen=True, slots=True)
class ProbeResult:
    """真分步测试建连之后的回显。步骤本身记在 ``OpenContext.steps`` 里，范围检查由目录服务接着记。"""

    #: 回显给界面：hive 的发现结果；es 的版本、发行版、风味、证据
    server: Mapping[str, Any] = field(default_factory=dict)
    #: 要写回连接的非秘密键（es 的 sql_flavor_resolved）
    connection_updates: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LoadProbe:
    """构建期负载探测怎么做（``knowledge/load_throttle.DedicatedProbe``）。连接器返回 None = 不探测。"""

    #: 测往返耗时的语句
    sql: str = "SELECT 1"
    #: 再读一个「正在跑的语句数」：结果一行 (名字, 值)；None = 只看耗时
    threads_sql: str | None = None
    #: DB-API 连接有 ``call_timeout``（毫秒），探测连接设成探测上限
    call_timeout: bool = False
    #: 探测连接的连接参数改写：(连接, 探测上限秒) → 新连接；None = 原样
    connection: Callable[[Mapping[str, Any], float], dict[str, Any]] | None = None
    #: 探测提供服务端连接限额与当前连接数，用于构建并发的环境上限。
    connection_ceiling: bool = False


class Connector(Protocol):
    kind: str
    #: 构建会话的 SQL 是否加 ``/* RubikSQL build */`` 注释（Hive 用 hive.query.name，不能加）
    build_comment: bool
    #: 本驱动的错误码（正则片段），按失败类别；与 ``net.errors.GENERIC`` 合起来用
    error_codes: Mapping[str, str]
    #: 本驱动的 DB-API 异常类名（异常类型失传时仍能认出是源库错误）
    error_names: frozenset[str]
    #: 第一次建连时读一次的身份查询（只读常量语句，结果是产品与版本）；None = 不读
    source_info_sql: str | None
    #: 不可用的关系逐项跳过；名称容量也逐项检查，避免一项失败中断其余关系。
    skip_unavailable_relations: bool
    #: 读取列时交给驱动的附加参数，例如同时确认数据读取权限。
    column_reflection_options: Mapping[str, Any]

    def prepare(self, ctx: OpenContext) -> Prepared: ...
    def parse_source_info(self, row: Sequence[Any]) -> dict[str, Any]: ...
    def hb_config(self, ctx: OpenContext, p: Prepared) -> dict[str, Any]: ...
    def tag_build(self, config: dict[str, Any]) -> None: ...
    def install_guard(self, engine: Any, timeout_s: float, p: Prepared) -> Any | None: ...
    def probe(self, handle: DatabaseHandle) -> ProbeResult | None: ...
    def cancel(self, handle: DatabaseHandle) -> bool: ...
    def classify_error(self, exc: BaseException) -> FailureKind: ...
    def release(self, p: Prepared) -> None: ...
    def borrow(self, connection: Mapping[str, Any], **kwargs: Any) -> QueryLease | None: ...
    def close_pools(self) -> None: ...
    def list_relations(self, inspector: Any, schema: str, rules: list[Any]) -> tuple[list[str], list[str]]: ...
    def runtime_facts(self, source_id: str, connection: Mapping[str, Any]) -> dict[str, Any] | None: ...
    def load_probe(self) -> LoadProbe | None: ...
    def change_signals(self, reader: Any, name: str, schema: str | None) -> None: ...
    def execution_handle(self, source: Any) -> Any | None: ...
    def before_check(self, connection: Mapping[str, Any]) -> None: ...
    def forget_source(self, source_id: str) -> None: ...


_STEP_KIND: dict[str, FailureKind] = {"discover": "network", "resolve": "network", "tcp": "network", "tls": "tls",
                                      "ticket": "auth", "handshake": "auth", "sql": "endpoint", "database": "database",
                                      "scope": "permission"}
_ORDER: tuple[FailureKind, ...] = ("timeout", "auth", "permission", "database", "tls", "network")


def _chain(exc: BaseException) -> list[BaseException]:
    out: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        out.append(current)
        current = current.__cause__ or current.__context__
    return out


class BaseConnector:
    """缺省实现：没有运行时、没有守卫、黑盒驱动（不分步）、借还就是开一个新 handle。"""

    kind: str = ""
    build_comment: bool = False
    error_codes: Mapping[str, str] = {}
    error_names: frozenset[str] = frozenset()
    source_info_sql: str | None = None
    skip_unavailable_relations: bool = False
    column_reflection_options: Mapping[str, Any] = {}
    #: ``parse_source_info`` 缺省给的产品名
    source_product: str | None = None

    def parse_source_info(self, row: Sequence[Any]) -> dict[str, Any]:
        """身份查询的第一行 → ``{product, version, …}``（多出的键原样并进 source_info）。"""
        return {"product": self.source_product, "version": str(row[0])[:1000]}

    def prepare(self, ctx: OpenContext) -> Prepared:
        from ..config import secret_values

        return Prepared(secrets=secret_values(ctx.kd, ctx.connection))

    def hb_config(self, ctx: OpenContext, p: Prepared) -> dict[str, Any]:
        raise NotImplementedError

    def tag_build(self, config: dict[str, Any]) -> None:
        return None

    def install_guard(self, engine: Any, timeout_s: float, p: Prepared) -> Any | None:
        return None

    def probe(self, handle: DatabaseHandle) -> ProbeResult | None:
        return None

    def cancel(self, handle: DatabaseHandle) -> bool:
        return False

    def classify_error(self, exc: BaseException) -> FailureKind:
        """先看原生错误码，再看已记录的步骤和错误文本。"""
        if kind := driver_error_kind(exc):
            return kind
        chain = _chain(exc)
        for error in chain:
            if isinstance(error, StepFailure) and error.step in _STEP_KIND:
                return _STEP_KIND[error.step]
        message = without_driver_labels(" | ".join(str(error) for error in chain))
        for kind in _ORDER:
            pattern = "|".join(part for part in (GENERIC.get(kind), self.error_codes.get(kind)) if part)
            if pattern and re.search(pattern, message, re.IGNORECASE):
                return kind
        if any(isinstance(error, TimeoutError) for error in chain):
            return "timeout"
        if any(isinstance(error, OSError) for error in chain):
            return "network"
        return "unknown"

    def release(self, p: Prepared) -> None:
        RUNTIMES.unregister(p.runtime_ref)
        p.runtime_ref = None

    def borrow(self, connection: Mapping[str, Any], **kwargs: Any) -> QueryLease | None:
        return None

    def close_pools(self) -> None:
        """进程退出时关掉自己的连接池（有池的连接器覆盖）。"""
        return None

    def list_relations(self, inspector: Any, schema: str, rules: list[Any]) -> tuple[list[str], list[str]]:
        """一个 schema（反射名）下的表名与视图名；``rules`` 是这个 schema 的白名单规则，连接器可以下推（Hive SHOW TABLES LIKE）。"""
        return self._list(inspector, schema, {})

    @staticmethod
    def _list(inspector: Any, schema: str, extra: dict[str, Any]) -> tuple[list[str], list[str]]:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tables = list(inspector.get_table_names(schema=schema, **extra))
            try:
                views = list(inspector.get_view_names(schema=schema, **extra))
            except NotImplementedError:
                views = []
        return tables, views

    def runtime_facts(self, source_id: str, connection: Mapping[str, Any]) -> dict[str, Any] | None:
        """详情页的进程内现场：用到 Kerberos 就报票据状态。"""
        from ....sources import kinds
        from ..net import kerberos

        if not kinds.uses_kerberos(self.kind, connection):
            return None
        status = kerberos.ticket_status(source_id)
        if status is not None:
            ticket = {"principal": status.principal, "expires_at": status.expires_at, "acquired_at": status.acquired_at,
                      "error": status.error, "error_at": status.error_at}
        else:
            ticket = {"principal": str(connection.get("krb_principal") or ""), "expires_at": None, "acquired_at": None,
                      "error": None, "error_at": None}
        return {"ticket": ticket}

    def load_probe(self) -> LoadProbe | None:
        """构建期负载探测；缺省不探测。"""
        return None

    def change_signals(self, reader: Any, name: str, schema: str | None) -> None:
        """读一张表的变化信号（``sources.change_signals.SignalReader``）；缺省没有变化信号。"""
        reader.missing.append("unsupported_source_kind")

    def execution_handle(self, source: Any) -> Any | None:
        """问答执行 SQL 的专用句柄（每条语句借还会话）；None = 用 ``borrow`` 借一个句柄用到底。"""
        return None

    def before_check(self, connection: Mapping[str, Any]) -> None:
        """管理员点「检查」之前：丢掉会让体检不如实的进程内缓存（发现结果）。缺省什么都不做。"""
        return None

    def forget_source(self, source_id: str) -> None:
        """删源或换连接时清掉按源 id 留下的现场：票据、客户端证书（幂等）。"""
        from ..net import certs, kerberos

        kerberos.forget(source_id)
        certs.forget_client_cert(source_id)

