"""``DatabaseHandle``：对 ``heavenbase.Database`` 的薄封装，暴露 sources 包需要的全部能力；``open_database`` 是唯一入口。

脱敏用的 secret、超时预算都放在 handle 自己的字段上。独占查询使用 HB 现有的 resource identity 隔离引擎缓存。
"""

from __future__ import annotations

import threading
import time
import warnings
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from sqlalchemy import event
from sqlalchemy.engine import Engine

from ..context import ensure_context
from .config import DatabaseOpenError
from .connectors import CONNECTORS, Connector, OpenContext, Prepared
from .guard import EngineGuard
from .net.steps import NullRecorder, StepFailure, StepRecorder
from .source_info import empty_source_info

if TYPE_CHECKING:
    from ...sources.kinds.model import KindDef

#: 连接观测回调（0918-003 §3.2）：``link(ok, stage=, error=, node=)``。成功在第一次真正建连后报一次；
#: 失败只在「从未成功建连就出错」时报（这条规则把连不上与 SQL 错分开），``stage`` 只有 Hive 能给（StepFailure），其余留给上层猜。
LinkObserver = Callable[..., None]


@dataclass(slots=True)
class RawResult:
    """``DatabaseHandle.execute`` 的原始结果：值未做任何渲染，行数最多 ``max_rows``。"""

    columns: list[str]
    rows: list[dict[str, Any]]
    truncated: bool
    error: BaseException | None
    #: 是否由引擎自己的超时守卫中止（SQLite CPU 预算 / Oracle call_timeout）。远端语句超时由 diagnostics 按错误码识别。
    timed_out: bool = False
    elapsed_ms: int = 0


class DatabaseHandle:
    """对 ``heavenbase.Database`` 的薄封装，暴露 sources 包需要的全部能力。"""

    def __init__(
        self,
        database: Any,
        *,
        kd: KindDef,
        connection: Mapping[str, Any],
        prepared: Prepared,
        connector: Connector,
        timeout_s: float,
        link: LinkObserver | None = None,
    ) -> None:
        self._database = database
        self.kd = kd
        self.connection = connection
        self.prepared = prepared
        self.connector = connector
        self.secrets: tuple[str, ...] = prepared.secrets
        self.timeout_s = timeout_s
        self._link = link
        #: 本 handle 是否已经真正建连过一次（pool connect 事件）；失败报告只看它
        self._connected = False
        self._link_reported = False
        self._unlisten_connect: Callable[[], None] | None = None
        self.dialect: str = str(database.dialect)
        from ...sources.kinds.engine import resolve

        self.sqlglot_dialect: str = resolve(kd.sql.sqlglot_dialect, connection)
        self._guard: EngineGuard | None = None
        self.source_info: dict[str, Any] = empty_source_info()
        self._unlisten_source_info: Callable[[], None] | None = None
        # Ordinary SQL retains native source timeouts. Short value probes enter
        # statement_timeout explicitly and require confirmed cancellation.
        self._database._rubiksql_statement_timeout = partial(self.statement_timeout, require_cancel=False)

    def statement_timeout(self, seconds, *, require_cancel=True):
        from .query_deadline import statement_timeout

        return statement_timeout(self, seconds, require_cancel=require_cancel)

    def _watch_source_info(self) -> None:
        """Observe the first real session, including an already pooled connection."""
        from .source_info import read_source_info

        engine = self.engine
        lock = threading.Lock()
        observed = False

        def checkout(dbapi_connection, _record, _proxy):
            nonlocal observed
            with lock:
                if observed:
                    return
                observed = True
                data = read_source_info(self.kind, dbapi_connection)
                def redact(value):
                    if isinstance(value, str):
                        for secret in self.secrets:
                            value = value.replace(secret, "<redacted>")
                        return value
                    if isinstance(value, dict):
                        return {key: redact(item) for key, item in value.items()}
                    if isinstance(value, list):
                        return [redact(item) for item in value]
                    return value
                self.source_info = redact(data)

        event.listen(engine, "checkout", checkout)
        def remove():
            event.remove(engine, "checkout", checkout)
        self._unlisten_source_info = remove

    def ensure_source_info(self) -> dict[str, Any]:
        """Observe identity before schema reaches the model, without executing user SQL."""
        if self.source_info.get("status") == "not_observed":
            with self.engine.connect():
                pass  # The first checkout records metadata once.
        return self.source_info

    @property
    def kind(self) -> str:
        return self.kd.kind

    @property
    def runtime(self) -> Any:
        """连接器登记的运行时（Hive 的连接流程：发现结果、票据、截止时间）；没有为 None。"""
        return self.prepared.runtime

    @property
    def node(self) -> str | None:
        """实际连上的节点 ``host:port``（经发现或多节点轮换时才有意义）。"""
        last = getattr(self.runtime, "last_node", None)
        return f"{last['host']}:{last['port']}" if last else None

    def _watch_connect(self) -> None:
        """订阅 Engine 的 pool connect 事件：第一次真正建连成功时标记并向观测者报一次成功。"""
        engine = self._database.engine

        def on_connect(_dbapi_conn, _record):
            self._connected = True
            if self._link is not None and not self._link_reported:
                self._link_reported = True
                try:
                    self._link(True, stage=None, error=None, node=self.node)
                except Exception:  # noqa: BLE001 —— 观测不得影响连接
                    pass

        event.listen(engine, "connect", on_connect)

        def remove() -> None:
            try:
                event.remove(engine, "connect", on_connect)
            except Exception:  # noqa: BLE001
                pass

        self._unlisten_connect = remove

    @property
    def connected(self) -> bool:
        """本 handle 是否真正建连过一次（只在给了 ``link`` 时跟踪）。"""
        return self._connected

    def note_failure(self, error: BaseException | str) -> None:
        """核心 SQL 工具不经 ``execute``、把错误当结果返回时，由调用方在这里补报：规则同 ``execute``——从未成功建连就出错才算连接失败。"""
        self._report_link_failure(error)

    def _report_link_failure(self, exc: BaseException | str) -> None:
        """从未成功建连就出错：这是连接失败，不是 SQL 错；只报一次。"""
        if self._link is None or self._connected or self._link_reported:
            return
        self._link_reported = True
        stage: str | None = None
        current: BaseException | None = exc if isinstance(exc, BaseException) else None
        seen: set[int] = set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            if isinstance(current, StepFailure):
                stage = current.step
                break
            current = current.__cause__ or current.__context__
        from ...sources.redact import public_error, redact

        text = public_error(exc, self.secrets, max_chars=300) if isinstance(exc, BaseException) else redact(str(exc), self.secrets)[:300]
        try:
            self._link(False, stage=stage, error=text, node=None)
        except Exception:  # noqa: BLE001
            pass

    @property
    def facade(self) -> Any:
        """Caller-owned HB facade for the restored core; credentials stay on the handle."""
        return self._database

    @property
    def engine(self) -> Engine:
        """底层 SQLAlchemy Engine，供内省（``sqlalchemy.inspect``）使用。"""
        return self._database.engine

    def is_readonly(self, sql: str) -> bool:
        from heavenbase.database.readonly import is_sql_readonly

        return bool(is_sql_readonly(sql, dialect=self.dialect, dialect_spec=self._database.dialect_spec))

    def execute(self, sql: str, *, max_rows: int) -> RawResult:
        """流式执行一条已通过守卫的只读 SQL，最多取 ``max_rows + 1`` 行（多出的一行只用来判定截断）。"""
        import sqlalchemy as sa

        if max_rows < 0:
            raise ValueError("max_rows 不能为负")
        # PostgreSQL cannot DECLARE a server cursor FOR EXPLAIN. Plans are
        # bounded metadata; use a regular cursor while retaining the row cap
        # and the same readonly/timeout path. Data SELECTs still stream.
        stream = re.match(r"\s*EXPLAIN\b", sql, re.IGNORECASE) is None
        query = sa.text(sql).execution_options(stream_results=stream, max_row_buffer=max_rows + 1)
        guard = self._guard
        if guard is not None:
            guard.begin(self.timeout_s)
        started = time.perf_counter()
        response: Any = None
        columns: list[str] = []
        rows: list[dict[str, Any]] = []
        truncated = False
        error: BaseException | None = None
        try:
            response = self._database.execute(query, readonly=True, safe=True)
            if not response.ok:
                error = response.exception or RuntimeError(response.error_message or response.error_type or "query failed")
            else:
                columns = [str(name) for name in response.columns]
                iterator = iter(response)
                for _ in range(max_rows + 1):
                    try:
                        row = next(iterator)
                    except StopIteration:
                        break
                    if len(rows) == max_rows:
                        truncated = True
                        break
                    rows.append(dict(row))
        except BaseException as exc:  # noqa: BLE001 —— 驱动异常可能在惰性消费时才出现，统一收进 error
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            error = exc
            self._report_link_failure(exc)
        finally:
            # HB 的迭代器析构会抽干游标；必须在本帧显式 close，避免一个小上限仍然拉取百万行。
            if response is not None:
                try:
                    response.close()
                except Exception:  # noqa: BLE001
                    pass
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        timed_out = False
        if guard is not None:
            timed_out = guard.fired()
            guard.end()
        return RawResult(columns=columns, rows=rows, truncated=truncated, error=error, timed_out=timed_out, elapsed_ms=elapsed_ms)

    def listen_statements(self, callback: Callable[[str, bool, int], None]) -> Callable[[], None]:
        """订阅本 Engine 上每条语句的开始 / 结束：``callback(summary, started, elapsed_ms)``。

        摘要已合并空白、截到 120 字并按本 handle 的 secret 脱敏，可直接对外。Engine 在同一来源的 handle 之间共享，
        所以返回一个解除函数，调用方在自己的生命周期结束时必须调用它。
        """
        from ...knowledge.activity import summarize_sql
        from ...sources.redact import redact

        engine = self._database.engine
        secrets = self.secrets

        def before(_conn, _cursor, statement, _params, context, _executemany):
            if context is not None:
                context._rubik_started = time.perf_counter()
            callback(redact(summarize_sql(statement), secrets), True, 0)

        def after(_conn, _cursor, statement, _params, context, _executemany):
            started = getattr(context, "_rubik_started", None) if context is not None else None
            elapsed = int((time.perf_counter() - started) * 1000) if started else 0
            callback(redact(summarize_sql(statement), secrets), False, elapsed)

        def failed(error_context):
            context = error_context.execution_context
            started = getattr(context, "_rubik_started", None)
            if started is not None:
                elapsed = int((time.perf_counter() - started) * 1000)
                callback(redact(summarize_sql(error_context.statement or "SQL"), secrets), False, elapsed)

        event.listen(engine, "before_cursor_execute", before)
        event.listen(engine, "after_cursor_execute", after)
        event.listen(engine, "handle_error", failed)

        def remove() -> None:
            for name, fn in (("before_cursor_execute", before), ("after_cursor_execute", after), ("handle_error", failed)):
                try:
                    event.remove(engine, name, fn)
                except Exception:  # noqa: BLE001 —— 已经解除或 Engine 已 dispose
                    pass

        return remove

    def listen_pool_wait(self, callback: Callable[[dict], None]) -> Callable[[], None]:
        """Observe the pool's queue get, excluding driver connect/authentication.

        QueuePool delegates its actual acquisition wait to this queue. Other
        pool implementations explicitly report that this split is unavailable.
        The original get receives exactly its original arguments and exceptions.
        """
        queue = getattr(self.engine.pool, "_pool", None)
        original = getattr(queue, "get", None)
        def report(data):
            try:
                callback(data)
            except Exception:
                pass
        if original is None:
            report({"applicable": False, "pool": type(self.engine.pool).__name__})
            return lambda: None
        def measured(*args, **kwargs):
            started, clock = time.time(), time.perf_counter()
            error = None
            try:
                return original(*args, **kwargs)
            except BaseException as exc:
                # Empty non-blocking probes are normal pool control flow.
                error = type(exc).__name__
                raise
            finally:
                report({"applicable": True, "started": started, "ended": time.time(),
                        "seconds": time.perf_counter() - clock, "error": error,
                        "blocking": bool(args[0] if args else kwargs.get("block", True))})
        try:
            queue.get = measured
        except Exception:
            report({"applicable": None, "recorded": False, "pool": type(self.engine.pool).__name__})
            return lambda: None
        report({"applicable": True, "recorded": True, "pool": type(self.engine.pool).__name__})
        def remove():
            if getattr(queue, "get", None) is measured:
                try:
                    queue.get = original
                except Exception:
                    pass
        return remove

    def dispose(self) -> None:
        """关闭本来源的池内连接（SQLAlchemy ``Engine.dispose``）。

        不调 ``heavenbase.Database.dispose()``：它会把注册表里这个 spec 的引擎标记为永久废弃，同一来源的其他 handle
        随后全部报 "Engine has been disposed"。
        """
        if self._unlisten_connect is not None:
            self._unlisten_connect()
            self._unlisten_connect = None
        if self._unlisten_source_info is not None:
            self._unlisten_source_info()
            self._unlisten_source_info = None
        try:
            self._database.engine.dispose()
        except Exception:  # noqa: BLE001
            pass
        self.connector.release(self.prepared)



def open_database(
    kind: str,
    connection: Mapping[str, Any],
    *,
    sqlite_path: str | None = None,
    timeout_s: float,
    steps: StepRecorder | None = None,
    source_key: str | None = None,
    link: LinkObserver | None = None,
    max_connections: int | None = None,
    build: bool = False,
    adaptive_pool: bool = False,
    isolated: bool = False,
    source_allowlist: tuple[str, ...] = (),
) -> DatabaseHandle:
    """打开一个只读来源：找连接器 → prepare → hb_config → ``hb.Database``。不在这里建连；第一次 ``execute`` / ``engine`` 访问才会连。

    ``steps`` 是连接测试的步骤记录器（问答期不传）；``source_key`` 是 Kerberos 票据缓存的键（数据源 id，测试时按凭据指纹）；
    ``link`` 是连接观测回调（问答期传，成败各报一次，见 :data:`LinkObserver`）。
    ``isolated`` 为每个调用分配独立的 HB 引擎资源；相同连接配置也不共用池、超时守卫或监听器。

    Raises:
        DatabaseOpenError: 参数不合法、SQLite 文件不存在，或 HB 拒绝该配置（message 已脱敏）。
    """
    from ...sources import kinds  # sources 包反过来 import 本包，只能在调用时取

    kd = kinds.REGISTRY.get(kind)
    connector = CONNECTORS.get(kind)
    if kd is None or connector is None:
        raise DatabaseOpenError(f"不支持的数据源类型：{kind}")
    if timeout_s <= 0:
        raise DatabaseOpenError("SQL 超时必须大于 0")
    from ...sources.kinds import engine as kinds_engine

    try:
        # 产品传来的已是保存形态（SourceSpec 建出来即规整）；直接调用方写的 URL 地址在这里同样拆开、TLS 跟着协议
        connection = kinds_engine.normalize(kd, connection)
    except kinds.SourceSpecError as exc:
        raise DatabaseOpenError(exc.message) from None
    ctx = OpenContext(kind=kind, kd=kd, connection=connection, timeout_s=timeout_s,
                      source_key=source_key or fingerprint(kd, connection), steps=steps or NullRecorder(),
                      build=build, sqlite_path=sqlite_path, source_allowlist=source_allowlist)
    prepared = connector.prepare(ctx)
    try:
        config = connector.hb_config(ctx, prepared)
        if build:
            # A different HB spec keeps build-only listeners and session tags
            # away from source connections used to answer questions.
            connector.tag_build(config)
        if adaptive_pool:
            # Keep one idle connection. Overflow has no static cap: the build's
            # live source/memory limiter admits statements and task dispatch.
            # Returned overflow connections close rather than retain an old
            # high-concurrency connection footprint after a load decrease.
            config["pool"] = {"pool_class": "queue", "pool_size": 1, "max_overflow": -1}
        else:
            _apply_pool_budget(config, max_connections)
        configure_query_concurrency = getattr(prepared.runtime, "configure_query_concurrency", None)
        if not build and max_connections is not None and configure_query_concurrency is not None:
            configure_query_concurrency(max_connections)
        ensure_context()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import heavenbase as hb

            try:
                database = hb.Database(**config)
                if isolated:
                    # HB shares engines for identical specs. Its existing resource
                    # segment (also used for in-memory databases) keeps this live
                    # cursor's one-connection pool and disposal caller-owned.
                    database._resource_id = "source-query-" + uuid4().hex
                effective_timeout = prepared.timeout_s if prepared.timeout_s is not None else timeout_s
                handle = DatabaseHandle(database, kd=kd, connection=connection, prepared=prepared, connector=connector,
                                        timeout_s=effective_timeout, link=link)
                if link is not None:
                    handle._watch_connect()
                handle._guard = connector.install_guard(database.engine, effective_timeout, prepared)
                handle._watch_source_info()
            except DatabaseOpenError:
                raise
            except Exception as exc:  # noqa: BLE001 —— HB / 驱动异常在边界转成引擎自己的类型
                message = f"{type(exc).__name__}: {exc}"
                for secret in sorted(prepared.secrets, key=len, reverse=True):
                    message = message.replace(secret, "<redacted>")
                raise DatabaseOpenError(message[:800]) from None
    except BaseException:
        connector.release(prepared)
        raise
    return handle


def _apply_pool_budget(config: dict[str, Any], max_connections: int | None) -> None:
    if max_connections is None:
        return
    if isinstance(max_connections, bool) or not isinstance(max_connections, int) or max_connections < 1:
        raise DatabaseOpenError("数据库连接上限必须是正整数")
    # QueuePool opens lazily. The build's explicit budget must replace
    # provider defaults (e.g. MySQL 3 + 2), never multiply across tables.
    config["pool"] = {"pool_class": "queue", "pool_size": max_connections, "max_overflow": 0}


def fingerprint(kd: KindDef, connection: Mapping[str, Any]) -> str:
    """没有数据源 id（连接测试）时的票据与证书缓存键：Kerberos 主体与取票方式，加全部秘密字段。"""
    import hashlib
    import json

    from ...sources.kinds import engine as kinds_engine

    material = [str(connection.get("krb_principal") or ""), str(connection.get("krb_credential") or ""),
                *kinds_engine.secrets(kd, connection)]
    return "test-" + hashlib.sha256(json.dumps(material).encode("utf-8")).hexdigest()[:16]
