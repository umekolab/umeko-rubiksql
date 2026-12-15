"""HiveServer2 适配器：连接流程（端点 × 传输 × 认证，分步记录）、SQLAlchemy 只读方言、运行时注册表。

HB 通过 ``config_engine`` 覆盖认识 ``hive.rubiksql`` 方言；``connect_args`` 里只有一个 ``rubik_ref``，凭据、
步骤记录器与 Kerberos 绑定都在进程内的注册表里，不进 URL、不进 HB 配置。
"""

from __future__ import annotations

import http.client
import re
import socket
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa
from pyhive import hive
from pyhive.sqlalchemy_hive import HiveCompiler, HiveDialect, HiveExecutionContext, HiveIdentifierPreparer
from sqlalchemy.dialects import registry
from sqlalchemy.sql.compiler import IdentifierPreparer, SQLCompiler
from TCLIService import TCLIService, ttypes
from thrift.protocol import TBinaryProtocol
from thrift.transport import TTransport

from ..net import kerberos
from ..net.errors import ConnectError
from ..net.http_auth import build_http_auth
from ..net.steps import NullRecorder, StepFailure, StepRecorder
from ..net.tls import TlsOptions, open_socket, wrap_tls
from ..refs import RUNTIMES
from . import discovery
from .cursor import Connection
from .sasl import GssapiMechanism, PlainMechanism, SaslError, SaslTransport
from .transport import DeadlineTransport, HttpAuthError, HttpError, HttpTransport, thrift_socket

__all__ = ["HiveReadOnlyDialect", "HiveRuntime", "ensure_dialect_registered"]

_FIXED_SESSION_CONF = {
    "hive.resultset.use.unique.column.names": "false",
    "hive.support.quoted.identifiers": "column",
    "hive.variable.substitute": "false",
}
#: Settings RubikSQL adds on its own. A HiveServer2 whitelist
#: (hive.security.authorization.sqlstd.confwhitelist, hive.conf.restricted.list)
#: may refuse them at OpenSession; they are then left out instead of failing
#: the connection. Administrator-entered session_conf is never dropped.
_OPTIONAL_SESSION_CONF = frozenset({*_FIXED_SESSION_CONF, "hive.query.timeout.seconds", "hive.query.name"})
#: SHOW TABLES / SHOW VIEWS of a large warehouse database; DESCRIBE keeps the smaller cap.
_LISTING_ROWS = 2_000_000
#: 建连阶段（TCP / TLS / 握手 / 打开会话）的上限：不能让一个听错端口的服务把查询超时整个耗掉
_CONNECT_TIMEOUT_S = 15.0


def _q(name: str) -> str:
    return "`" + name.replace("`", "``") + "`"


@dataclass(slots=True)
class HiveRuntime:
    """一次 ``open_database`` 对应一个运行时：已校验的连接参数 + 超时 + 步骤记录器 + Kerberos 键。"""

    connection: Mapping[str, Any]
    timeout_s: float
    source_key: str
    #: TLS 选项（校验档、物化好的 CA 与客户端证书）；连接器按注册表算好传进来
    tls_options: TlsOptions = field(default_factory=lambda: TlsOptions(enabled=False))
    recorder: StepRecorder = field(default_factory=NullRecorder)
    #: 最近一次成功连接的节点（ZooKeeper 发现时）
    last_node: dict[str, Any] | None = None
    #: 服务端拒绝过的可选会话设置：之后的连接不再发送
    rejected_conf: set[str] = field(default_factory=set)
    #: 问答借用期间的建连截止时间；不改变借出后的SQL超时。
    connection_deadline: float | None = None

    # ---- 派生 ----

    @property
    def endpoint(self) -> str:
        return str(self.connection.get("endpoint") or "direct")

    @property
    def transport(self) -> str:
        return str(self.connection.get("transport") or "binary")

    @property
    def tls(self) -> bool:
        return _truthy(self.connection.get("tls", False))

    @property
    def auth(self) -> str:
        return str(self.connection.get("auth") or "none")

    @property
    def database(self) -> str:
        return str(self.connection["database"]).strip()

    def session_conf(self) -> dict[str, str]:
        conf = dict(_FIXED_SESSION_CONF)
        raw = self.connection.get("session_conf") or {}
        conf.update({str(k): str(v) for k, v in dict(raw).items()})
        conf["hive.query.timeout.seconds"] = str(max(1, int(self.timeout_s)))
        for key in self.rejected_conf:
            conf.pop(key, None)
        return conf

    def _open_session(self, client: Any, request: Any) -> Any:
        """OpenSession; an optional setting the server refuses is dropped and the session reopened."""
        while True:
            response = client.OpenSession(request)
            status = response.status
            if status.statusCode in (ttypes.TStatusCode.SUCCESS_STATUS, ttypes.TStatusCode.SUCCESS_WITH_INFO_STATUS):
                return response
            match = re.search(r"Cannot modify (\S+?) at runtime", status.errorMessage or "")
            key = match.group(1) if match else None
            if key not in _OPTIONAL_SESSION_CONF or key not in request.configuration:
                return response
            self.rejected_conf.add(key)
            del request.configuration[key]

    @property
    def connect_timeout_s(self) -> float:
        timeout = min(_CONNECT_TIMEOUT_S, self.timeout_s)
        if self.connection_deadline is not None:
            remaining = self.connection_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Hive建连等待超时")
            timeout = min(timeout, remaining)
        return timeout

    def kerberos_config(self) -> kerberos.KerberosConfig | None:
        if self.auth != "kerberos":
            return None
        return kerberos.KerberosConfig.from_connection(self.connection)

    # ---- 连接流程 ----

    def connect(self) -> Connection:
        nodes = self._candidates()
        last_error: BaseException | None = None
        for index, node in enumerate(nodes):
            try:
                return self._connect_node(node)
            except StepFailure as failure:
                last_error = failure
                # 连接层失败换下一个节点；认证 / 会话层失败直接报出
                if failure.step in ("resolve", "tcp", "tls") and index < len(nodes) - 1:
                    self._invalidate_discovery()
                    continue
                raise
        assert last_error is not None
        raise last_error

    def _candidates(self) -> list[dict[str, Any]]:
        c = self.connection
        if self.endpoint != "zookeeper":
            port = c.get("port")
            return [{"host": str(c["host"]).strip(), "port": int(port) if port not in (None, "") else (10001 if self.transport == "http" else 10000)}]
        rec = self.recorder
        quorum = _parse_quorum(str(c.get("zk_quorum")))
        namespace = str(c.get("zk_namespace") or "hiveserver2").strip()
        with rec.step("discover") as record:
            creds = None
            zk_principal = None
            if c.get("zk_auth") == "kerberos":
                cfg = self.kerberos_config()
                assert cfg is not None
                creds = kerberos.credentials(self.source_key, cfg)
                zk_principal = cfg.principal
            try:
                # 连接测试（带步骤记录）要如实报 ZooKeeper 不通；建库与查询沿用上次发现的节点
                discovery_timeout = self.timeout_s if self.connection_deadline is None else min(self.timeout_s, self.connect_timeout_s)
                found = discovery.discover(quorum, namespace, timeout_s=discovery_timeout, creds=creds, zk_principal=zk_principal, allow_stale=isinstance(rec, NullRecorder), source_key=self.source_key)
            except discovery.DiscoveryError as exc:
                raise ConnectError(str(exc)) from exc
            # 命名空间里可能同时有 binary 与 http 节点：先选与所填传输 / TLS 一致的；一个都不一致才全部尝试并提示
            matching = [n for n in found if not self._mismatch(n)]
            candidates = matching or found
            picked = found.index(candidates[0])
            skipped = [f"{n.host}:{n.port}（{self._mismatch(n)}）" for n in found if n not in candidates]
            detail = f"{len(found)} 个节点 · 已选 {candidates[0].host}:{candidates[0].port}"
            if matching and skipped:
                detail += " · 跳过与所填不一致的 " + "、".join(skipped)
            elif not matching:
                detail += " · 发布的配置与所填不一致：" + self._mismatch(found[picked])
            record.detail = detail
            rec.discovered = {"nodes": [n.as_dict() for n in found], "picked": picked, "at": datetime.now(UTC).isoformat(timespec="seconds"), "source": discovery.source_of(self.source_key)}
            found = candidates
        return [{"host": n.host, "port": n.port, "http_path": n.http_path, "principal": n.principal} for n in found]

    def _mismatch(self, node: discovery.Node) -> str:
        diffs = []
        if node.transport and node.transport != self.transport:
            diffs.append(f"传输 {node.transport}")
        if node.tls is not None and node.tls != self.tls:
            diffs.append("TLS " + ("开" if node.tls else "关"))
        if node.auth and node.auth != self.auth:
            diffs.append(f"认证 {node.auth}")
        return "、".join(diffs)

    def _invalidate_discovery(self) -> None:
        if self.endpoint == "zookeeper":
            c = self.connection
            discovery.invalidate(_parse_quorum(str(c.get("zk_quorum"))), str(c.get("zk_namespace") or "hiveserver2").strip())

    def _connect_node(self, node: dict[str, Any]) -> Connection:
        rec = self.recorder
        host, port = node["host"], int(node["port"])
        c = self.connection
        krb_cfg = self.kerberos_config()
        service = None
        with rec.step("resolve") as record:
            try:
                infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            except socket.gaierror as exc:
                raise ConnectError(f"解析不了主机名 {host}：请检查 DNS 或 extra_hosts") from exc
            addresses = sorted({info[4][0] for info in infos})
            record.detail = f"{host} → {', '.join(addresses[:3])}"
            if krb_cfg is not None:
                template = c.get("krb_service") or node.get("principal")
                service = kerberos.service_principal(template, host, default_service="hive", realm=krb_cfg.realm)
                record.detail += f" · 服务主体 {service}"
        creds = None
        if krb_cfg is not None:
            with rec.step("ticket") as record:
                try:
                    creds = kerberos.credentials(self.source_key, krb_cfg)
                except kerberos.KerberosError as exc:
                    raise ConnectError(str(exc)) from exc
                status = kerberos.ticket_status(self.source_key)
                record.detail = f"{krb_cfg.principal}" + (f" · 有效至 {status.expires_at}" if status and status.expires_at else "")
        if self.transport == "http":
            transport = self._connect_http(host, port, node, creds, service)
        else:
            transport = self._connect_binary(host, port, creds, service)
        bounded = DeadlineTransport(transport, transport.set_timeout if isinstance(transport, HttpTransport) else _socket_timeout_setter(transport), self.timeout_s)
        try:
            bounded.timeout = self.connect_timeout_s
            client = TCLIService.Client(TBinaryProtocol.TBinaryProtocol(bounded))
            request = ttypes.TOpenSessionReq(
                client_protocol=ttypes.TProtocolVersion.HIVE_CLI_SERVICE_PROTOCOL_V6,
                configuration=self.session_conf(),
                username=self._session_user(krb_cfg),
            )
            bounded.begin()
            if self.transport == "http":
                # HTTP 没有独立握手：第一次请求的 401 / 403 就是握手失败
                with rec.step("handshake", detail=self._auth_label()):
                    try:
                        response = self._open_session(client, request)
                    except HttpAuthError as exc:
                        raise ConnectError(f"服务端拒绝了 Authorization 头（HTTP {exc.status}）：请核对认证方式与凭据") from exc
                    except HttpError as exc:
                        raise StepFailure("session", ConnectError(f"服务端返回 {exc}：请确认 HTTP 路径（{transport.path}）与服务端一致")) from exc
                    except (TTransport.TTransportException, OSError, http.client.HTTPException) as exc:
                        raise ConnectError(f"服务端没有按 HTTP 应答（{_brief(exc)}）：请确认传输方式，服务端可能是 binary 而不是 http") from exc
                with rec.step("session") as record:
                    _check_status(response)
                    record.detail = f"协议 V{int(response.serverProtocolVersion or 0) + 1}" + self._dropped_note()
            else:
                with rec.step("session") as record:
                    try:
                        response = self._open_session(client, request)
                    except (TTransport.TTransportException, OSError, EOFError) as exc:
                        if self.auth == "nosasl":
                            raise StepFailure("handshake", ConnectError(f"服务端在打开会话时断开（{_brief(exc)}）：服务端可能要求 SASL（NONE / LDAP / Kerberos），与所选 NOSASL 不一致")) from exc
                        raise ConnectError(f"打开会话时连接中断：{_brief(exc)}") from exc
                    _check_status(response)
                    record.detail = f"协议 V{int(response.serverProtocolVersion or 0) + 1}" + self._dropped_note()
            bounded.timeout = self.timeout_s if self.connection_deadline is None else min(self.timeout_s, self.connect_timeout_s)
            connection = Connection(transport=bounded, client=client, session_handle=response.sessionHandle, is_allowed=_is_allowed)
            with rec.step("database") as record:
                cursor = connection.cursor()
                try:
                    cursor.execute("USE " + _q(self.database))
                except hive.Error as exc:
                    raise ConnectError(f"数据库 {self.database} 不可用：{_brief(exc)}") from exc
                finally:
                    try:
                        cursor.close()
                    except Exception:  # noqa: BLE001
                        pass
                record.detail = self.database
            bounded.timeout = self.timeout_s
            self.last_node = {"host": host, "port": port}
            if rec.discovered:
                discovery.remember(self.source_key, rec.discovered)
            return connection
        except BaseException:
            bounded.close()
            raise

    def _dropped_note(self) -> str:
        if not self.rejected_conf:
            return ""
        return " · 服务端不允许会话设置 " + "、".join(sorted(self.rejected_conf)) + "，已省略"

    def _connect_binary(self, host: str, port: int, creds: Any, service: str | None) -> Any:
        rec = self.recorder
        with rec.step("tcp") as record:
            try:
                sock = open_socket(host, port, self.connect_timeout_s)
            except OSError as exc:
                raise ConnectError(f"连不上 {host}:{port}（{_brief(exc)}）：请检查端口是否是 HiveServer2 的 Thrift 端口、传输方式是否一致") from exc
            record.detail = f"{host}:{port}" + _port_note(port)
        if self.tls:
            with rec.step("tls") as record:
                try:
                    sock = wrap_tls(sock, host, self.tls_options)
                except OSError as exc:
                    raise ConnectError(f"TLS 握手失败：{_brief(exc)}") from exc
                record.detail = sock.version() or "TLS"
        base = thrift_socket(host, port, sock)
        auth = self.auth
        with rec.step("handshake", detail=self._auth_label()) as record:
            if auth == "nosasl":
                transport: Any = TTransport.TBufferedTransport(base)
                record.detail = "NOSASL（无身份）"
                return transport
            if auth == "kerberos":
                assert creds is not None and service is not None
                mech: Any = GssapiMechanism(creds, service, str(self.connection.get("krb_qop") or "auto"))
            else:
                username = str(self.connection.get("username") or "hive")
                password = str(self.connection.get("password") or "x")  # NONE：服务端不校验，但 SASL PLAIN 要求非空
                mech = PlainMechanism(username, password)
            sasl = SaslTransport(base, mech)
            try:
                sasl.handshake()
            except SaslError as exc:
                text = str(exc)
                if auth == "kerberos" and "GSS initiate failed" in text:
                    text += "。服务端拒绝了票据：常见原因是服务端 / KDC / 本机三方时间偏差超过 5 分钟、服务主体与服务端 keytab 不一致、或加密类型不受支持；细节在 HiveServer2 的 hive.log"
                raise ConnectError(text) from exc
            except (TTransport.TTransportException, OSError, EOFError) as exc:
                if isinstance(exc, TimeoutError) or "timeout" in str(exc).lower() or "timed out" in str(exc).lower():
                    raise ConnectError(f"服务端没有应答 SASL 握手（{int(self.connect_timeout_s)} 秒）：可能不是 HiveServer2 的 Thrift 端口，或服务端是 HTTP 传输{_port_note(port)}") from exc
                raise ConnectError(f"SASL 握手中断：{_brief(exc)}。服务端可能是 NOSASL，或 NONE / LDAP / Kerberos 与所选不一致{_port_note(port)}") from exc
            except Exception as exc:  # noqa: BLE001 —— gssapi 异常
                raise ConnectError(kerberos.translate_gss_error(exc, service=service) if auth == "kerberos" else _brief(exc)) from exc
            record.detail = self._auth_label() + (f" · QoP {sasl.qop}" if auth == "kerberos" else "")
            return sasl

    def _connect_http(self, host: str, port: int, node: dict[str, Any], creds: Any, service: str | None) -> HttpTransport:
        rec = self.recorder
        c = self.connection
        path = str(c.get("http_path") or node.get("http_path") or "cliservice")
        auth = self.auth
        # NONE 认证走 HTTP 时 HiveServer2 仍要 Basic 头（用户名缺省 hive、口令空）；ZooKeeper 发布的主体可作 SPN 模板
        auth_conn = {**c, "auth": auth, "username": str(c.get("username") or "hive"),
                     "krb_service": c.get("krb_service") or node.get("principal")}
        http_auth = build_http_auth(auth_conn, source_key=self.source_key, host=host, default_service="hive",
                                    method_aliases={"none": "basic", "ldap": "basic", "jwt": "bearer"})
        transport = HttpTransport(host, port, path, tls=self.tls_options, timeout_s=self.connect_timeout_s, auth=http_auth)
        with rec.step("tcp") as record:
            try:
                transport.connect_tcp()
            except OSError as exc:
                raise ConnectError(f"连不上 {host}:{port}（{_brief(exc)}）：请检查端口是否是 HiveServer2 的 HTTP 端口") from exc
            record.detail = f"{host}:{port}{transport.path}"
        if self.tls:
            with rec.step("tls") as record:
                try:
                    transport.connect_tls()
                except OSError as exc:
                    raise ConnectError(f"TLS 握手失败：{_brief(exc)}") from exc
                record.detail = "TLS"
        return transport

    def _auth_label(self) -> str:
        return {"none": "NONE（SASL PLAIN）", "nosasl": "NOSASL", "ldap": "LDAP / 口令", "kerberos": "Kerberos", "jwt": "JWT"}.get(self.auth, self.auth)

    def _session_user(self, krb_cfg: kerberos.KerberosConfig | None) -> str:
        username = str(self.connection.get("username") or "").strip()
        if username:
            return username
        if krb_cfg is not None:
            return krb_cfg.principal.split("@", 1)[0].split("/", 1)[0]
        return "hive"


# --------------------------------------------------------------------------- 注册表


def runtime_of(ref: str) -> HiveRuntime:
    return RUNTIMES.get(ref, lambda: hive.OperationalError("Hive 运行时已释放"))


# --------------------------------------------------------------------------- 方言


class _Compiler(HiveCompiler):
    def visit_column(self, column, add_to_result_map=None, include_table=True, **kwargs):  # type: ignore[override]
        rendered = SQLCompiler.visit_column(self, column, add_to_result_map=add_to_result_map, include_table=include_table, **kwargs)
        table = column.table
        if table is not None and include_table and table.named_with_column:
            schema = self.preparer.schema_for_object(table)
            if schema:
                prefix = self.preparer.quote_schema(schema) + "."
                if rendered.startswith(prefix):
                    rendered = rendered[len(prefix):]
        return rendered


class _Preparer(HiveIdentifierPreparer):
    def __init__(self, dialect):
        IdentifierPreparer.__init__(self, dialect, initial_quote="`", escape_quote="`")


class _ExecutionContext(HiveExecutionContext):
    def _translate_colname(self, colname):  # type: ignore[override]
        return colname, None


class _HiveType(sa.types.UserDefinedType):
    cache_ok = True

    def __init__(self, declaration: str):
        self.declaration = declaration

    def get_col_spec(self, **kwargs):  # type: ignore[override]
        return self.declaration

    def __str__(self) -> str:
        return self.declaration


class HiveReadOnlyDialect(HiveDialect):
    """只读方言：连接来自注册表里的运行时；反射只用 SHOW / DESCRIBE。"""

    driver = "rubiksql"
    statement_compiler = _Compiler
    preparer = _Preparer
    execution_ctx_cls = _ExecutionContext
    supports_statement_cache = False
    requires_name_normalize = False

    @classmethod
    def import_dbapi(cls):
        return hive

    def connect(self, *args: Any, **kwargs: Any) -> Connection:
        ref = kwargs.get("rubik_ref")
        if not ref:
            raise hive.OperationalError("Hive 方言需要 rubik_ref")
        return runtime_of(str(ref)).connect()

    def is_disconnect(self, error, connection, cursor):  # type: ignore[override]
        return bool(getattr(getattr(connection, "bounded_transport", None), "failed", False))

    @staticmethod
    def _metadata(connection: Any, query: str, limit: int = 50_000) -> list[Any]:
        rows: list[Any] = []
        with connection.execute(sa.text(query)) as result:
            for row in result:
                rows.append(row)
                if len(rows) > limit:
                    raise hive.DataError("元数据结果过大")
        return rows

    def _listed(self, connection: Any, statement: str, like: Any) -> list[str]:
        """名单下推只是为了少列表。Hive 4 起 LIKE 改用 SQL 通配（``%``），``*`` 和 ``|`` 一个都匹配不到：
        下推结果为空时列全部，由上层按白名单再筛。"""
        names: list[str] = []
        for query in ([f"{statement} LIKE '{_like(like)}'"] if like else []) + [statement]:
            names = [str(row[0]) for row in self._metadata(connection, query, _LISTING_ROWS) if row and row[0]]
            if names:
                break
        return names

    def get_table_names(self, connection, schema=None, **kwargs):  # type: ignore[override]
        if schema is None:
            raise ValueError("Hive 反射需要明确的数据库名")
        tables = self._listed(connection, f"SHOW TABLES IN {_q(schema)}", kwargs.get("hive_like"))
        views = set(self.get_view_names(connection, schema, **kwargs))
        return [name for name in tables if name not in views]

    def get_view_names(self, connection, schema=None, **kwargs):  # type: ignore[override]
        if schema is None:
            raise ValueError("Hive 反射需要明确的数据库名")
        try:
            return self._listed(connection, f"SHOW VIEWS IN {_q(schema)}", kwargs.get("hive_like"))
        except Exception:  # noqa: BLE001 —— 老版本没有 SHOW VIEWS
            return []

    def get_columns(self, connection, table_name, schema=None, **kwargs):  # type: ignore[override]
        if schema is None:
            raise ValueError("Hive 反射需要明确的数据库名")
        result = []
        for row in self._metadata(connection, f"DESCRIBE {_q(schema)}.{_q(table_name)}"):
            name = row[0] if len(row) > 0 else None
            declaration = row[1] if len(row) > 1 else None
            comment = row[2] if len(row) > 2 else None
            text = (name or "").strip() if isinstance(name, str) else ""
            if not text:
                if result:
                    break  # 空行：分区信息段开始
                continue
            if text.startswith("#"):
                if result:
                    break
                continue
            if not isinstance(declaration, str) or not declaration.strip():
                continue
            result.append({"name": text, "type": _HiveType(declaration.strip()), "nullable": True, "default": None, "comment": (comment or "").strip() or None})
        if not result:
            raise hive.DataError(f"DESCRIBE {schema}.{table_name} 没有返回任何列")
        return result

    def get_pk_constraint(self, connection, table_name, schema=None, **kwargs):  # type: ignore[override]
        return {"constrained_columns": [], "name": None}

    def get_foreign_keys(self, connection, table_name, schema=None, **kwargs):  # type: ignore[override]
        return []

    def get_indexes(self, connection, table_name, schema=None, **kwargs):  # type: ignore[override]
        return []


def ensure_dialect_registered() -> None:
    try:
        existing = registry.load("hive.rubiksql")
    except sa.exc.NoSuchModuleError:
        registry.register("hive.rubiksql", __name__, "HiveReadOnlyDialect")
        return
    if existing is not HiveReadOnlyDialect:
        raise RuntimeError("SQLAlchemy 的 hive.rubiksql 驱动名已被其他扩展占用")


# --------------------------------------------------------------------------- 小工具


def _like(patterns: Any) -> str:
    """白名单的 ``*`` 通配 → Hive SHOW TABLES LIKE 的 ``*``；多条用 ``|``。"""
    items = [str(p).replace("'", "").replace("|", "") for p in (patterns or []) if str(p).strip()]
    return "|".join(items)


def _is_allowed(sql: str) -> bool:
    text = sql.strip()
    # Build comments are sent to HiveServer2 so query history can identify the
    # build even when a server does not render hive.query.name in its logs.
    if text.startswith("/* RubikSQL build */"):
        text = text[len("/* RubikSQL build */"):].lstrip()
    upper = text.upper()
    # p201's bounded fetch path needs only these two fixed session choices.
    # Do not expose general SET or permit additional statements after them.
    if upper in {"SET HIVE.FETCH.TASK.CONVERSION=MORE", "SET HIVE.FETCH.TASK.CONVERSION.THRESHOLD=-1"}:
        return True
    quoted = r"`(?:[^`]|``)+`"
    if upper in {"SHOW SCHEMAS", "SHOW DATABASES"}:
        return True
    if re.fullmatch(rf"SHOW\s+TBLPROPERTIES\s+{quoted}(?:\.{quoted})?", text, re.IGNORECASE):
        return True
    if re.fullmatch(rf"DESCRIBE\s+FORMATTED\s+{quoted}(?:\.{quoted})?(?:\s+{quoted})?", text, re.IGNORECASE):
        return True
    if upper.startswith(("USE `", "SHOW TABLES IN `", "SHOW VIEWS IN `", "DESCRIBE `")):
        return True
    if re.fullmatch(rf"SHOW\s+PARTITIONS\s+{quoted}\.{quoted}", text, re.IGNORECASE):
        return True
    from rubik_engine.sources.guard import is_select_like

    # The sampler checks a sample's plan before reading it; EXPLAIN runs nothing.
    explained = re.match(r"EXPLAIN\s+", text, re.IGNORECASE)
    if explained:
        text = text[explained.end():]
    # The sampler's block sample, which sqlglot cannot parse: only TABLESAMPLE(<n>M)
    # right after a quoted table is removed; the rest must still be a plain SELECT.
    text = re.sub(rf"(\bFROM\s+{quoted}(?:\.{quoted})?)\s+TABLESAMPLE\(\d+M\)", r"\1", text, count=1, flags=re.IGNORECASE)
    return is_select_like(text, "hive")


def _check_status(response: Any) -> None:
    status = response.status
    if status.statusCode not in (ttypes.TStatusCode.SUCCESS_STATUS, ttypes.TStatusCode.SUCCESS_WITH_INFO_STATUS):
        raise hive.OperationalError((status.errorMessage or "").strip() or "HiveServer2 拒绝打开会话")


def _socket_timeout_setter(transport: Any) -> Any:
    """SaslTransport / TBufferedTransport 下面的 TSocket 的 setTimeout。"""
    inner = transport
    for attr in ("_trans", "_TBufferedTransport__trans", "__trans"):
        candidate = getattr(inner, attr, None)
        if candidate is not None:
            inner = candidate
            break
    if hasattr(inner, "setTimeout"):
        return inner.setTimeout

    def noop(ms: float) -> None:
        return None

    return noop


def _port_note(port: int) -> str:
    notes = {9083: "（9083 通常是 Metastore，不是 HiveServer2）", 10002: "（10002 通常是 HiveServer2 的 Web UI，不是 SQL 端口）", 2181: "（2181 是 ZooKeeper，请改用「ZooKeeper 发现」）"}
    return notes.get(port, "")


def _parse_quorum(raw: str) -> list[tuple[str, int]]:
    quorum: list[tuple[str, int]] = []
    for item in [p.strip() for p in raw.replace("\n", ",").split(",") if p.strip()]:
        host, _, port = item.rpartition(":")
        if not host or not port.isdigit():
            host, port = item, "2181"
        quorum.append((host.strip("[]"), int(port)))
    return quorum


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


_ERROR_MESSAGE_RE = __import__("re").compile(r"errorMessage='((?:[^'\\]|\\.)*)'")


def _brief(exc: BaseException) -> str:
    """异常的一行摘要；PyHive 把整个 Thrift 响应塞进异常文本，只取其中的 errorMessage。"""
    text = str(exc)
    match = _ERROR_MESSAGE_RE.search(text)
    if match:
        text = match.group(1)
        text = text.split("; Query ID:", 1)[0]
        text = text.replace("Error while compiling statement: ", "").replace("FAILED: ", "")
    return " ".join(text.split())[:300] or type(exc).__name__
