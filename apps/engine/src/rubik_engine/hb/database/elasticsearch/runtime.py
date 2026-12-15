"""``EsRuntime``：一个 ES 数据源打开一次的全部进程内状态——节点与轮换、TLS、按节点的鉴权、风味、服务端事实、步骤记录。

照 Hive 的 ``rubik_ref`` 模式登记进 ``refs.RUNTIMES``：HB 配置与 SQLAlchemy URL 里只有一个不透明的 ref，凭据不进 URL、
不进 HB 配置。SQLAlchemy 方言的 ``connect()`` 凭 ref 取回运行时，每个 DB-API 连接一个 ``requests.Session``。

风味什么时候探测：连接测试、首次接入与每次重建（``recording`` 或 ``build``）都重新探测；问答期直接用连接里存下的
``sql_flavor_resolved``（方言、守卫与上下文在建引擎前就要知道风味，探测放在问答路径上既慢又会让同一个源换方言）。
存下的值缺失时（没测过就直接建的源）才在问答期补探一次。
"""

from __future__ import annotations

import errno
import socket
import ssl
import threading
from contextlib import contextmanager
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from http.client import RemoteDisconnected
from typing import TYPE_CHECKING, Any

from requests.exceptions import ConnectionError as RequestConnectionError
from urllib3.exceptions import ProtocolError

from ..config import bracket_host
from ..net import kerberos
from ..net.errors import AuthRejected, AuthRequired, ConnectError, EndpointMissing, PermissionDenied
from ..net.failover import Nodes
from ..net.http_auth import HttpAuth, build_http_auth
from ..net.http_session import make_session
from ..net.steps import NullRecorder, StepFailure, StepRecorder
from ..net.tls import TlsOptions, open_socket, wrap_tls
from .client import (EsHttpClient, EsTimeout, Op, OpenDistroFormat, RequestsTransport, _MAX_ATTEMPTS, _RETRY_WINDOW_S,
                     _connect_progress, _recovery_delay, _recovery_wait)
from .errors import (EsAuthRejected, EsError, EsNodeIdentityRejected, EsPermissionDenied, EsPlaintextPeerClosed,
                     EsTlsClientCertificateRequired, EsTlsHandshakeError, EsTlsHandshakeTimeout, EsTlsHostnameMismatch, EsTlsPeerClosed,
                     auth_schemes, is_auth_rejected, is_client_certificate_alert)
from .flavors import FLAVORS, FlavorMismatch, FlavorScopeUnavailable, detect_flavor, server_facts
from . import huawei
from .protocol import AUTO_PROTOCOL_BUDGET_S, confirms_plain_http, wrong_protocol

if TYPE_CHECKING:
    from ....sources.kinds.fields import Endpoint
    from ....sources.kinds.model import KindDef

__all__ = ["PSEUDO_SCHEMA", "EsRuntime", "parse_nodes"]

PSEUDO_SCHEMA = "es"
#: 取消 search 任务要的集群动作（_has_privileges 的 cluster 列表接受动作名）
CANCEL_ACTION = "cluster:admin/tasks/cancel"
_AUTH_LABEL = {"none": "无认证", "basic": "Basic", "api_key": "ApiKey", "bearer": "Bearer", "kerberos": "Negotiate", "pki": "客户端证书"}


def parse_nodes(raw: Any, *, excluded: list[Endpoint] | None = None) -> list[tuple[str, int]]:
    """节点地址按注册表的同一个解析函数拆（保存的连接已规整成 host:port，URL 也照样认）。"""
    from ....sources.kinds.elasticsearch import nodes

    return [(node.host, node.port) for node in nodes(raw, excluded=excluded)]


def _cert_summary(sock: ssl.SSLSocket) -> str:
    parts = [str(sock.version() or "TLS")]
    cert = sock.getpeercert() or {}
    if cert:
        subject = dict(item[0] for item in cert.get("subject", ()) if item)
        issuer = dict(item[0] for item in cert.get("issuer", ()) if item)
        sans = [value for kind, value in cert.get("subjectAltName", ()) if kind in ("DNS", "IP Address")]
        if subject.get("commonName"):
            parts.append(f"证书 {subject['commonName']}")
        if sans:
            parts.append("SAN " + ", ".join(sans[:6]))
        if issuer.get("commonName"):
            parts.append(f"签发 {issuer['commonName']}")
        if cert.get("notAfter"):
            parts.append(f"到期 {cert['notAfter']}")
    return " · ".join(parts)


@dataclass(slots=True, eq=False)
class EsRuntime:
    connection: Mapping[str, Any]
    kd: KindDef
    timeout_s: float
    source_key: str
    tls: TlsOptions
    recorder: StepRecorder = field(default_factory=NullRecorder)
    build: bool = False
    source_allowlist: tuple[str, ...] = ()
    #: One build-wide controller also covers HTTP metadata outside SQLAlchemy.
    build_concurrency: Any = None
    build_check: Any = None
    build_progress: Any = None
    _query_requests: int = 0
    nodes: Nodes = field(init=False)
    #: 用户选的风味（auto 或某个）与生效的风味
    manual_flavor: str = "auto"
    flavor_name: str = "xpack"
    cursor_paging: bool = True
    legacy_xpack_sql: bool = False
    #: Resolved NLPchina endpoint/format mode: nlpcn_json | sql_json | sql_text | sql_query
    nlpcn_mode: str | None = None
    _nlpcn_mode_confirmed: bool = False
    opendistro_format: OpenDistroFormat = field(default_factory=OpenDistroFormat)
    #: Data-source-level _msearch availability for this session: None=unknown, True=allowed, False=denied.
    msearch_available: bool | None = None
    msearch_denial_reason: str = ""
    _msearch_lock: threading.Lock = field(default_factory=threading.Lock)
    _field_fallback_demand: int = 0
    _owns_fallback_concurrency: bool = False
    #: GET / 的事实与探测证据（测试回显、doctor）
    server: dict[str, Any] = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)
    http_trace: Any = None
    root_evidence: str = ""
    #: 已确认的任务取消权限；None 是未知，不能授权有截止时间的探测。
    can_cancel: bool | None = None
    #: A failed/unknown privilege lookup is also cached for this runtime.
    _cancel_capability_checked: bool = False
    #: Optional ordinary-account load counters. A denied probe disables further probes for this source runtime.
    pressure_counters_readable: bool = True
    #: Policy read during this diagnostic connection, never persisted as a guarantee for later queries.
    partial_results_allowed: bool | None = None
    partial_results_setting_checked: bool = False
    partial_results_setting_message: str = ""
    #: Monotonic time of this source's latest rejection, kept only in memory.
    last_search_pressure_at: float | None = None
    #: 探测后要写回连接的引擎管理键
    connection_updates: dict[str, Any] = field(default_factory=dict)
    #: 最近一次建连成功的节点（DatabaseHandle.node 读它）
    last_node: dict[str, Any] | None = None
    established: bool = False
    #: Observed arrays only; scalar samples do not prove a field single-valued.
    known_multivalue_fields: dict[str, set[str]] = field(default_factory=dict)
    multivalue_samples: set[tuple[str, tuple[str, ...]]] = field(default_factory=set)
    _auth: dict[str, HttpAuth] = field(default_factory=dict)
    _realms: dict[tuple[str, int], str | None] = field(default_factory=dict)
    _http_spn: set[tuple[str, int]] = field(default_factory=set)
    _identified_nodes: set[tuple[str, int]] = field(default_factory=set)
    #: Native scroll continuation/cleanup must use the node that created it,
    #: including cleanup through a new client after cancellation.
    _native_scroll_nodes: dict[str, tuple[str, int]] = field(default_factory=dict)
    _cluster_uuid: str = ""
    _mrs_detected: bool = False
    _skipped_esmaster: bool = False
    _auto_protocol: bool = False
    _protocol_checked: bool = False
    _protocol_fallback_note: str = ""
    count_preference: str = "_primary_first"
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _establish_lock: threading.Lock = field(default_factory=threading.Lock)
    _id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    _seq: int = 0

    def __post_init__(self) -> None:
        from ....sources.kinds.elasticsearch import nodes as endpoint_nodes

        endpoints = endpoint_nodes(self.connection.get("hosts"))
        self.nodes = Nodes([(endpoint.host, endpoint.port) for endpoint in endpoints])
        self._mrs_detected = self.connection.get("server_mrs_detected") is True
        if (sql_format := self.connection.get("sql_opendistro_format")) in ("jdbc", "default"):
            self.opendistro_format.mode = sql_format
        self._auto_protocol = (self.tls.enabled and self.auth_method != "pki"
                               and not any(endpoint.scheme for endpoint in endpoints))
        self._cluster_uuid = huawei.cluster_uuid({"cluster_uuid": self.connection.get("server_cluster_uuid")})
        self.manual_flavor = str(self.connection.get("sql_flavor") or "auto")
        stored = str(self.connection.get("sql_flavor_resolved") or "")
        if self.manual_flavor != "auto":
            self.flavor_name = self.manual_flavor
        elif stored in FLAVORS:
            self.flavor_name = stored
        self.cursor_paging = self._stored_cursor_paging(self.flavor_name)
        version = str(self.connection.get("server_version") or "").strip()
        major = version.split(".", 1)[0]
        if self.flavor_name == "nlpcn" and major.isdigit() and int(major) < 7:
            self.nlpcn_mode = "sql_json"

    # ---- 派生 ----

    @property
    def auth_method(self) -> str:
        return str(self.connection.get("auth") or "basic")

    @property
    def time_zone(self) -> str:
        return str(self.connection.get("time_zone") or "UTC").strip() or "UTC"

    @property
    def scheme(self) -> str:
        return "https" if self.tls.enabled else "http"

    @property
    def path_prefix(self) -> str:
        prefix = str(self.connection.get("path_prefix") or "").strip()
        return ("/" + prefix.strip("/")) if prefix.strip("/") else ""

    @property
    def flavor(self):  # noqa: ANN201 —— SqlFlavor
        return FLAVORS[self.flavor_name]

    @property
    def needs_detection(self) -> bool:
        stored = str(self.connection.get("sql_flavor_resolved") or "")
        return self.manual_flavor == "auto" and stored not in FLAVORS

    def _stored_cursor_paging(self, flavor: str) -> bool:
        if flavor in ("xpack", "nlpcn"):
            return True
        value = self.connection.get("sql_cursor_paging")
        return value is True or str(value).lower() == "true"

    def base_url(self, node: tuple[str, int]) -> str:
        host, port = node
        return f"{self.scheme}://{bracket_host(host)}:{port}{self.path_prefix}"

    def is_mrs_node(self, node: tuple[str, int]) -> bool:
        return self._mrs_detected or huawei.mrs_port(node[1]) or bool(self._realms.get(node))

    def mrs_auth_hint(self, node: tuple[str, int]) -> str:
        if not self.is_mrs_node(node):
            return ""
        hints = [huawei.LOOPBACK_HINT] if huawei.loopback(node[0]) else []
        if self.auth_method == "basic":
            from .errors import MRS_BASIC_PASSWORD_HINT
            hints.append(MRS_BASIC_PASSWORD_HINT)
        return " ".join(hints)

    def prepare_kerberos_node(self, node: tuple[str, int], timeout_s: float) -> None:
        if self.auth_method != "kerberos" or self.connection.get("krb_service") or timeout_s <= 0:
            return
        with self._lock:
            if node in self._realms:
                return
        # A dedicated unsigned session cannot inherit credentials or cookies.
        with self.new_session() as session:
            probe = huawei.discover_realm(session, self.base_url(node), min(2.0, timeout_s))
        configured = kerberos.KerberosConfig.from_connection(self.connection).realm
        matching = bool(probe.realm and probe.realm.casefold() == configured.casefold())
        with self._lock:
            # An endpoint must not supply a different service's realm for this account.
            self._realms[node] = configured if matching else None
            self._mrs_detected = self._mrs_detected or bool(self._realms[node])
        if self.http_trace is not None:
            status = f"HTTP {probe.status}" if probe.status is not None else "未取得 HTTP 状态"
            if matching:
                choice = "Realm 与当前账号相符，先使用 FusionInsight 服务主体"
            elif probe.realm:
                choice = "返回的 Realm 与当前账号不同，使用 HTTP 服务主体"
            else:
                choice = f"{probe.detail}，使用 HTTP 服务主体"
            self.http_trace(f"Kerberos Realm 探测 GET {self.path_prefix}/elasticsearch/serverrealm；{status}；{choice}。")

    def renew_kerberos_due(self) -> bool:
        return kerberos.refresh_due(self.source_key, fraction=0.25)

    def select_http_spn(self, node: tuple[str, int]) -> bool:
        with self._lock:
            if self.connection.get("krb_service") or not self._realms.get(node) or node in self._http_spn:
                return False
            self._http_spn.add(node)
            return True

    def check_node_identity(self, node: tuple[str, int], root: Mapping[str, Any]) -> None:
        name = huawei.node_name(root)
        if name.lower().startswith("esmaster"):
            raise EsNodeIdentityRejected("该地址是华为 MRS EsMaster。请填同一 Elasticsearch 服务的 EsNode HTTP 端口。")
        identity = huawei.cluster_uuid(root)
        with self._lock:
            self._mrs_detected = self._mrs_detected or bool(name)
            if len(self.nodes.nodes) == 1 and not self.is_mrs_node(node):
                return
            anchor = self.nodes.nodes[0]
            if self._cluster_uuid and identity and self._cluster_uuid != identity:
                raise EsNodeIdentityRejected(
                    "Elasticsearch 核对连接地址，GET /，HTTP 200。配置的节点属于另一个 Elasticsearch 服务，"
                    "已跳过该地址。请只填写同一服务的 HTTP 地址。")
            if node == anchor and not self._cluster_uuid:
                self._cluster_uuid = identity
            if identity and identity == self._cluster_uuid:
                self._identified_nodes.add(node)

    def node_needs_identity(self, node: tuple[str, int]) -> bool:
        return node != self.nodes.nodes[0] and node not in self._identified_nodes

    def http_auth(self, host: str, *, steps: StepRecorder | None = None,
                  node: tuple[str, int] | None = None) -> HttpAuth:
        """按节点的鉴权：Kerberos 的 SPN 模板含 ``_HOST`` 时每个节点各算一次；其余方式所有节点共用。"""
        if self.auth_method == "kerberos":
            return self._kerberos_auth(host, node, steps)
        key = "*"
        with self._lock:
            found = self._auth.get(key)
        if found is not None:
            return found
        auth = build_http_auth({**self.connection, "auth": self.auth_method}, source_key=self.source_key, host=host,
                               default_service="HTTP", steps=steps)
        with self._lock:
            self._auth.setdefault(key, auth)
            return self._auth[key]

    def _kerberos_auth(self, host: str, node: tuple[str, int] | None, steps: StepRecorder | None) -> HttpAuth:
        template = str(self.connection.get("krb_service") or "").strip()
        realm = self._realms.get(node) if node is not None else None
        discovered = f"elasticsearch/hadoop.{realm.lower()}@{realm}" if realm and node not in self._http_spn else ""
        service = template or discovered
        key = f"{host.lower()}|{service}"
        with self._lock:
            found = self._auth.get(key)
        if found is not None and steps is None and not self.renew_kerberos_due():
            return found

        def build() -> HttpAuth:
            try:
                return build_http_auth({**self.connection, "krb_service": service}, source_key=self.source_key,
                                       host=host, default_service="HTTP", refresh_fraction=0.25,
                                       verify_service=bool(steps is not None or discovered))
            except kerberos.KerberosError as exc:
                if not discovered or node is None or kerberos.gss_reason(str(exc)) != "service_missing":
                    raise
                self.select_http_spn(node)
                return build_http_auth({**self.connection, "krb_service": ""}, source_key=self.source_key, host=host,
                                       default_service="HTTP", refresh_fraction=0.25, verify_service=True)

        if steps is None:
            auth = build()
        else:
            with steps.step("ticket") as record:
                try:
                    auth = build()
                except kerberos.KerberosError as exc:
                    raise ConnectError(str(exc)) from exc
                status = kerberos.ticket_status(self.source_key)
                record.detail = auth.describe() + (f" · 有效至 {status.expires_at}" if status and status.expires_at else "")
        actual_key = f"{host.lower()}|{template or (discovered if node not in self._http_spn else '')}"
        with self._lock:
            self._auth[actual_key] = auth
        return auth

    def requests_auth(self, host: str) -> Any:
        return self.http_auth(host).requests_auth()

    def kerberos_requests_auth(self, node: tuple[str, int]) -> Any:
        return self.http_auth(node[0], node=node).requests_auth()

    def new_session(self) -> Any:
        session = make_session(self.tls, None, user_agent="RubikSQL-Elasticsearch")
        # Some older ES gateways stall as soon as zstd appears in this header.
        # Keep widely supported encodings independent of optional installed codecs.
        session.headers["Accept-Encoding"] = "gzip, deflate"
        return session

    def configure_query_concurrency(self, maximum: int) -> None:
        """Use the foreground query pool's existing cap, without changing it."""
        if self.build:
            return
        from rubiksql_hb.database_concurrency import DatabaseConcurrency

        with self._lock:
            if self.build_concurrency is None:
                self.build_concurrency = DatabaseConcurrency(maximum, adaptive=True, kind="elasticsearch", manual_cap=maximum)
                self.build_concurrency.configure_probe(False)

    @contextmanager
    def query_request_demand(self):
        """Count active foreground units so stable latency can restore capacity."""
        controller = self.build_concurrency
        if self.build or controller is None:
            yield
            return
        with self._lock:
            self._query_requests += 1
            controller.demand(self._query_requests)
        try:
            yield
        finally:
            with self._lock:
                self._query_requests -= 1
                controller.demand(self._query_requests)

    @contextmanager
    def field_fallback_concurrency(self, workers: int):
        """Ensure bounded adaptive concurrency (p624 DatabaseConcurrency) for per-field fallback."""
        from rubiksql_hb.database_concurrency import DatabaseConcurrency

        workers = max(1, int(workers))
        with self._lock:
            if self.build_concurrency is None:
                # Reuses p624 DatabaseConcurrency admission + automatic halving/backoff on
                # 429/rejection/memory-protection without halving on sub-10ms localhost jitter.
                controller = DatabaseConcurrency(workers, adaptive=False, kind="elasticsearch", manual_cap=workers)
                controller.configure_probe(False)
                self.build_concurrency = controller
                self._owns_fallback_concurrency = True
            controller = self.build_concurrency
            self._field_fallback_demand += workers
            controller.demand(max(getattr(controller, "_demand", 0), self._field_fallback_demand))
        try:
            yield controller
        finally:
            with self._lock:
                self._field_fallback_demand = max(0, self._field_fallback_demand - workers)
                controller.demand(max(self._query_requests, self._field_fallback_demand))
                if self._owns_fallback_concurrency and self._field_fallback_demand == 0 and self.build_concurrency is controller:
                    self.build_concurrency = None
                    self._owns_fallback_concurrency = False

    def client(self, *, on_switch=None) -> EsHttpClient:
        client = EsHttpClient(RequestsTransport(self, on_switch=on_switch), timeout_s=self.timeout_s, flavor=self.flavor_name)
        client.nlpcn_mode = self.nlpcn_mode
        client.trace = self.http_trace
        client.progress = self.build_progress
        return client

    def next_opaque_id(self) -> str:
        with self._lock:
            self._seq += 1
            return f"rubiksql-{self._id}-{self._seq}"

    def connect(self) -> Any:
        from .dbapi import Connection

        if not self.established and self.needs_detection:
            with self._establish_lock:
                if not self.established:
                    # 问答期没有存下的风味（没测过就直接建的源）：补探一次，结果只在本进程内用
                    self.establish()
        if self._auto_protocol and not self._protocol_checked:
            with self._establish_lock:
                if not self._protocol_checked:
                    self._reach(self.recorder)
        return Connection(self)

    # ---- 分步建连（连接测试、构建与 doctor） ----

    def establish(self) -> None:
        """解析 → TCP → TLS → 登录（GET /）→ SQL 接口（风味探测）；每一步如实记进 ``recorder``。

        多节点时按 ``Nodes`` 的顺序试：解析、TCP、TLS 失败换下一个（同一步保留最后一次记录）。
        """
        from ....sources.allowlist import parse_rules

        recorder = self.recorder
        auth_method = self.auth_method
        first = self.nodes.order()[0]
        steps = recorder if not isinstance(recorder, NullRecorder) else None
        if auth_method == "kerberos" and self.connection.get("krb_service"):
            # 取票并先向 KDC 要一次服务票：SPN 不存在之类的 GSS 错误留在 ticket 这一步
            self.http_auth(first[0], steps=steps, node=first)
        node = self._reach(recorder)
        if auth_method == "kerberos" and not self.connection.get("krb_service"):
            self.prepare_kerberos_node(node, self.timeout_s)
            self.http_auth(node[0], steps=steps, node=node)
        self.last_node = {"host": node[0], "port": node[1]}
        client = self.client()
        try:
            root = self._handshake(recorder, client, node)
            with recorder.step("sql") as record:
                try:
                    rules = (parse_rules("\n".join(self.source_allowlist), self.kd.allowlist, self.kd.caps.pseudo_schema)
                             if self.source_allowlist else ())
                    decision = detect_flavor(client, self.manual_flavor, root, root_evidence=self.root_evidence,
                                             probe_rules=rules)
                except FlavorScopeUnavailable as exc:
                    raise EsPermissionDenied(str(exc)) from exc
                except FlavorMismatch as exc:
                    raise EndpointMissing(str(exc)) from exc
                except EsError as exc:
                    if exc.request_size_setting:
                        raise
                    if exc.status == 401:
                        if self.auth_method == "none":
                            raise AuthRequired(self._auth_rejected_text(exc, node), tuple(auth_schemes(exc.www_authenticate))) from exc
                        raise EsAuthRejected(self._auth_rejected_text(exc, node)) from exc
                    diagnostic = exc.diagnostic or "当前账号无权访问 SQL 接口。"
                    if exc.status == 403:
                        if root is None and self.is_mrs_node(node) and huawei.loopback(node[0]):
                            summary, separator, attempts = diagnostic.partition(" 已尝试 ")
                            diagnostic = f"{summary} {huawei.LOOPBACK_HINT}{separator}{attempts}"
                        raise EsPermissionDenied(diagnostic) from exc
                    raise PermissionDenied(diagnostic) from exc
                label = FLAVORS[decision.flavor].label
                record.detail = f"{label}" + (f"，游标{'开启' if decision.cursor_paging else '关闭'}" if decision.cursor_paging is not None else "")
                recovery = [line for line in decision.evidence if line.startswith("Elasticsearch ") or "按默认" in line]
                if recovery:
                    record.detail = (f"Elasticsearch 检查 SQL 接口，已通过 {record.detail}。"
                                     "此前的尝试 " + " ".join(recovery))
                from .partial_results import inspect_partial_setting

                self.partial_results_allowed, self.partial_results_setting_message = inspect_partial_setting(client)
                self.partial_results_setting_checked = True
                decision.evidence.append(self.partial_results_setting_message)
                record.detail += "。" + self.partial_results_setting_message
                if self.partial_results_allowed is not False:
                    record.status = "warn"
            if decision.flavor == "xpack":
                self.can_cancel = self._check_cancel_privilege(client)
                self._cancel_capability_checked = True
            else:
                self.can_cancel = None
        finally:
            client.close()
        previous = str(self.connection.get("sql_flavor_resolved") or "")
        self.flavor_name = decision.flavor
        self.evidence = decision.evidence
        self.cursor_paging = (decision.cursor_paging if decision.cursor_paging is not None
                              else self._stored_cursor_paging(decision.flavor))
        facts = server_facts(root) if root is not None else {}
        self.server = {**facts, "flavor": decision.flavor, "flavor_label": FLAVORS[decision.flavor].label,
                       "evidence": list(decision.evidence), "node": f"{node[0]}:{node[1]}"}
        if previous and previous != decision.flavor:
            self.server["flavor_changed_from"] = previous
            import logging

            logging.getLogger("rubik_engine.elasticsearch").warning("Elasticsearch SQL 风味由 %s 变为 %s", previous, decision.flavor)
        updates: dict[str, Any] = {"sql_flavor_resolved": decision.flavor}
        if facts.get("version"):
            updates["server_version"] = facts["version"]
            updates["server_distribution"] = facts["distribution"] + (f" ({facts['build_flavor']})" if facts.get("build_flavor") else "")
        if decision.cursor_paging is not None:
            updates["sql_cursor_paging"] = bool(decision.cursor_paging)
        if decision.flavor == "opendistro" and self.opendistro_format.mode is not None:
            updates["sql_opendistro_format"] = self.opendistro_format.mode
        if self.is_mrs_node(node):
            updates["server_mrs_detected"] = True
        if self._cluster_uuid:
            updates["server_cluster_uuid"] = self._cluster_uuid
        self.connection_updates = updates
        if self._protocol_fallback_note:
            self.connection_updates["tls"] = False
        self.established = True

    def _reach(self, recorder: StepRecorder) -> tuple[str, int]:
        """Recover temporary DNS/TCP loss and retry a dropped TLS handshake once per node."""
        order = self.nodes.order()
        started = time.monotonic()
        deadline = started + (AUTO_PROTOCOL_BUDGET_S if self._auto_protocol and not self._protocol_checked else _RETRY_WINDOW_S)
        check = self.build_check or (lambda: None)
        tls_retry_scheduled: set[tuple[str, int]] = set()
        tls_recovery_note = ""
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            check()
            retryable: list[tuple[str, int]] = []
            try:
                node = self._reach_once(recorder, order, retryable, deadline, tls_retry_scheduled)
            except StepFailure as failure:
                if not retryable or attempt >= _MAX_ATTEMPTS:
                    if retryable:
                        _connect_progress(self.build_progress, "request_failed", attempt, time.monotonic() - started)
                    raise
                delay = _recovery_delay(attempt)
                if time.monotonic() + delay >= deadline:
                    _connect_progress(self.build_progress, "request_failed", attempt, time.monotonic() - started)
                    raise
                if isinstance(failure.cause, EsTlsPeerClosed):
                    tls_recovery_note = "上一次 TLS 握手断开"
                elif isinstance(failure.cause, EsTlsHandshakeTimeout):
                    tls_recovery_note = "上一次 TLS 握手超时"
                stage = {"resolve": "解析地址", "tcp": "建立 TCP 连接", "tls": "TLS 握手"}.get(failure.step, "建立连接")
                _connect_progress(self.build_progress, "request_retry", attempt, time.monotonic() - started, delay,
                                  stage=stage, error=failure.cause)
                _recovery_wait(delay, check)
                order = retryable
                continue
            if attempt > 1:
                _connect_progress(self.build_progress, "request_recovered", attempt, time.monotonic() - started)
                if tls_recovery_note:
                    for record in recorder.records:
                        if record.key == "tls" and record.status == "ok":
                            record.detail = f"{record.detail}。{tls_recovery_note}，重试后已恢复。"
            return node
        raise AssertionError("unreachable connect recovery state")

    def _reach_once(self, recorder: StepRecorder, order: list[tuple[str, int]],
                    retryable: list[tuple[str, int]], deadline: float,
                    tls_retry_scheduled: set[tuple[str, int]]) -> tuple[str, int]:
        """One configured-node pass, preserving p622 TLS and step diagnostics."""
        connect_s = max(1.0, min(10.0, self.timeout_s))
        last: StepFailure | None = None
        skipped: list[str] = []
        for index, node in enumerate(order):
            if time.monotonic() >= deadline and last is not None:
                raise last
            host, port = node
            try:
                with recorder.step("resolve") as record:
                    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
                    addresses = list(dict.fromkeys(info[4][0] for info in infos))
                    record.detail = f"{host} → {', '.join(addresses[:3])}"
                    if self._skipped_esmaster:
                        record.detail = ("Elasticsearch 查找服务器地址，已跳过华为 MRS EsMaster 端口 24148。"
                                         f"继续检查已配置的 EsNode。{record.detail}")
                    if skipped:
                        record.detail += f"（已跳过：{'；'.join(skipped)}）"
                with recorder.step("tcp") as record:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise EsTimeout("Elasticsearch 本次连接恢复等待已结束")
                    sock = open_socket(host, port, min(connect_s, remaining))
                    record.detail = f"{host}:{port}"
                try:
                    if self.tls.enabled:
                        with recorder.step("tls") as record:
                            protocol_deadline = time.monotonic() + AUTO_PROTOCOL_BUDGET_S
                            if self._auto_protocol:
                                sock.settimeout(min(AUTO_PROTOCOL_BUDGET_S, max(0.001, deadline - time.monotonic())))
                            try:
                                wrapped = wrap_tls(sock, host, self.tls)
                            except OSError as exc:
                                if (self._auto_protocol and wrong_protocol(exc)
                                        and confirms_plain_http(node, min(deadline, protocol_deadline))):
                                    self.tls = replace(self.tls, enabled=False)
                                    self._protocol_checked = True
                                    self._protocol_fallback_note = "Elasticsearch 已确认该地址使用明文 HTTP，自动改用 HTTP。"
                                    record.detail = self._protocol_fallback_note
                                    if self.http_trace is not None:
                                        self.http_trace(self._protocol_fallback_note)
                                    # No failed TLS step and no credentials were sent by the probe.
                                    self.nodes.succeeded(node)
                                    return node
                                # OpenSSL X509_V_ERR_HOSTNAME_MISMATCH and X509_V_ERR_IP_ADDRESS_MISMATCH.
                                if isinstance(exc, ssl.SSLCertVerificationError) and getattr(exc, "verify_code", None) in {62, 64}:
                                    raise EsTlsHostnameMismatch() from exc
                                if isinstance(exc, ssl.SSLError) and is_client_certificate_alert(exc):
                                    raise EsTlsClientCertificateRequired() from exc
                                if (isinstance(exc, (ConnectionResetError, ssl.SSLEOFError))
                                        or exc.errno in (errno.ECONNRESET, 10054) or getattr(exc, "winerror", None) == 10054):
                                    raise EsTlsPeerClosed() from exc
                                if isinstance(exc, TimeoutError) or exc.errno in (errno.ETIMEDOUT, 10060):
                                    raise EsTlsHandshakeTimeout() from exc
                                raise
                            record.detail = _cert_summary(wrapped) + f" · {self.tls.describe()}"
                            sock = wrapped
                            self._protocol_checked = True
                finally:
                    try:
                        sock.close()
                    except OSError:
                        pass
            except StepFailure as failure:
                self.nodes.failed(node)
                cause = failure.cause
                if failure.step in {"tcp", "tls"} and self.is_mrs_node(node) and huawei.loopback(host):
                    raise StepFailure(failure.step, failure.cause, f"{failure} {huawei.LOOPBACK_HINT}") from failure
                if (failure.step == "resolve" and isinstance(cause, socket.gaierror) and cause.errno == socket.EAI_AGAIN
                        or failure.step == "tcp" and isinstance(cause, OSError) and not isinstance(cause, ssl.SSLError)
                        and (isinstance(cause, (ConnectionRefusedError, ConnectionResetError, ConnectionAbortedError, TimeoutError))
                             or isinstance(cause, socket.gaierror) and cause.errno == socket.EAI_AGAIN
                             or cause.errno in {errno.ECONNREFUSED, errno.ECONNRESET, errno.ECONNABORTED, errno.ETIMEDOUT,
                                               errno.ENETDOWN, errno.ENETUNREACH, errno.EHOSTUNREACH,
                                               10050, 10051, 10053, 10054, 10060, 10061, 10065}
                             or getattr(cause, "winerror", None) in {10050, 10051, 10053, 10054, 10060, 10061, 10065})):
                    retryable.append(node)
                if (failure.step == "tls" and node not in tls_retry_scheduled
                        and isinstance(cause, (EsTlsPeerClosed, EsTlsHandshakeTimeout))):
                    retryable.append(node)
                    tls_retry_scheduled.add(node)
                last = failure
                skipped.append(f"{host}:{port} {failure}")
                if index + 1 < len(order):
                    continue
                if len(order) > 1:
                    raise StepFailure(failure.step, failure.cause, f"{len(order)} 个节点都连不上：{'；'.join(skipped)}") from failure
                raise
            self.nodes.succeeded(node)
            return node
        assert last is not None
        raise last

    def _handshake(self, recorder: StepRecorder, client: EsHttpClient, node: tuple[str, int]) -> Mapping[str, Any] | None:
        auth = self.http_auth(node[0], node=node)
        with recorder.step("handshake") as record:
            try:
                root = client.call(Op.ROOT, timeout_s=min(self.timeout_s, 30.0), retry_window_s=0).body
            except (EsError, EsTimeout) as exc:
                if isinstance(exc, EsError) and is_auth_rejected(exc):
                    if self.auth_method == "none":
                        raise AuthRequired(self._auth_rejected_text(exc, node), tuple(auth_schemes(exc.www_authenticate))) from exc
                    raise EsAuthRejected(self._auth_rejected_text(exc, node)) from exc
                self.root_evidence = getattr(exc, "diagnostic", None) or "未能读取 GET /。"
                record.detail = f"{self.root_evidence} 继续使用同一账号检查 SQL 接口。"
                return None
            except AuthRejected:
                # Keep the typed local auth stop and its corrective instructions.
                # A transport diagnostic describes the operation but cannot
                # replace the password/account-lock explanation.
                raise
            except EsTlsHandshakeError as exc:
                raise StepFailure("tls", exc) from exc
            except RequestConnectionError as exc:
                cause = exc.args[0] if exc.args else None
                if (not self.tls.enabled and isinstance(cause, ProtocolError)
                        and any(isinstance(item, (RemoteDisconnected, ConnectionResetError)) for item in cause.args)):
                    raise EsPlaintextPeerClosed(
                        f"Elasticsearch 确认连接协议，GET {self.path_prefix}/，未收到 HTTP 响应。"
                        "服务端断开了明文 HTTP 连接。请核对端口是否要求 HTTPS（TLS）。如果要求，请启用 HTTPS 并核对证书设置。"
                    ) from exc
                raise
            except ConnectError as exc:
                raise ConnectError(getattr(exc, "diagnostic", None) or str(exc)) from exc
            facts = server_facts(root)
            self.root_evidence = ""
            record.detail = f"{auth.describe()} · {facts['distribution']} {facts['version']}"
            return root

    def _auth_rejected_text(self, exc: EsError, node: tuple[str, int] | None = None) -> str:
        offered = auth_schemes(exc.www_authenticate)
        sent = _AUTH_LABEL.get(self.auth_method, self.auth_method)
        text = (exc.diagnostic or f"服务端拒绝了身份（HTTP {exc.status}）。").rstrip("。")
        if offered:
            text += f"。服务端接受的认证方式为 {', '.join(offered)}"
            if self.auth_method not in ("none", "pki") and sent not in offered:
                text += f"，而这次发的是 {sent}"
        elif self.auth_method == "none":
            text += "。请先选择服务端要求的认证方式"
        if self.auth_method == "kerberos":
            text += "。请核对服务主体（SPN）、Realm 和票据时钟"
        elif self.auth_method == "basic":
            text += "。请管理员核对账号是否已锁定，以及服务端要求的密码格式"
        elif self.auth_method == "api_key":
            text += "。请确认 API Key 有效且未撤销。如使用 X-Pack，请管理员核对 xpack.security.authc.api_key.enabled"
        if node is not None and (hint := self.mrs_auth_hint(node)):
            text += "。" + hint.rstrip("。")
        return text + "。"

    @staticmethod
    def _check_cancel_privilege(client: EsHttpClient, timeout_s: float = 15.0) -> bool | None:
        try:
            body = client.call(Op.HAS_PRIVILEGES, body={"cluster": [CANCEL_ACTION]}, timeout_s=min(15.0, timeout_s),
                               retry_window_s=0, max_attempts=1).body or {}
        except (EsError, EsTimeout, ConnectError):
            return None
        cluster = body.get("cluster")
        value = cluster.get(CANCEL_ACTION) if isinstance(cluster, Mapping) else None
        return value if isinstance(value, bool) else None

    @staticmethod
    def _check_non_xpack_cancel_capability(client: EsHttpClient, timeout_s: float = 15.0) -> bool:
        """Confirm task list + task cancel authorization without X-Pack _has_privileges.

        Uses a synthetic non-existent task id (rubiksql_probe:0) so no real user or
        cluster task is ever affected. Security filters authorize cluster:admin/tasks/cancel
        before task lookup, returning 403 when denied and 200/404 resource_not_found when permitted.
        """
        from .errors import is_endpoint_missing, is_permission_denied

        budget = float(timeout_s)
        if budget <= 0:
            return False
        deadline = time.monotonic() + budget
        remaining = min(budget, deadline - time.monotonic())
        if remaining <= 0:
            return False
        try:
            client.call(Op.TASKS_LIST, timeout_s=min(5.0, remaining),
                        retry_window_s=0, max_attempts=1)
        except (EsError, EsTimeout, ConnectError):
            return False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        try:
            body = client.call(Op.TASK_CANCEL, task="rubiksql_probe:0", timeout_s=min(5.0, budget, remaining),
                               retry_window_s=0, max_attempts=1).body or {}
        except EsError as exc:
            if is_auth_rejected(exc) or is_permission_denied(exc):
                return False
            if exc.status == 404 and "resource_not_found_exception" in exc.kinds():
                reason = f"{exc.reason} {exc.details or ''}".lower()
                if "task" in reason or "node" in reason or "rubiksql_probe" in reason:
                    return True
            if is_endpoint_missing(exc):
                return False
            return False
        except (EsTimeout, ConnectError):
            return False
        failures = list(body.get("node_failures") or []) + list(body.get("task_failures") or [])
        for failure in failures:
            if not isinstance(failure, Mapping):
                continue
            kind = str(failure.get("type") or "").lower()
            reason = str(failure.get("reason") or "").lower()
            if "security" in kind or "unauthorized" in reason or "no permissions" in reason:
                return False
        return True

    def confirm_cancel_capability(self, timeout_s: float) -> bool | None:
        """Confirm task cancellation capability within the probe budget, cached per runtime.

        X-Pack uses _security/user/_has_privileges; non-X-Pack clusters (OpenDistro,
        OpenSearch, ES 6.x OSS / NLPchina) verify GET /_tasks and POST /_tasks/<probe>/_cancel.
        Unknown/denied outcomes never authorize timed probes and are not retried in this runtime.
        """
        if self.can_cancel is not None or self._cancel_capability_checked:
            return self.can_cancel
        if self._mrs_detected or any(self.is_mrs_node(node) for node in self.nodes.nodes):
            self._cancel_capability_checked = True
            return None
        budget = float(timeout_s)
        started = time.monotonic()
        if budget <= 0 or not self._establish_lock.acquire(timeout=budget):
            return None
        client = None
        attempted = False
        try:
            if self.can_cancel is not None or self._cancel_capability_checked:
                return self.can_cancel
            remaining = budget - (time.monotonic() - started)
            if remaining <= 0:
                return None
            attempted = True
            client = self.client()
            if self._mrs_detected or any(self.is_mrs_node(node) for node in self.nodes.nodes):
                return None
            remaining = budget - (time.monotonic() - started)
            if remaining <= 0:
                return None
            flavor = getattr(self, "flavor_name", "xpack")
            if flavor == "xpack":
                self.can_cancel = self._check_cancel_privilege(client, remaining)
            else:
                self.can_cancel = self._check_non_xpack_cancel_capability(client, remaining)
            return self.can_cancel
        except Exception:
            self.can_cancel = None
            return None
        finally:
            if attempted:
                self._cancel_capability_checked = True
            try:
                if client is not None:
                    client.close()
            finally:
                self._establish_lock.release()

    def facts(self) -> dict[str, Any]:
        return dict(self.server)
