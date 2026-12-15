"""ZooKeeper 发现：匿名（或 Kerberos）读 HiveServer2 注册的 znode，解析发布的地址与配置。

节点名 ``serverUri=host:port;version=…;sequence=…``；Hive 2+ 的 znode 数据是 ``key=value;key=value``
（``hive.server2.zookeeper.publish.configs``）。每次发现是一次短连接，不长连、不 watch；结果按数据源缓存 60 秒，
任何一次连接失败立即失效。
"""

from __future__ import annotations

import json
import logging
import random
import threading
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..runtime import runtime_dir

__all__ = ["DiscoveryError", "Node", "discover", "invalidate", "last", "remember"]

_TTL_S = 60.0
_STALE_RETRY_S = 30.0
_LOCK = threading.Lock()
_LOG = logging.getLogger(__name__)
_CACHE: dict[tuple[Any, ...], tuple[float, list[Node]]] = {}
_LAST: dict[str, dict[str, Any]] = {}
#: 每个数据源最近一次接触 ZooKeeper 的结果（成功失败都记）：{at, ok, error, quorum}；详情页据此回答「ZooKeeper 通不通」
_LAST_ATTEMPT: dict[str, dict[str, Any]] = {}


def remember(source_key: str, info: dict[str, Any] | None) -> None:
    """记住某数据源最近一次成功发现的结果（详情页展示）。"""
    if info:
        with _LOCK:
            _LAST[source_key] = dict(info)


def last(source_key: str) -> dict[str, Any] | None:
    with _LOCK:
        info = _LAST.get(source_key)
    return dict(info) if info else None


def last_attempt(source_key: str) -> dict[str, Any] | None:
    with _LOCK:
        info = _LAST_ATTEMPT.get(source_key)
    return dict(info) if info else None


def _note_attempt(source_key: str | None, quorum: list[tuple[str, int]], *, ok: bool, error: str | None, source: str) -> None:
    if not source_key:
        return
    with _LOCK:
        _LAST_ATTEMPT[source_key] = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "ok": ok,
            "error": error,
            "source": source,
            "quorum": ",".join(f"{host}:{port}" for host, port in quorum),
        }


def forget(source_key: str) -> None:
    with _LOCK:
        _LAST.pop(source_key, None)
        _LAST_ATTEMPT.pop(source_key, None)


class DiscoveryError(RuntimeError):
    """发现失败；message 可对外。``unreachable``：ZooKeeper 本身连不上或读失败（而不是它明确答复「没有」）。"""

    def __init__(self, message: str, *, unreachable: bool = False) -> None:
        super().__init__(message)
        self.unreachable = unreachable


@dataclass(frozen=True, slots=True)
class Node:
    host: str
    port: int
    transport: str | None = None  # binary | http | None（znode 未发布）
    tls: bool | None = None
    auth: str | None = None
    principal: str | None = None
    http_path: str | None = None
    version: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


#: 本次返回的节点从哪来：``live`` 刚读的 / ``cache`` 60 秒共享缓存 / ``stale_memory`` ZooKeeper 不可达沿用内存旧节点 / ``stale_disk`` 沿用磁盘副本
_last_source: dict[str, str] = {}


def discover(
    quorum: list[tuple[str, int]], namespace: str, *, timeout_s: float, creds: Any = None, zk_principal: str | None = None, allow_stale: bool = False, source_key: str | None = None
) -> list[Node]:
    """返回在线节点（随机顺序，便于分担）。

    ``allow_stale``：ZooKeeper 连不上时沿用上一次发现的节点。HiveServer2 往往还在线，一次 ZooKeeper 抖动不该让查询失败；
    连接测试不开它——管理员测的就是 ZooKeeper 通不通。``source_key`` 给了就记下这次接触 ZooKeeper 的结果（``last_attempt``）。
    """
    key = (tuple(quorum), namespace)
    now = time.monotonic()
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None and cached[0] > now:
            nodes = list(cached[1])
            random.shuffle(nodes)
            if source_key:
                _last_source[source_key] = _last_source.get(source_key) or "cache"
            return nodes
    try:
        nodes = _read(quorum, namespace, timeout_s=timeout_s, creds=creds, zk_principal=zk_principal)
    except DiscoveryError as exc:
        from_memory = bool(cached)
        stale = (list(cached[1]) if cached else _load(key)) if allow_stale and exc.unreachable else []
        _note_attempt(source_key, quorum, ok=False, error=str(exc), source="stale_memory" if from_memory else "stale_disk" if stale else "none")
        if not stale:
            raise
        with _LOCK:
            # 半分钟内不再去等 ZooKeeper 的超时，否则它恢复之前每条查询都要多等 10 秒
            _CACHE[key] = (time.monotonic() + _STALE_RETRY_S, list(stale))
            if source_key:
                _last_source[source_key] = "stale_memory" if from_memory else "stale_disk"
        _LOG.warning("ZooKeeper unreachable (%s); reusing %d previously discovered HiveServer2 node(s)", exc, len(stale))
        random.shuffle(stale)
        return stale
    with _LOCK:
        _CACHE[key] = (time.monotonic() + _TTL_S, list(nodes))
        if source_key:
            _last_source[source_key] = "live"
    _note_attempt(source_key, quorum, ok=True, error=None, source="live")
    _save(key, nodes)
    random.shuffle(nodes)
    return nodes


def source_of(source_key: str | None) -> str:
    """最近一次 ``discover`` 为该数据源返回的节点来源（见 ``_last_source``）。"""
    with _LOCK:
        return _last_source.get(source_key or "", "live")


def invalidate(quorum: list[tuple[str, int]], namespace: str) -> None:
    """下次重新读 ZooKeeper；旧节点留着，读不到时还能回退。"""
    with _LOCK:
        cached = _CACHE.get((tuple(quorum), namespace))
        if cached is not None:
            _CACHE[(tuple(quorum), namespace)] = (0.0, cached[1])


def _file() -> Path:
    return runtime_dir() / "hive-discovery.json"


def _name(key: tuple[Any, ...]) -> str:
    return ",".join(f"{host}:{port}" for host, port in key[0]) + "/" + key[1]


def _load(key: tuple[Any, ...]) -> list[Node]:
    """引擎重启后内存里没有旧节点，从数据目录读回上次成功发现的结果。"""
    try:
        rows = json.loads(_file().read_text(encoding="utf-8")).get(_name(key)) or []
        return [Node(**row) for row in rows]
    except (OSError, ValueError, TypeError, AttributeError):
        return []


def _save(key: tuple[Any, ...], nodes: list[Node]) -> None:
    rows = sorted((n.as_dict() for n in nodes), key=lambda row: (row["host"], row["port"]))
    with _LOCK:
        try:
            path = _file()
            try:
                known = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                known = {}
            if not isinstance(known, dict):
                known = {}
            if known.get(_name(key)) == rows:
                return
            known[_name(key)] = rows
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(known, ensure_ascii=False), encoding="utf-8")
            temp.replace(path)
        except OSError:
            pass  # 只是回退用的副本，写不了不影响这次连接


def _read(quorum: list[tuple[str, int]], namespace: str, *, timeout_s: float, creds: Any, zk_principal: str | None) -> list[Node]:
    from kazoo.client import KazooClient
    from kazoo.exceptions import KazooException, NoAuthError, NoNodeError
    from kazoo.handlers.threading import KazooTimeoutError

    hosts = ",".join(f"{host}:{port}" for host, port in quorum)
    timeout = max(2.0, min(10.0, timeout_s))
    kwargs: dict[str, Any] = {"hosts": hosts, "timeout": timeout, "read_only": True, "connection_retry": {"max_tries": 1}}
    if zk_principal:
        kwargs["sasl_options"] = {"mechanism": "GSSAPI", "service": "zookeeper", "principal": zk_principal}
    client = KazooClient(**kwargs)
    path = "/" + namespace.strip("/")
    try:
        try:
            client.start(timeout=timeout)
        except KazooTimeoutError:
            raise DiscoveryError(f"连不上 ZooKeeper（{hosts}），请检查地址、端口与网络", unreachable=True) from None
        except ImportError as exc:
            raise DiscoveryError(f"ZooKeeper 的 Kerberos 认证缺少依赖：{exc}") from None
        try:
            children = client.get_children(path)
        except NoNodeError:
            raise DiscoveryError(f"ZooKeeper 里没有 {path}，请核对命名空间（hive.server2.zookeeper.namespace）") from None
        except NoAuthError:
            raise DiscoveryError(f"没有权限读取 ZooKeeper 的 {path}：znode 不是匿名可读，需要 ZooKeeper 的 Kerberos 认证") from None
        nodes: list[Node] = []
        for child in children:
            try:
                data, _ = client.get(f"{path}/{child}")
            except (NoNodeError, NoAuthError):
                data = b""
            node = parse_node(child, data)
            if node is not None:
                nodes.append(node)
    except KazooException as exc:
        raise DiscoveryError(f"读取 ZooKeeper 失败：{type(exc).__name__}", unreachable=True) from None
    finally:
        try:
            client.stop()
            client.close()
        except Exception:  # noqa: BLE001
            pass
    if not nodes:
        raise DiscoveryError(f"ZooKeeper 的 {path} 下没有在线的 HiveServer2")
    return nodes


def parse_node(name: str, data: bytes | None) -> Node | None:
    """节点名 + 数据 → Node；两者都解析不出地址时返回 None。"""
    fields = _kv(name)
    conf = _kv((data or b"").decode("utf-8", "replace"))
    host: str | None = None
    port: int | None = None
    uri = fields.get("serverUri") or conf.get("serverUri")
    if uri and ":" in uri:
        h, _, p = uri.rpartition(":")
        if p.isdigit():
            host, port = h.strip("[]"), int(p)
    mode = (conf.get("hive.server2.transport.mode") or "").strip().lower() or None
    if mode not in (None, "binary", "http"):
        mode = None
    bind = conf.get("hive.server2.thrift.bind.host")
    if bind:
        host = bind
    conf_port = conf.get("hive.server2.thrift.http.port") if mode == "http" else conf.get("hive.server2.thrift.port")
    if conf_port and conf_port.isdigit():
        port = int(conf_port)
    if not host or not port:
        return None
    tls_raw = conf.get("hive.server2.use.SSL")
    tls = None if tls_raw is None else tls_raw.strip().lower() == "true"
    auth_raw = (conf.get("hive.server2.authentication") or "").strip().lower() or None
    auth = {"none": "none", "nosasl": "nosasl", "ldap": "ldap", "custom": "ldap", "pam": "ldap", "kerberos": "kerberos", "jwt": "jwt"}.get(auth_raw or "", auth_raw)
    return Node(
        host=host,
        port=port,
        transport=mode,
        tls=tls,
        auth=auth,
        principal=conf.get("hive.server2.authentication.kerberos.principal") or None,
        http_path=conf.get("hive.server2.thrift.http.path") or None,
        version=fields.get("version") or conf.get("hive.server2.version"),
    )


def _kv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in text.split(";"):
        key, sep, value = part.partition("=")
        if sep and key.strip():
            out[key.strip()] = value.strip()
    return out
