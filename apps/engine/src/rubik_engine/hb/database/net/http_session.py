"""``requests.Session`` 的唯一造法：三档证书校验、客户端证书、TLS 版本、认证、超时、不走环境代理。

``ca`` 一档（校验证书链、不校验主机名）在 requests 上只能这样做：把 :func:`.tls.ssl_context` 交给 urllib3，并告诉
urllib3 不再自己比对主机名（``assert_hostname=False``）。
"""

from __future__ import annotations

import threading
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool

from .http_auth import HttpAuth
from .tls import TlsOptions, ssl_context

__all__ = ["make_session"]

_warned_lock = threading.Lock()
_warned_hosts: set[str] = set()


def _first_insecure(host: str) -> bool:
    with _warned_lock:
        if host in _warned_hosts:
            return False
        _warned_hosts.add(host)
        return True


class _OncePerHostPool(HTTPSConnectionPool):
    """off 档的连接池：urllib3 每个请求都发一条 ``InsecureRequestWarning``，这里改成进程内每个主机只发第一条。

    只在 off 档会话里用，不改 ``warnings`` 的过滤器，其他告警（包括别处不校验证书的请求）照旧。
    """

    def _validate_conn(self, conn: Any) -> None:
        if _first_insecure(str(self.host)):
            super()._validate_conn(conn)
            return
        # 与父类相同的建连检查，只是不再发同一条告警
        HTTPConnectionPool._validate_conn(self, conn)
        if conn.is_closed:
            conn.connect()


class _TlsAdapter(HTTPAdapter):
    def __init__(self, tls: TlsOptions, **kwargs: Any) -> None:
        self._tls = tls
        super().__init__(**kwargs)

    def _tls_kwargs(self) -> dict[str, Any]:
        out: dict[str, Any] = {"ssl_context": ssl_context(self._tls)}
        if self._tls.verify != "full":
            out["assert_hostname"] = False
        return out

    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        kwargs.update(self._tls_kwargs())
        super().init_poolmanager(*args, **kwargs)
        if self._tls.verify == "off":
            self.poolmanager.pool_classes_by_scheme = {**self.poolmanager.pool_classes_by_scheme, "https": _OncePerHostPool}

    def proxy_manager_for(self, proxy: str, **kwargs: Any) -> Any:
        kwargs.update(self._tls_kwargs())
        return super().proxy_manager_for(proxy, **kwargs)


class _Session(requests.Session):
    """没给 ``timeout`` 的请求用建会话时定的 (连接, 读取) 超时。"""

    def __init__(self, timeout: tuple[float | None, float | None] | None) -> None:
        super().__init__()
        self._default_timeout = timeout

    def request(self, method: str, url: str, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        if kwargs.get("timeout") is None and self._default_timeout is not None:
            kwargs["timeout"] = self._default_timeout
        return super().request(method, url, *args, **kwargs)


def make_session(
    tls: TlsOptions,
    auth: HttpAuth | None,
    *,
    connect_timeout_s: float | None = None,
    read_timeout_s: float | None = None,
    user_agent: str = "RubikSQL",
) -> requests.Session:
    timeout = None if connect_timeout_s is None and read_timeout_s is None else (connect_timeout_s, read_timeout_s)
    session = _Session(timeout)
    session.trust_env = False  # 客户机的 HTTPS_PROXY 不能截走内网请求；要代理时作为将来的连接字段
    session.headers["User-Agent"] = user_agent
    if tls.enabled:
        session.mount("https://", _TlsAdapter(tls))
        session.verify = (tls.ca_file or True) if tls.verify != "off" else False
        if tls.client_cert_file and tls.client_key_file:
            session.cert = (tls.client_cert_file, tls.client_key_file)
    if auth is not None:
        session.auth = auth.requests_auth()
    return session
