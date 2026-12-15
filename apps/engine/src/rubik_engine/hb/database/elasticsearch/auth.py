"""ES authentication recovery and a durable stop after rejected Basic credentials.

The guard is shared by connection tests, saves, checks and builds. Only an
explicit password correction may reopen a blocked identity; rejected passwords
remain denied. No credentials, response bodies or cookies are logged.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout as LockTimeout

from ....storage.crypto import Secrets
from ..net import kerberos
from ..net.errors import AuthRejected, ConnectError
from ..runtime import runtime_dir
from .errors import AWS_NETWORK_POLICY_HINT, AWS_SIGV4_UNSUPPORTED, aws_policy_refusal

_REJECTED = (
    "账号口令被服务端拒绝（HTTP 401），也可能是账号已锁定或密码格式不符。"
    "为避免连续错误导致锁号，已暂停这个数据源账号的所有 Basic 请求，包括再次测试、保存检查和构建。"
    "请先让管理员确认账号未锁定及密码格式，再在「修改连接」中明确填写更正后的密码并保存；"
    "相同的已拒绝密码不会再次发送。"
)
_CORRECTION_USED = (
    "这个数据源账号已经在首次拒绝后用更正密码尝试过一次，仍收到 HTTP 401。"
    "为避免账号锁定，已停止后续密码尝试；请管理员确认账号状态并处理，勿反复点击测试或更换密码试探。"
)


class BasicAuthBlocked(AuthRejected):
    """A local stop, not a network failure eligible for node failover."""

    status = 401

    def __init__(self, message: str, *, correction_exhausted: bool = False, request_sent: bool = False,
                 admin_hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.correction_exhausted = correction_exhausted
        self.request_sent = request_sent
        self.admin_hint = admin_hint

    def __str__(self) -> str:
        return getattr(self, "diagnostic", None) or super().__str__()


def _identity(connection: Mapping[str, Any]) -> str:
    from .runtime import parse_nodes

    hosts = sorted({(host.lower().rstrip("."), port) for host, port in parse_nodes(connection.get("hosts"))})
    # Transient test/doctor ids are intentionally excluded. Host order, auth
    # method spelling and SQL flavor cannot reset an account's rejection state.
    return json.dumps([hosts, str(connection.get("username") or "")], ensure_ascii=True, separators=(",", ":"))


def _directory() -> Path:
    directory = runtime_dir() / "es-auth"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return directory


@contextmanager
def _database() -> Iterator[sqlite3.Connection]:
    path = _directory() / "basic-guard.sqlite3"
    db = sqlite3.connect(path, timeout=30)
    try:
        os.chmod(path, 0o600)
        db.execute("CREATE TABLE IF NOT EXISTS accounts (identity TEXT PRIMARY KEY, lock_id TEXT NOT NULL, "
                   "blocked INTEGER NOT NULL DEFAULT 0, failures INTEGER NOT NULL DEFAULT 0, "
                   "rejected_enc TEXT, allowed_enc TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS account_refusals (identity TEXT PRIMARY KEY, cause TEXT NOT NULL)")
        db.commit()
        with db:
            yield db
    finally:
        db.close()


def _account(identity: str) -> tuple[Path, str]:
    with _database() as db:
        db.execute("INSERT OR IGNORE INTO accounts(identity, lock_id) VALUES (?, ?)", (identity, uuid.uuid4().hex))
        row = db.execute("SELECT lock_id FROM accounts WHERE identity = ?", (identity,)).fetchone()
    assert row is not None
    return _directory() / (row[0] + ".lock"), identity


def _secrets() -> Secrets:
    key = os.environ.get("RUBIK_SECRET_KEY")
    if not key:
        raise BasicAuthBlocked("无法安全保存认证拒绝状态，已停止 Basic 请求；请管理员检查引擎 RUBIK_SECRET_KEY 配置。")
    return Secrets(key)


def _passwords(token: str | None) -> list[str]:
    return json.loads(_secrets().decrypt(token)) if token else []


def _blocked(db: sqlite3.Connection, identity: str, failures: int, *, request_sent: bool = False) -> BasicAuthBlocked:
    exhausted = failures >= 2
    known = db.execute("SELECT cause FROM account_refusals WHERE identity = ?", (identity,)).fetchone()
    message = _CORRECTION_USED if exhausted else _REJECTED
    hint = None
    if known == ("network_policy",):
        message = (
            "AWS OpenSearch Serverless 的网络策略拒绝访问（HTTP 401）。为避免锁号，已暂停这个账号的后续 Basic 请求。"
            f"{AWS_NETWORK_POLICY_HINT}。{AWS_SIGV4_UNSUPPORTED}。"
        )
        hint = f"{AWS_NETWORK_POLICY_HINT}。请使用本产品支持的认证入口。"
    return BasicAuthBlocked(message, correction_exhausted=exhausted, request_sent=request_sent, admin_hint=hint)


def _check(db: sqlite3.Connection, identity: str, password: str) -> None:
    blocked, rejected, allowed, failures = db.execute(
        "SELECT blocked, rejected_enc, allowed_enc, failures FROM accounts WHERE identity = ?", (identity,),
    ).fetchone()
    if blocked or password in _passwords(rejected):
        raise _blocked(db, identity, failures)
    # After a correction, queued runtimes containing a different password must
    # not sneak a second credential into the reopened source.
    if allowed and password != _secrets().decrypt(allowed):
        raise BasicAuthBlocked(_REJECTED)


def authorize_password_correction(connection: Mapping[str, Any], *, secrets: Secrets | None = None) -> None:
    """Permit one explicitly submitted replacement password, never an old rejection.

    Called only by the existing user-driven update-connection API, before its
    probe. It does not send a request or clear the rejection history.
    """
    if str(connection.get("auth") or "basic") != "basic":
        return
    identity = _identity(connection)
    lock_path, _ = _account(identity)
    password = str(connection.get("password") or "")
    with FileLock(str(lock_path), timeout=30), _database() as db:
        rejected, blocked, failures, allowed = db.execute(
            "SELECT rejected_enc, blocked, failures, allowed_enc FROM accounts WHERE identity = ?", (identity,),
        ).fetchone()
        cipher = secrets or _secrets()
        previous = json.loads(cipher.decrypt(rejected)) if rejected else []
        if password in previous:
            raise _blocked(db, identity, failures)
        if failures >= 2:
            raise _blocked(db, identity, failures)
        if not blocked and not allowed:
            return
        if not password:
            raise BasicAuthBlocked(_REJECTED)
        db.execute("UPDATE accounts SET blocked = 0, allowed_enc = ? WHERE identity = ?", (cipher.encrypt(password), identity))


class _CookieOnlyAuth:
    def __call__(self, request: Any) -> Any:
        request.headers.pop("Authorization", None)
        return request


def _has_cookie(session: Any, url: str) -> bool:
    from requests import Request
    from requests.cookies import RequestsCookieJar, get_cookie_header

    jar = getattr(session, "cookies", None)
    if jar is None:
        return False
    fresh = RequestsCookieJar()
    expires_before = time.time() + 1.0
    for cookie in jar:
        if cookie.expires is None or cookie.expires > expires_before:
            fresh.set_cookie(cookie)
    return bool(get_cookie_header(fresh, Request("GET", url).prepare()))


def _clear_url_cookies(session: Any, url: str) -> None:
    from requests import Request
    from requests.cookies import RequestsCookieJar, get_cookie_header

    jar = getattr(session, "cookies", None)
    if jar is None:
        return
    request = Request("GET", url).prepare()
    for cookie in list(jar):
        single = RequestsCookieJar()
        single.set_cookie(cookie)
        if get_cookie_header(single, request):
            jar.clear(cookie.domain, cookie.path, cookie.name)


def _kerberos_request_auth(runtime: Any, host: str, node: tuple[str, int] | None) -> Any:
    by_node = getattr(runtime, "kerberos_requests_auth", None)
    return by_node(node) if node is not None and by_node is not None else runtime.requests_auth(host)


def _refresh_kerberos(runtime: Any, host: str, node: tuple[str, int] | None) -> Any:
    cfg = kerberos.KerberosConfig.from_connection(runtime.connection)
    try:
        kerberos.credentials(runtime.source_key, cfg, force_refresh=True)
        with runtime._lock:
            runtime._auth.clear()
        return _kerberos_request_auth(runtime, host, node)
    except kerberos.KerberosError as exc:
        raise AuthRejected(f"Kerberos 认证失效，使用已保存凭据重新取票失败：{exc}") from None


def authenticated_request(runtime: Any, session: Any, host: str, method: str, url: str, *,
                          node: tuple[str, int] | None = None, **kwargs: Any) -> Any:
    """Send once for Basic; reuse cookies and renew/retry at most once for Kerberos."""
    connection = getattr(runtime, "connection", {})
    method_name = str(connection.get("auth") or getattr(runtime, "auth_method", "none"))
    if method_name == "basic":
        identity = _identity(connection)
        lock_path, _ = _account(identity)
        password = str(connection.get("password") or "")
        # Validate encryption availability before any failed call can escape
        # persistence. Fail closed if the configured key cannot decrypt state.
        cipher = _secrets()
        timeout = getattr(kwargs.get("timeout"), "total", None)
        wait = float(timeout) if isinstance(timeout, (int, float)) else 30.0
        start = time.monotonic()
        try:
            with FileLock(str(lock_path), timeout=max(0.0, wait)), _database() as db:
                _check(db, identity, password)
                # Include queue time in the existing transport deadline.
                remaining = wait - (time.monotonic() - start)
                if remaining <= 0:
                    raise ConnectError("等待同一数据源的认证请求超过时限，请稍后再试")
                if timeout is not None:
                    from urllib3.util import Timeout
                    kwargs["timeout"] = Timeout(total=remaining, connect=min(10.0, remaining), read=remaining)
                response = session.request(method, url, auth=runtime.requests_auth(host), **kwargs)
                if response.status_code == 401:
                    policy = aws_policy_refusal(401, getattr(response, "headers", None))
                    response.close()
                    row = db.execute("SELECT rejected_enc FROM accounts WHERE identity = ?", (identity,)).fetchone()
                    rejected = _passwords(row[0])
                    if password not in rejected:
                        rejected.append(password)
                    db.execute("UPDATE accounts SET blocked = 1, failures = failures + 1, rejected_enc = ? WHERE identity = ?",
                               (cipher.encrypt(json.dumps(rejected)), identity))
                    if policy == "network_policy":
                        db.execute("INSERT OR REPLACE INTO account_refusals(identity, cause) VALUES (?, ?)", (identity, policy))
                    else:
                        db.execute("DELETE FROM account_refusals WHERE identity = ?", (identity,))
                    # Commit before raising; queued callers must see the stop.
                    db.commit()
                    failures = db.execute("SELECT failures FROM accounts WHERE identity = ?", (identity,)).fetchone()[0]
                    raise _blocked(db, identity, failures, request_sent=True)
                return response
        except BasicAuthBlocked as exc:
            build_hint = getattr(runtime, "mrs_auth_hint", None)
            hint = build_hint(node) if build_hint is not None and node is not None else ""
            if hint:
                raise BasicAuthBlocked(f"{exc} {hint}", correction_exhausted=exc.correction_exhausted,
                                       request_sent=exc.request_sent, admin_hint=exc.admin_hint) from None
            raise
        except LockTimeout:
            raise ConnectError("同一数据源的认证请求尚未结束，已停止这次请求；请稍后再试") from None
    if method_name == "kerberos":
        started = time.monotonic()
        renew = getattr(runtime, "renew_kerberos_due", None)
        used_cookie = _has_cookie(session, url) and not (renew is not None and renew())
        if not used_cookie:
            _clear_url_cookies(session, url)
        auth = _CookieOnlyAuth() if used_cookie else _kerberos_request_auth(runtime, host, node)
        response = session.request(method, url, auth=auth, **kwargs)
        if response.status_code != 401:
            return response
        response.close()
        # A rejected cookie must not accompany the renewed SPNEGO exchange.
        # Only this connection's session jar is affected, never another source.
        _clear_url_cookies(session, url)
        switch = getattr(runtime, "select_http_spn", None)
        fresh = (_kerberos_request_auth(runtime, host, node)
                 if not used_cookie and node is not None and switch is not None and switch(node)
                 else _refresh_kerberos(runtime, host, node))
        total = getattr(kwargs.get("timeout"), "total", None)
        if isinstance(total, (int, float)):
            from urllib3.util import Timeout
            remaining = total - (time.monotonic() - started)
            if remaining <= 0:
                from .client import EsTimeout
                raise EsTimeout("Kerberos 重新认证已达到请求时限")
            kwargs["timeout"] = Timeout(total=remaining, connect=min(10.0, remaining), read=remaining)
        return session.request(method, url, auth=fresh, **kwargs)
    return session.request(method, url, auth=runtime.requests_auth(host), **kwargs)
