"""证书物化：连接参数里的 PEM 文本 → 受管文件（所有走 TLS 的连接器共用）。

文件按内容 sha256 命名、0600、写临时文件再 rename；多个数据源共用同一张 CA 时是同一个文件。删除数据源不删证书：
按内容寻址、无秘密、可共用。

客户端证书（mTLS）含私钥，按数据源存 ``certs/client/<source_key>.{crt,key}``（0600，内容相同不重写），删源时
:func:`forget_client_cert`。
"""

from __future__ import annotations

import hashlib
import os
import re
import ssl
import tempfile
from pathlib import Path

from ..config import DatabaseOpenError
from ..runtime import runtime_dir

__all__ = ["forget_client_cert", "materialize_ca", "materialize_client_cert"]


def materialize_ca(pem: str) -> Path:
    """把 PEM 文本写成受管文件并返回路径；解析不了的 PEM 抛 ``DatabaseOpenError``。"""
    text = pem.strip() + "\n"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    directory = runtime_dir() / "certs"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = directory / f"{digest}.pem"
    if not path.is_file():
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".ca-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
        except Exception:
            Path(tmp).unlink(missing_ok=True)
            raise
    try:
        ssl.create_default_context(cafile=str(path))
    except (ssl.SSLError, OSError) as exc:
        path.unlink(missing_ok=True)
        raise DatabaseOpenError("CA 证书无法解析，请确认是 PEM 格式的证书文本") from exc
    return path


def _client_dir() -> Path:
    directory = runtime_dir() / "certs" / "client"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    return directory


def _safe(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", key)[:80]


def _write_private(path: Path, text: str) -> None:
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".client-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except Exception:
        Path(tmp).unlink(missing_ok=True)
        raise


def materialize_client_cert(source_key: str, cert_pem: str, key_pem: str) -> tuple[Path, Path]:
    """客户端证书链与私钥 → ``certs/client/<source_key>.{crt,key}``；两者对不上或私钥带口令时抛 ``DatabaseOpenError``。"""
    directory = _client_dir()
    cert_path = directory / f"{_safe(source_key)}.crt"
    key_path = directory / f"{_safe(source_key)}.key"
    _write_private(cert_path, cert_pem.strip() + "\n")
    _write_private(key_path, key_pem.strip() + "\n")
    try:
        ssl.create_default_context().load_cert_chain(str(cert_path), str(key_path), password=lambda: b"")
    except (ssl.SSLError, OSError) as exc:
        forget_client_cert(source_key)
        raise DatabaseOpenError("客户端证书与私钥无法加载：请确认是 PEM 格式、两者配对，且私钥没有口令") from exc
    return cert_path, key_path


def forget_client_cert(source_key: str) -> None:
    """删源时清掉该源的客户端证书（幂等）。"""
    directory = runtime_dir() / "certs" / "client"
    for suffix in (".crt", ".key"):
        (directory / f"{_safe(source_key)}{suffix}").unlink(missing_ok=True)
