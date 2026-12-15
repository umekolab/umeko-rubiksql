"""静态加密：模型密钥与数据源连接信息用 Fernet 加密后存 engine.db。"""

from __future__ import annotations

import base64
import hashlib

from cryptography.fernet import Fernet, InvalidToken

from ..errors import EngineError


class Secrets:
    def __init__(self, secret_key: str) -> None:
        raw = secret_key.encode()
        try:
            # 接受标准 32 字节 urlsafe-base64 的 Fernet 密钥；否则把任意字符串派生成密钥
            key = raw if len(base64.urlsafe_b64decode(raw + b"=" * (-len(raw) % 4))) == 32 else None
        except Exception:
            key = None
        if key is None:
            key = base64.urlsafe_b64encode(hashlib.sha256(raw).digest())
        self._fernet = Fernet(key)
        self.fingerprint = hashlib.sha256(key).hexdigest()[:16]

    def encrypt(self, text: str) -> str:
        return self._fernet.encrypt(text.encode()).decode()

    def decrypt(self, token: str) -> str:
        try:
            return self._fernet.decrypt(token.encode()).decode()
        except InvalidToken as exc:
            raise EngineError("密钥已更换，现有配置无法解密", code="secret_key_mismatch") from exc
