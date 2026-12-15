"""SASL 客户端：与 Hive ``TSaslServerTransport`` 对话的帧、PLAIN 与 GSSAPI（RFC 4752，含安全层协商）。

不用 pure-sasl 的 GSSAPI（它依赖 pykerberos 与进程默认票据缓存），也不用 thrift_sasl 的帧实现（无法拆分超过
协商上限的大帧）。
"""

from __future__ import annotations

import struct
from typing import Any

from thrift.transport import TTransport

__all__ = ["GssapiMechanism", "PlainMechanism", "SaslError", "SaslTransport"]

_START, _OK, _BAD, _ERROR, _COMPLETE = 1, 2, 3, 4, 5
_STATUS_NAMES = {_START: "START", _OK: "OK", _BAD: "BAD", _ERROR: "ERROR", _COMPLETE: "COMPLETE"}
_QOP_AUTH, _QOP_INT, _QOP_CONF = 1, 2, 4
#: 我们能接收的最大帧（RFC 4752 的 3 字节字段）；Java 端默认 65536。
_MAX_RECV = 65536


class SaslError(RuntimeError):
    """SASL 握手失败；message 已可对外。"""


class PlainMechanism:
    name = "PLAIN"

    def __init__(self, username: str, password: str):
        self._initial = b"\0" + username.encode("utf-8") + b"\0" + password.encode("utf-8")
        self.complete = False
        self.qop = "auth"

    def start(self) -> bytes:
        return self._initial

    def step(self, challenge: bytes) -> bytes:
        raise SaslError("PLAIN 认证不应收到额外的挑战")

    def finish(self) -> None:
        self.complete = True

    def wrap(self, data: bytes) -> bytes:
        return data

    def unwrap(self, data: bytes) -> bytes:
        return data

    def max_send(self) -> int:
        return 0


class GssapiMechanism:
    """Kerberos 经 GSS-API；``creds`` 是本数据源自己的凭据对象，``service`` 是 ``hive/host@REALM``。"""

    name = "GSSAPI"

    def __init__(self, creds: Any, service: str, qop: str = "auto"):
        import gssapi

        self._gssapi = gssapi
        want = qop
        flags = gssapi.RequirementFlag.mutual_authentication | gssapi.RequirementFlag.out_of_sequence_detection | gssapi.RequirementFlag.integrity
        if want in ("auto", "auth-conf"):
            flags |= gssapi.RequirementFlag.confidentiality
        self._ctx = gssapi.SecurityContext(
            name=gssapi.Name(service, name_type=gssapi.NameType.kerberos_principal),
            creds=creds,
            mech=gssapi.MechType.kerberos,
            flags=flags,
            usage="initiate",
        )
        self._want = want
        self.qop = "auth"
        self.complete = False
        self.server_max = _MAX_RECV
        self.negotiated_mask = 0

    def start(self) -> bytes:
        return self._ctx.step(None) or b""

    def step(self, challenge: bytes) -> bytes:
        if not self._ctx.complete:
            token = self._ctx.step(challenge)
            return token or b""
        # 上下文已建立：这一帧是服务端的安全层挑战（wrap 过的 4 字节）
        plain = self._ctx.unwrap(challenge).message
        if len(plain) < 4:
            raise SaslError("服务端的 SASL 安全层挑战不合法")
        mask = plain[0]
        self.negotiated_mask = mask
        self.server_max = int.from_bytes(plain[1:4], "big") or _MAX_RECV
        chosen = self._choose(mask)
        self.qop = {_QOP_AUTH: "auth", _QOP_INT: "auth-int", _QOP_CONF: "auth-conf"}[chosen]
        response = bytes([chosen]) + _MAX_RECV.to_bytes(3, "big")
        self.complete = True
        return self._ctx.wrap(response, encrypt=False).message

    def finish(self) -> None:
        if not self.complete:
            raise SaslError("服务端提前结束了 GSSAPI 握手")

    def _choose(self, mask: int) -> int:
        offered = {name: bool(mask & bit) for name, bit in (("auth", _QOP_AUTH), ("auth-int", _QOP_INT), ("auth-conf", _QOP_CONF))}
        if self._want == "auto":
            for name, bit in (("auth-conf", _QOP_CONF), ("auth-int", _QOP_INT), ("auth", _QOP_AUTH)):
                if offered[name]:
                    return bit
            raise SaslError("服务端没有给出任何可用的 QoP")
        bit = {"auth": _QOP_AUTH, "auth-int": _QOP_INT, "auth-conf": _QOP_CONF}[self._want]
        if not mask & bit:
            available = ", ".join(name for name, ok in offered.items() if ok) or "无"
            raise SaslError(f"服务端不支持 QoP {self._want}（支持：{available}）")
        return bit

    def wrap(self, data: bytes) -> bytes:
        if self.qop == "auth":
            return data
        return self._ctx.wrap(data, encrypt=self.qop == "auth-conf").message

    def unwrap(self, data: bytes) -> bytes:
        if self.qop == "auth":
            return data
        return self._ctx.unwrap(data).message

    def max_send(self) -> int:
        # 留出 GSS 包头的余量
        return max(1024, min(self.server_max, _MAX_RECV) - 256) if self.qop != "auth" else 0


class SaslTransport(TTransport.TTransportBase):
    """Hive 的 SASL 帧：握手期 ``status(1) + len(4) + payload``，之后 ``len(4) + payload``（按 QoP wrap）。"""

    def __init__(self, transport: Any, mechanism: PlainMechanism | GssapiMechanism):
        self._trans = transport
        self._mech = mechanism
        self._wbuf = bytearray()
        self._rbuf = b""
        self._rpos = 0
        self._opened = False

    @property
    def qop(self) -> str:
        return self._mech.qop

    def isOpen(self) -> bool:
        return self._opened and self._trans.isOpen()

    def open(self) -> None:
        if not self._trans.isOpen():
            self._trans.open()
        self.handshake()

    def handshake(self) -> None:
        """只做 SASL 握手（底层已打开时）。"""
        if self._opened:
            return
        self._send(_START, self._mech.name.encode("ascii"))
        self._send(_OK, self._mech.start())
        while True:
            status, payload = self._recv()
            if status == _OK:
                self._send(_OK, self._mech.step(payload))
            elif status == _COMPLETE:
                self._mech.finish()
                break
            else:
                text = payload.decode("utf-8", "replace").strip()
                raise SaslError(f"服务端拒绝 SASL 握手（{_STATUS_NAMES.get(status, status)}）{': ' + text if text else ''}")
        self._opened = True

    def close(self) -> None:
        self._opened = False
        self._trans.close()

    def read(self, size: int) -> bytes:
        if self._rpos >= len(self._rbuf):
            self._read_frame()
        # Advance a position: re-slicing the rest of a multi-MB frame on every
        # small protocol read made reading results quadratic in the frame size.
        chunk = self._rbuf[self._rpos:self._rpos + size]
        self._rpos += len(chunk)
        return chunk

    def _read_frame(self) -> None:
        header = self._trans.readAll(4)
        (length,) = struct.unpack(">i", header)
        if length < 0 or length > 64 * 1024 * 1024:
            raise SaslError("SASL 帧长度不合法")
        payload = self._trans.readAll(length) if length else b""
        self._rbuf, self._rpos = self._mech.unwrap(payload), 0

    def write(self, data: bytes) -> None:
        self._wbuf += data

    def flush(self) -> None:
        data = bytes(self._wbuf)
        self._wbuf = bytearray()
        limit = self._mech.max_send()
        chunks = [data] if not limit else [data[i:i + limit] for i in range(0, len(data), limit)] or [b""]
        for chunk in chunks:
            wrapped = self._mech.wrap(chunk)
            self._trans.write(struct.pack(">i", len(wrapped)) + wrapped)
        self._trans.flush()

    # ---- 握手帧 ----

    def _send(self, status: int, payload: bytes) -> None:
        self._trans.write(bytes([status]) + struct.pack(">i", len(payload)) + payload)
        self._trans.flush()

    def _recv(self) -> tuple[int, bytes]:
        header = self._trans.readAll(5)
        status = header[0]
        (length,) = struct.unpack(">i", header[1:5])
        if length < 0 or length > 1024 * 1024:
            raise SaslError("SASL 握手帧长度不合法")
        payload = self._trans.readAll(length) if length else b""
        return status, payload
