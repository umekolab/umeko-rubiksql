"""Narrow, credential-free confirmation of an MRS TLS/plain-HTTP mismatch."""

from __future__ import annotations

import re
import socket
import ssl
import time

from ..config import bracket_host

AUTO_PROTOCOL_BUDGET_S = 5.0
_HTTP_STATUS = re.compile(rb"^HTTP/1\.[01] [1-5][0-9]{2}(?: |\r\n)")


def wrong_protocol(error: BaseException) -> bool:
    """A certificate error, EOF, timeout or client-cert alert never authorizes HTTP."""
    return (isinstance(error, ssl.SSLError)
            and not isinstance(error, ssl.SSLCertVerificationError)
            and getattr(error, "reason", None) == "WRONG_VERSION_NUMBER")


def confirms_plain_http(node: tuple[str, int], deadline: float) -> bool:
    """Read only an unsigned HTTP status line; never send user credentials or cookies."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return False
    host, port = node
    try:
        with socket.create_connection(node, timeout=remaining) as sock:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            sock.settimeout(remaining)
            request = f"HEAD / HTTP/1.1\r\nHost: {bracket_host(host)}:{port}\r\nConnection: close\r\n\r\n"
            sock.sendall(request.encode("ascii"))
            status = b""
            while len(status) < 128 and b"\n" not in status:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                sock.settimeout(remaining)
                part = sock.recv(128 - len(status))
                if not part:
                    break
                status += part
            return bool(_HTTP_STATUS.match(status))
    except (OSError, UnicodeError):
        return False
