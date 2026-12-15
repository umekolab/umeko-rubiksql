"""Small, provider-neutral redaction helpers for model-visible diagnostics."""

from __future__ import annotations

import io
import os
import re
import sys
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout


_URL_USERINFO = re.compile(
    r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*://)(?P<userinfo>[^/@\s]+@)"
)
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b([a-z0-9_-]*(?:password|passwd|pwd|token|secret|api[_-]?key|"
    r"access[_-]?token|private[_-]?key))\b"
    r"(\s*[:=]\s*|\s+is\s+)(?:\"[^\"]*\"|'[^']*'|[^\s,;)&]+)"
)
_SECRET_JSON_ASSIGNMENT = re.compile(
    r"(?i)((?:\"|')[a-z0-9_-]*(?:password|passwd|pwd|token|secret|api[_-]?key|"
    r"access[_-]?token|private[_-]?key)(?:\"|')\s*:\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;)&}\]]+)"
)
_SECRET_BARE_VALUE = re.compile(
    r"(?i)\b([a-z0-9_-]*(?:password|passwd|pwd|token|secret|api[_-]?key|"
    r"access[_-]?token|private[_-]?key))\b"
    r"(\s+(?:is\s+)?)(?:\"[^\"]*\"|'[^']*'|[^\s,;)&}\]]+)"
)
_ORACLE_JDBC_DSN = re.compile(
    r"(?i)\bjdbc:oracle:(?:thin|oci):[^\s,;]+"
)
_ORACLE_EASY_CONNECT = re.compile(
    r"(?i)(?<![A-Za-z0-9_.-])"
    r"[A-Za-z0-9_.#$-]+/[^\s/@]+@"
    r"(?:\[[^\]\s]+\]|[A-Za-z0-9_.-]+)"
    r"(?::\d+)?(?:/[A-Za-z0-9_.#$-]+)?"
)
_HOST_PORT_ROUTE = re.compile(
    r"(?i)(?<![A-Za-z0-9_.-])"
    r"(?://)?(?:\[[^\]\s]+\]|[A-Za-z0-9_.-]+):\d{1,5}"
    r"/[A-Za-z0-9_.#$-]+"
)
_HOST_SERVICE_ROUTE = re.compile(
    r"(?i)(?<![A-Za-z0-9_.-])"
    r"(?://(?:[A-Za-z0-9_.-]+|\[[0-9a-f:.]+\])|"
    r"(?:[A-Za-z0-9-]+\.)+[A-Za-z0-9-]+|\[[0-9a-f:.]+\])"
    r"(?:\:\d{1,5})?/[A-Za-z0-9_.#$-]+"
)
_ORACLE_TNS_DESCRIPTOR = re.compile(
    r"(?is)\(\s*DESCRIPTION\s*=.*\b(?:ADDRESS|CONNECT_DATA)\s*=.*\)"
)
_ORACLE_TNS_FRAGMENT = re.compile(
    r"(?is)(?:\(\s*(?:HOST|PORT|SERVICE_NAME)\s*=\s*[^)]+\)\s*){3,}"
)
_TNS_HOST = re.compile(r"(?i)\(\s*HOST\s*=\s*[^)]+\)")
_TNS_PORT = re.compile(r"(?i)\(\s*PORT\s*=\s*[^)]+\)")
_TNS_SERVICE = re.compile(r"(?i)\(\s*SERVICE_NAME\s*=\s*[^)]+\)")
_PUBLIC_TOKEN = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
_PUBLIC_EXCEPTION_TYPES = frozenset(
    {
        "ArgumentError",
        "DatabaseError",
        "DBAPIError",
        "FileNotFoundError",
        "IntegrityError",
        "InterfaceError",
        "JSONDecodeError",
        "KeyError",
        "OperationalError",
        "OSError",
        "PermissionError",
        "ProfileBatchError",
        "ProfileConflictError",
        "ProfileJobError",
        "ProfilePublicationError",
        "ProfileTransitionError",
        "ProfileValidationError",
        "ProgrammingError",
        "RuntimeError",
        "StatementError",
        "TimeoutError",
        "TypeError",
        "ValueError",
    }
)


@contextmanager
def isolated_process_output() -> Iterator[None]:
    """Discard Python- and file-descriptor-level output inside a provider call.

    Database drivers and native clients may write connection details directly to
    either Python streams or process file descriptors. Enterprise command-line
    boundaries use this context manager so only their deliberately rendered,
    credential-safe result is externally visible.
    """

    sys.stdout.flush()
    sys.stderr.flush()
    saved_stdout = os.dup(1)
    saved_stderr = os.dup(2)
    try:
        with tempfile.TemporaryFile(mode="w+b") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                yield
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os.dup2(saved_stdout, 1)
            os.dup2(saved_stderr, 2)
            os.close(saved_stdout)
            os.close(saved_stderr)


def contains_secret_assignment(value: object) -> bool:
    """Return whether text contains credentials or an Oracle connection payload.

    Oracle commonly represents secrets without a ``password=`` key.  JDBC and
    Easy Connect forms therefore belong to the same fail-closed persistence
    boundary as ordinary credential assignments.  A full TNS descriptor is
    rejected too because it is connection material even when it has no inline
    password.
    """
    if not isinstance(value, str):
        return False
    direct = any(
        pattern.search(value) is not None
        for pattern in (
            _SECRET_ASSIGNMENT,
            _SECRET_JSON_ASSIGNMENT,
            _ORACLE_JDBC_DSN,
            _ORACLE_EASY_CONNECT,
            _HOST_PORT_ROUTE,
            _HOST_SERVICE_ROUTE,
            _ORACLE_TNS_DESCRIPTOR,
        )
    )
    return direct or all(
        pattern.search(value) is not None
        for pattern in (_TNS_HOST, _TNS_PORT, _TNS_SERVICE)
    )


def public_error_text(
    error: object,
    *,
    secrets: Iterable[str | None] = (),
    max_chars: int = 2_000,
) -> str:
    """Return a bounded diagnostic with connection credentials removed.

    This helper is defense in depth for already-approved diagnostics. Provider
    exceptions can echo a SQLAlchemy URL or token and must instead cross public or
    durable boundaries through :func:`public_error_envelope` without being rendered.
    """
    text = str(error).replace("\x00", "")
    known = sorted(
        {value for value in secrets if isinstance(value, str) and value},
        key=len,
        reverse=True,
    )
    for value in known:
        text = text.replace(value, "<redacted>")
    text = _URL_USERINFO.sub(r"\g<scheme><redacted>@", text)
    text = _ORACLE_JDBC_DSN.sub("<redacted-oracle-dsn>", text)
    text = _ORACLE_EASY_CONNECT.sub("<redacted-oracle-connect>", text)
    text = _HOST_PORT_ROUTE.sub("<redacted-database-route>", text)
    text = _HOST_SERVICE_ROUTE.sub("<redacted-database-route>", text)
    text = _ORACLE_TNS_DESCRIPTOR.sub("<redacted-oracle-tns>", text)
    text = _ORACLE_TNS_FRAGMENT.sub("<redacted-oracle-tns>", text)
    text = _SECRET_JSON_ASSIGNMENT.sub(r"\1<redacted>", text)
    text = _SECRET_ASSIGNMENT.sub(r"\1\2<redacted>", text)
    text = _SECRET_BARE_VALUE.sub(r"\1\2<redacted>", text)
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    return text[:max_chars]


def public_error_envelope(
    error: object,
    *,
    code: str,
    stage: str,
) -> str:
    """Return a fixed provider-safe error envelope without rendering ``error``.

    Provider and driver exception messages are untrusted because they may echo a
    password, token, DSN component, or arbitrary connection payload. Public and
    durable boundaries should use this helper; :func:`public_error_text` remains a
    defense-in-depth utility for already-approved diagnostic text.
    """

    safe_code = (
        code
        if isinstance(code, str) and _PUBLIC_TOKEN.fullmatch(code)
        else "OPERATION_FAILED"
    )
    safe_stage = (
        stage
        if isinstance(stage, str) and _PUBLIC_TOKEN.fullmatch(stage)
        else "UNKNOWN_STAGE"
    )
    error_type = "ProviderError"
    for cls in type(error).__mro__:
        if cls.__name__ in _PUBLIC_EXCEPTION_TYPES:
            error_type = cls.__name__
            break
    return f"{safe_code} at {safe_stage} ({error_type})"
