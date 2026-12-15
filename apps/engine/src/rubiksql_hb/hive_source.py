"""Project-owned, bounded read-only HiveServer2 adapter for pinned PyHive 0.7.0.

PyHive is unsupported upstream. This module uses its public custom-transport and
cursor APIs, and SQLAlchemy/HB's public extension seams. It does not implement
transactions, sealed snapshots, Kerberos, or unrestricted session configuration.
"""

from __future__ import annotations

__all__ = ["hive_database_config"]

import base64
from collections.abc import Callable
import math
import re
import ssl
import threading
import time
from typing import Any
from urllib.parse import unquote

from heavenbase.database.config import DBEngine
from heavenbase.database.dialect import database_dialects
from pyhive import hive
from pyhive.sqlalchemy_hive import HiveCompiler, HiveDialect, HiveExecutionContext, HiveIdentifierPreparer
import sqlalchemy as sa
from sqlalchemy.dialects import registry
from sqlalchemy.engine import make_url
from sqlalchemy.sql.compiler import IdentifierPreparer, SQLCompiler
from thrift.transport import THttpClient, TSSLSocket, TTransport
from TCLIService import ttypes

from .identifiers import quote_identifier


_FETCH_ROWS = 128
_METADATA_ROWS = 10_000
_METADATA_BYTES = 4 * 1024 * 1024
_QUERY_OPTIONS = frozenset({"auth", "ssl", "ca_file", "http_path"})
_QUOTED_COMPONENT = r"`(?:[^`]|``)+`"
_METADATA_SQL = re.compile(
    rf"(?:USE {_QUOTED_COMPONENT}|SHOW TABLES IN {_QUOTED_COMPONENT}|"
    rf"DESCRIBE {_QUOTED_COMPONENT}\.{_QUOTED_COMPONENT})", re.I,
)


def hive_database_config(url: str, *, schema: str, timeout: float) -> dict[str, Any]:
    """Validate a secret DSN and configure the project-owned live HB Hive route.

    Args:
        url (str): Runtime-only ``hive://`` binary TLS/LDAP DSN (``ssl=true``)
            or ``hive+https://`` HTTPS/Basic DSN. Both require username/password.
            Optional query fields are ``ca_file`` and HTTPS-only ``http_path``.
        schema (str): Source's default Hive database, matched case-insensitively
            against the optional DSN path. No catalog is accepted.
        timeout (float): Positive finite client deadline and transport timeout
            in seconds. Expiry cancels best-effort and closes the connection;
            remote cancellation is not a server-side termination guarantee.

    Returns:
        dict[str, Any]: HB Database construction fields, including a local
            provider-config overlay. Constructing this route makes no connection.

    Raises:
        ValueError: For unsafe, unsupported, ambiguous, or conflicting DSNs;
            or a conflicting existing HB/SQLAlchemy extension registration.
    """
    if not math.isfinite(timeout) or not 0 < timeout <= 86_400:
        raise ValueError("Hive query timeout must be in the range (0, 86400]")
    if url != url.strip() or any(c in url for c in "\x00\r\n"):
        raise ValueError("HiveServer2 DSN must be single-line without surrounding whitespace")
    try:
        parsed = make_url(url)
        port = parsed.port
    except (sa.exc.ArgumentError, ValueError):
        raise ValueError("invalid HiveServer2 DSN") from None
    if parsed.drivername not in {"hive", "hive+https"}:
        raise ValueError("HiveServer2 supports only hive:// binary TLS and hive+https://")
    if not parsed.host or not parsed.username or not parsed.password:
        raise ValueError("HiveServer2 DSN requires an explicit host, username, and password")
    if any(c in parsed.username + parsed.password + parsed.host for c in ("\x00", "\r", "\n")):
        raise ValueError("HiveServer2 credentials and host cannot contain control characters")
    if ":" in parsed.username:
        raise ValueError("HiveServer2 username cannot contain a colon")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("HiveServer2 port must be between 1 and 65535")
    if parsed.database and unquote(parsed.database).casefold() != schema.casefold():
        raise ValueError("HiveServer2 DSN database conflicts with source schema")
    options = dict(parsed.query)
    if set(options) - _QUERY_OPTIONS:
        # Never echo untrusted option names: these are part of a secret DSN.
        raise ValueError("HiveServer2 DSN contains unsupported query options")
    if any(not isinstance(value, str) for value in options.values()):
        raise ValueError("HiveServer2 DSN cannot repeat query options")
    https = parsed.drivername == "hive+https"
    if options.get("auth") != ("BASIC" if https else "LDAP"):
        raise ValueError("HiveServer2 requires auth=BASIC for HTTPS or auth=LDAP for binary TLS; Kerberos/NOSASL are unsupported")
    if options.get("ssl") not in ({None, "true"} if https else {"true"}):
        raise ValueError("HiveServer2 binary transport requires ssl=true; TLS verification cannot be disabled")
    if not https and "http_path" in options:
        raise ValueError("HiveServer2 http_path requires HTTPS transport")
    http_path = options.get("http_path", "cliservice")
    if not re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", http_path):
        raise ValueError("HiveServer2 http_path must contain simple relative path components")
    ca_file = options.get("ca_file")
    if ca_file is not None and (not ca_file.startswith("/") or any(c in ca_file for c in "\x00\r\n")):
        raise ValueError("HiveServer2 ca_file must be an absolute single-line path")

    # Resolve HB's bundled physical contract; never replace shared registry
    # definitions. The provider overlay belongs to this Database's config
    # engine, never the machine-wide provider configuration.
    physical = database_dialects.get("hive")
    if physical.sqlglot_name() != "hive" or physical.identifier_quote_style != "backtick" or physical.scope_style != "database":
        raise ValueError("registered HB Hive physical dialect has an incompatible source contract")
    try:
        existing = registry.load("hive.rubiksql")
    except sa.exc.NoSuchModuleError:
        registry.register("hive.rubiksql", __name__, "HiveReadOnlyDialect")
    else:
        if existing is not HiveReadOnlyDialect:
            raise ValueError("SQLAlchemy hive.rubiksql driver already belongs to another extension")
    return {
        "provider": "hive", "autocreate": False,
        "config_engine": DBEngine(config={"providers": {"hive": {"dialect": "hive", "driver": "rubiksql"}}}),
        "host": parsed.host, "port": port or (10001 if https else 10000),
        "username": parsed.username, "password": parsed.password, "database": schema, "schema": schema,
        "args": {"connect_args": {
            "transport_kind": "https" if https else "binary", "timeout": timeout,
            "ca_file": ca_file, "http_path": http_path,
        }},
    }


class _DeadlineTransport(TTransport.TTransportBase):
    """Bound each protocol call and prevent reuse after a timed-out operation."""

    def __init__(self, transport: Any, set_timeout: Callable[[float], None], timeout: float):
        self.transport = transport
        self.set_timeout = set_timeout
        self.timeout = timeout
        self.deadline = time.monotonic() + timeout
        self.failed = False

    def begin(self, *, cleanup: bool = False) -> None:
        if self.failed and not cleanup:
            raise hive.OperationalError("Hive connection is closed after a failed operation")
        self.deadline = time.monotonic() + (min(self.timeout, 1.0) if cleanup else self.timeout)

    def check(self) -> None:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise hive.OperationalError("Hive client query deadline exceeded")
        self.set_timeout(max(1, math.ceil(remaining * 1000)))

    def isOpen(self):
        return not self.failed and self.transport.isOpen()

    def open(self):
        self.check()
        return self.transport.open()

    def close(self):
        if self.failed:
            return
        self.failed = True
        return self.transport.close()

    def read(self, size):
        self.check()
        value = self.transport.read(size)
        self.check()
        return value

    def write(self, value):
        self.check()
        return self.transport.write(value)

    def flush(self):
        self.check()
        return self.transport.flush()


def _transport(*, host, port, username, password, transport_kind, timeout, ca_file, http_path):
    """Build a verified TLS transport without opening a socket."""
    context = ssl.create_default_context(cafile=ca_file)
    context.check_hostname = True
    context.verify_mode = ssl.CERT_REQUIRED
    if transport_kind == "https":
        authority = f"[{host}]" if ":" in host else host
        client = THttpClient.THttpClient(f"https://{authority}:{port}/{http_path}/", ssl_context=context)
        token = base64.b64encode(f"{username}:{password}".encode()).decode("ascii")
        client.setCustomHeaders({"Authorization": "Basic " + token})
        return _DeadlineTransport(client, client.setTimeout, timeout)
    if transport_kind != "binary":
        raise ValueError("unsupported Hive transport")
    import thrift_sasl

    socket = TSSLSocket.TSSLSocket(host, port, ssl_context=context)
    client = thrift_sasl.TSaslClientTransport(
        lambda: hive.get_pure_sasl_client(host, "PLAIN", username=username, password=password), "PLAIN", socket,
    )
    return _DeadlineTransport(client, socket.setTimeout, timeout)


class _Cursor:
    """DBAPI cursor using only PyHive's public asynchronous query/fetch API."""

    def __init__(self, raw, transport: _DeadlineTransport):
        self.raw = raw
        self.transport = transport
        self.raw.arraysize = _FETCH_ROWS
        self.arraysize = _FETCH_ROWS
        self._cancel_requested = threading.Event()

    def cancel(self):
        self._cancel_requested.set()

    def _call(self, action, *args, **kwargs):
        if self._cancel_requested.is_set():
            self._discard()
            raise hive.OperationalError("Hive query cancelled for build pause")
        try:
            self.transport.check()
            result = action(*args, **kwargs)
            self.transport.check()
            return result
        except Exception as error:
            # A socket timeout must not leave an abandoned query on a reusable
            # connection. Cancellation is best-effort; the original failure wins.
            self._discard()
            if isinstance(error, hive.Error):
                raise
            # SQLAlchemy only asks is_disconnect for DBAPI errors. Normalize
            # Thrift/socket/decoding failures so poisoned connections are retired.
            raise hive.OperationalError("Hive transport or result operation failed") from error

    def _discard(self):
        try:
            self.transport.begin(cleanup=True)
            self.raw.cancel()
        except Exception:
            pass  # Preserve the original query/transport failure.
        finally:
            try:
                self.transport.close()
            except Exception:
                pass  # The failed flag still prevents connection reuse.

    def execute(self, operation, parameters=None):
        from .tools.sql import _parse_single_external_select

        # Use the pinned driver's public escaper before validation so the exact
        # SQL sent to HS2, including SQLAlchemy's LIMIT binds, is checked once.
        if parameters is not None:
            operation = operation % hive.HiveParamEscaper().escape_args(parameters)
        # Only our strictly quoted metadata statements and SELECTs are supported.
        # The application additionally proves the relation allowlist before SQL
        # reaches here. Database SELECT-only grants remain mandatory.
        if not _METADATA_SQL.fullmatch(operation.strip()) and _parse_single_external_select(
            operation, dialect="hive", dialect_spec=None,
        ) is None:
            raise hive.ProgrammingError("Hive adapter permits only SELECT and scoped reflection")
        self.transport.begin()
        self._call(self.raw.execute, operation, async_=True)
        running = {ttypes.TOperationState.INITIALIZED_STATE, ttypes.TOperationState.RUNNING_STATE, ttypes.TOperationState.PENDING_STATE}
        while True:
            response = self._call(self.raw.poll, get_progress_update=False)
            state = response.operationState
            if state == ttypes.TOperationState.FINISHED_STATE:
                return self
            if state not in running:
                # Do not echo provider SQL or credentials in this local failure.
                self._discard()
                raise hive.OperationalError("Hive query did not finish successfully")
            time.sleep(min(0.05, max(0, self.transport.deadline - time.monotonic())))

    @property
    def description(self):
        return self._call(lambda: self.raw.description)

    @property
    def rowcount(self):
        return self.raw.rowcount

    def fetchone(self):
        return self._call(self.raw.fetchone)

    def fetchmany(self, size=None):
        rows = []
        for _ in range(self.arraysize if size is None else size):
            row = self.fetchone()
            if row is None:
                break
            rows.append(row)
        return rows

    def fetchall(self):
        # SQLAlchemy's reflection helper has its own row/byte bound. Business
        # callers stream through the existing external result envelope instead.
        rows = []
        size = 0
        while (row := self.fetchone()) is not None:
            rows.append(row)
            size += sum(len(str(value).encode("utf-8")) for value in row if value is not None)
            if len(rows) > _METADATA_ROWS or size > _METADATA_BYTES:
                self.close()
                raise hive.DataError("Hive eager result row/byte limit exceeded; stream a bounded result instead")
        return rows

    def close(self):
        if not self.transport.failed:
            self.transport.begin(cleanup=True)
            self._call(self.raw.close)


class _Connection(hive.Connection):
    """Ensure even PyHive's initial USE statement crosses the bounded cursor."""

    def __init__(self, *, transport, username, database):
        self.bounded_transport = transport
        # PyHive encloses the database in backticks without escaping it.
        super().__init__(thrift_transport=transport, username=username, database=database.replace("`", "``"),
                         configuration={"hive.resultset.use.unique.column.names": "false",
                                        "hive.support.quoted.identifiers": "column",
                                        "hive.variable.substitute": "false"})

    def cursor(self, *args, **kwargs):
        return _Cursor(super().cursor(*args, **kwargs), self.bounded_transport)

    def close(self):
        if self.bounded_transport.failed:
            return
        self.bounded_transport.begin(cleanup=True)
        try:
            super().close()
        finally:
            self.bounded_transport.close()


class _Compiler(HiveCompiler):
    def visit_column(self, column, add_to_result_map=None, include_table=True, **kwargs):
        # Hive needs table.column, not schema.table.column. Remove only the
        # structured schema prefix, never count dots inside quoted components.
        rendered = SQLCompiler.visit_column(self, column, add_to_result_map=add_to_result_map,
                                           include_table=include_table, **kwargs)
        table = column.table
        if table is not None and include_table and table.named_with_column:
            schema = self.preparer.schema_for_object(table)
            if schema:
                prefix = self.preparer.quote_schema(schema) + "."
                if not rendered.startswith(prefix):
                    raise sa.exc.CompileError("Hive column schema prefix could not be verified")
                rendered = rendered[len(prefix):]
        return rendered


class _Preparer(HiveIdentifierPreparer):
    def __init__(self, dialect):
        # The released preparer changes the opening quote but leaves the escape
        # character as a double quote. Hive requires doubled embedded backticks.
        IdentifierPreparer.__init__(self, dialect, initial_quote="`", escape_quote="`")


class _ExecutionContext(HiveExecutionContext):
    def _translate_colname(self, colname):
        # The fixed session config disables table prefixes. A remaining dot is
        # part of a result alias, not permission to shorten the user's name.
        return colname, None


class _HiveType(sa.types.UserDefinedType):
    cache_ok = True

    def __init__(self, declaration: str):
        self.declaration = declaration

    def get_col_spec(self, **kwargs):
        return self.declaration


class HiveReadOnlyDialect(HiveDialect):
    """SQLAlchemy extension consumed only through the approved source factory."""

    driver = "rubiksql"
    statement_compiler = _Compiler
    preparer = _Preparer
    execution_ctx_cls = _ExecutionContext
    supports_statement_cache = False

    @classmethod
    def import_dbapi(cls):
        return hive

    def connect(self, *args, **kwargs):
        transport = _transport(**{name: kwargs[name] for name in (
            "host", "port", "username", "password", "transport_kind", "timeout", "ca_file", "http_path",
        )})
        return _Connection(transport=transport, username=kwargs["username"], database=kwargs["database"])

    def is_disconnect(self, error, connection, cursor):
        # Hive has no rollback, so QueuePool cannot discover a dead transport
        # through transaction reset. Retire our explicitly poisoned connection.
        return bool(getattr(getattr(connection, "bounded_transport", None), "failed", False))

    @staticmethod
    def _metadata(connection, query):
        rows = []
        size = 0
        with connection.execute(sa.text(query)) as result:
            for row in result:
                size += sum(len(str(value).encode("utf-8")) for value in row if value is not None)
                if len(rows) >= _METADATA_ROWS or size > _METADATA_BYTES:
                    raise hive.DataError("Hive reflection exceeds metadata row/byte bounds")
                rows.append(row)
        return rows

    def get_table_names(self, connection, schema=None, **kwargs):
        if schema is None:
            raise ValueError("Hive reflection requires an explicit schema")
        rows = self._metadata(connection, "SHOW TABLES IN " + quote_identifier(schema, dialect="hive"))
        if any(len(row) != 1 or not isinstance(row[0], str) or not row[0] for row in rows):
            raise hive.DataError("unexpected Hive SHOW TABLES result shape")
        return [row[0] for row in rows]

    def get_view_names(self, connection, schema=None, **kwargs):
        # Hive SHOW TABLES includes both tables and views; don't reflect twice.
        return []

    def get_columns(self, connection, table_name, schema=None, **kwargs):
        if schema is None:
            raise ValueError("Hive reflection requires an explicit schema")
        query = "DESCRIBE " + ".".join(quote_identifier(part, dialect="hive") for part in (schema, table_name))
        result = []
        for row in self._metadata(connection, query):
            if len(row) != 3:
                raise hive.DataError("unexpected Hive DESCRIBE result shape")
            name, declaration, comment = row
            if isinstance(name, str) and name.strip() == "# Partition Information":
                break  # Partition columns already appear in the first section.
            if not name or (isinstance(name, str) and name.strip() == "# col_name"):
                continue
            if not isinstance(name, str) or not isinstance(declaration, str) or not declaration.strip():
                raise hive.DataError("unexpected Hive column declaration")
            # PyHive's DBAPI already converts scalar results. Preserve Hive's
            # native type text for profile contracts (STRING != unknown TEXT,
            # BINARY != BLOB) and never mislabel complex values as strings.
            result.append({"name": name.strip(), "type": _HiveType(declaration.strip()),
                           "nullable": True, "default": None, "comment": comment})
        if not result:
            raise hive.DataError("Hive DESCRIBE returned no column declarations")
        return result

    def get_pk_constraint(self, connection, table_name, schema=None, **kwargs):
        # The pinned driver does not reflect modern Hive PK/FK declarations.
        raise NotImplementedError("Hive constraint reflection is not implemented")

    def get_foreign_keys(self, connection, table_name, schema=None, **kwargs):
        raise NotImplementedError("Hive constraint reflection is not implemented")
