"""Short question-time reads use their own driver/server deadline and connection.

The normal source handle is untouched: a preview's short deadline cannot leak
into the independent COUNT or the final execution budget.
"""
from __future__ import annotations

from contextlib import contextmanager
import math


PROBE_TIMEOUT_S = 20.0


def bounded_timeout(source, requested=None, *, default=None):
    ceiling = float(source.spec.connection.get("query_timeout_s") or source.sql_timeout_s)
    seconds = ceiling if default is None else min(ceiling, float(default))
    if requested is not None:
        if isinstance(requested, bool):
            raise ValueError("timeout_s 必须是大于 0 的秒数")
        seconds = float(requested)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("timeout_s 必须是大于 0 的秒数")
    return min(ceiling, seconds)


@contextmanager
def short_source_handle(source, seconds):
    from ..hb.database.handle import open_database
    from ..sources.kinds import connection_fields

    seconds = bounded_timeout(source, seconds)
    connection = dict(source.spec.connection)
    connection["query_timeout_s"] = seconds
    if "query_timeout_s" in connection_fields(source.kind):
        # A kind's own query_timeout_s field (Hive) overrides timeout_s and is
        # cast to int; the explicit argument keeps a shorter fractional deadline.
        connection.pop("query_timeout_s", None)
    # A stable source key avoids the legacy credential-fingerprint fallback.
    handle = open_database(source.kind, connection, timeout_s=seconds,
                           source_key=source.id, max_connections=1, link=source.link, isolated=True,
                           source_allowlist=sql_probe_allowlist(source))
    listener = None
    pool_listener = None
    try:
        from ..hb.tool_timing import record_timing
        def pool_wait(sample):
            if sample.get("applicable") is True and "seconds" in sample:
                record_timing("connection_pool_wait", sample["seconds"] * 1000)
        listen_pool_wait = getattr(handle, "listen_pool_wait", None)
        if callable(listen_pool_wait):
            pool_listener = listen_pool_wait(pool_wait)
        if handle._guard is not None:
            handle._guard.begin(seconds)
        from sqlalchemy import event
        from urllib3 import Timeout

        def limit_http(_connection, cursor, *_args):
            # HTTP drivers whose client holds a urllib3 timeout (clickhouse-connect)
            # do not see the engine's statement deadline; shorten the socket one too.
            client = getattr(cursor, "client", None)
            if isinstance(getattr(client, "timeout", None), Timeout):
                client.timeout = Timeout(connect=seconds, read=seconds)
        if getattr(handle, "engine", None) is not None:
            listener = limit_http
            event.listen(handle.engine, "before_cursor_execute", listener)
        yield handle
    finally:
        if pool_listener is not None:
            pool_listener()
        if listener is not None:
            from sqlalchemy import event
            event.remove(handle.engine, "before_cursor_execute", listener)
        handle.dispose()


def sql_probe_allowlist(source) -> tuple[str, ...]:
    """The metadata probe in a query can use only indices visible to this caller."""
    if source.kind != "elasticsearch":
        return ()

    from ..sources.allowlist import expand_rules, parse_rules

    kind = source.spec.kind_def
    schema = kind.caps.pseudo_schema
    rules = parse_rules("\n".join(source.spec.allowlist), kind.allowlist, schema)
    visible = [(table.schema or schema, table.name) for table in source.visible_tables]
    selected = expand_rules(rules, visible, case_sensitive=True, allow_empty=True, style=kind.allowlist)
    return tuple(name for _, name in selected)


def install_preview_timeout(source, handle):
    """Install the core's optional in-memory facade hook; it writes no config."""
    @contextmanager
    def preview(seconds):
        with short_source_handle(source, seconds) as limited:
            yield limited.facade

    handle.facade._rubiksql_preview_timeout = preview


def execute_external_probe(source, sql, timeout_s=PROBE_TIMEOUT_S, *, explain=False):
    """Execute compiler-only EXPLAIN or a ten-row trial with a real <=20s budget."""
    seconds = min(PROBE_TIMEOUT_S, bounded_timeout(source, timeout_s))
    with short_source_handle(source, seconds) as handle:
        result = handle.execute(sql, max_rows=1000 if explain else 10)
        from rubiksql_hb.redaction import public_error_text
        return {"columns": result.columns, "rows": result.rows,
                "error": public_error_text(result.error, secrets=handle.secrets) if result.error else None,
                "elapsed_ms": result.elapsed_ms}
