"""Stop new engine statements and interrupt supported active DBAPI operations."""
from __future__ import annotations

import threading
import uuid

from sqlalchemy import event


BUILD_QUERY_COMMENT = "/* RubikSQL build */"


def install_pause(engine, pause, check, *, kind=None, connection=None, build_tag=False):
    """Track source work independently of the pool and reuse p189 cancellation.

    ``pause=None`` installs only the registry/check hook. The returned removal
    callable exposes ``interrupt()`` and ``inflight_count()`` for load control.
    An interrupted execution context retains ``_rubik_source_interrupted`` so
    callers can retry that unit without treating another error as cancellation.
    """
    from ...sources import kinds
    from .connectors import CONNECTORS

    kd = kinds.REGISTRY.get(kind) if kind else None
    # 怎么打断正在跑的语句由注册表声明（caps.pause）；构建标记要不要写进 SQL 注释由连接器声明
    mode = kd.caps.pause if kd is not None else "cursor_cancel"
    comment = build_tag and kind in CONNECTORS and CONNECTORS[kind].build_comment
    active = {}
    mysql_ids = {}
    lock = threading.Lock()
    stopped = threading.Event()

    def connected(dbapi, _record):
        if mode == "kill_query":
            cursor = dbapi.cursor()
            try:
                cursor.execute("SELECT CONNECTION_ID()")
                mysql_ids[id(dbapi)] = int(cursor.fetchone()[0])
            finally:
                cursor.close()

    def before(conn, cursor, statement, params, context, _many):
        check()
        dbapi = conn.connection.driver_connection
        if mode == "kill_query" and id(dbapi) not in mysql_ids:
            connected(dbapi, None)  # Connections opened before hook installation.
        query_id = None
        if mode == "query_id":
            client = getattr(cursor, "client", None)
            setter = getattr(client, "set_client_setting", None)
            if callable(setter):
                query_id = "rubiksql-build-" + uuid.uuid4().hex
                setter("query_id", query_id)
        if context is not None:
            context._rubik_source_interrupted = False
        with lock:
            active[id(cursor)] = (cursor, dbapi, context, query_id)
        # Hive build sessions carry hive.query.name instead: HiveServer2's
        # parser rejects a leading comment on SET and on older EXPLAIN / SHOW.
        if comment:
            if not statement.lstrip().startswith(BUILD_QUERY_COMMENT):
                statement = BUILD_QUERY_COMMENT + " " + statement
        return statement, params

    def after(_conn, cursor, *_args):
        with lock:
            unit = active.pop(id(cursor), None)
        if unit is not None and unit[3] is not None:
            # A DBAPI connection executes one cursor at a time. Do not leave a
            # fixed query id on a client returned to the pool.
            getattr(cursor, "client").params.pop("query_id", None)

    def failed(context):
        execution = context.execution_context
        if execution is not None:
            after(None, execution.cursor)

    def kill(sql):
        # Pool creator preserves all connect arguments, TLS/auth and initialization
        # commands, but creates a NEW DBAPI connection without taking a pool slot.
        killer = engine.pool._creator()
        cursor = None
        try:
            cursor = killer.cursor()
            cursor.execute(sql)
        finally:
            try:
                if cursor is not None:
                    cursor.close()
            finally:
                killer.close()

    def interrupt_active():
        with lock:
            units = list(active.values())
        for cursor, dbapi, context, query_id in units:
            action = getattr(cursor, "cancel", None) or getattr(dbapi, "cancel", None) or getattr(dbapi, "interrupt", None)
            if mode == "kill_query" or (mode == "query_id" and query_id is not None) or callable(action):
                if context is not None:
                    context._rubik_source_interrupted = True
                try:
                    if mode == "kill_query":
                        kill(f"KILL QUERY {mysql_ids[id(dbapi)]}")
                    elif mode == "query_id" and query_id is not None:
                        # query_id was generated here; no SQL from a caller is used.
                        kill(f"KILL QUERY WHERE query_id = '{query_id}' ASYNC")
                    else:
                        action()
                except Exception:
                    # Load/pause cancellation must not fail a build. Existing
                    # per-driver timeouts still bound an unsuccessful cancellation.
                    pass

    def inflight_count():
        with lock:
            return len(active)

    def await_pause():
        while not stopped.is_set():
            if not pause.changed.wait(0.1):
                continue
            cancelling = lambda: getattr(pause, "cancel_requested", False)
            if not pause.requested and not cancelling():
                continue
            # A cancel during the pause grace also interrupts at once.
            while not cancelling() and pause.remaining_grace() > 0:
                if stopped.wait(min(0.1, pause.remaining_grace())):
                    return
            interrupt_active()
            return

    listeners = (("before_cursor_execute", before), ("after_cursor_execute", after), ("handle_error", failed))
    for name, fn in listeners:
        event.listen(engine, name, fn, **({"retval": True} if name == "before_cursor_execute" else {}))
    event.listen(engine, "connect", connected)
    thread = None
    if pause is not None:
        thread = threading.Thread(target=await_pause, name="build-pause-sql", daemon=True)
        thread.start()

    def remove():
        stopped.set()
        if thread is not None:
            thread.join()
        for name, fn in listeners:
            event.remove(engine, name, fn)
        event.remove(engine, "connect", connected)

    remove.interrupt = interrupt_active
    remove.inflight_count = inflight_count

    return remove
