"""追加式事件日志 + 进程内广播：run_events 与 job_events 共用。SSE 先回放已落库的事件，再实时。

一张事件表的形状由 :class:`EventTable` 描述：所属列、类型列、终态判定。`append` 在一个短事务里取 `MAX(seq)+1`
并写入，然后把事件推给内存订阅者；`subscribe` 回放 `seq > after` 的事件，遇到终态事件即结束，否则挂在队列上直到终态。
"""

from __future__ import annotations

import asyncio
import threading
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import dataclass
from typing import Any

from anyio import CancelScope

from ..concurrency.pools import run_in_pool
from .db import Database, dumps, loads, now_iso

PING_INTERVAL_S = 15.0
# Match the retained-job log page size; this bounds one storage/decode unit,
# rather than limiting the number of subscribers or the retained history.
REPLAY_PAGE_SIZE = 200


@dataclass(frozen=True)
class EventTable:
    table: str
    owner_column: str
    type_column: str
    #: 额外列（如 job_events 的 phase / message），回放时原样带回
    extra_columns: tuple[str, ...]
    #: 一条事件是否是终态：SSE 发完它就关闭
    is_terminal: Callable[[dict[str, Any]], bool]


RUN_TERMINAL_TYPES = frozenset({"done", "failed", "cancelled", "user.question"})
JOB_TERMINAL_PHASES = frozenset({"completed", "failed", "cancelled"})

RUN_EVENTS = EventTable(
    table="run_events", owner_column="run_id", type_column="type", extra_columns=(),
    is_terminal=lambda ev: (ev["type"] in RUN_TERMINAL_TYPES and not
                            (ev["type"] == "done" and (ev.get("payload", {}).get("auxiliary_pending")
                                                       or ev.get("payload", {}).get("auxiliary_updated"))))
                           or ev["type"] == "answer.updated",
)
JOB_EVENTS = EventTable(
    table="job_events", owner_column="job_id", type_column="level", extra_columns=("phase", "message"),
    is_terminal=lambda ev: ev.get("phase") in JOB_TERMINAL_PHASES,
)


def resolve_knowledge_payloads(db: Database, owner_id: str, payloads: Iterable[dict[str, Any]]) -> None:
    """Restore exact historical call text in place for replay/diagnosis readers.

    Old inline records remain unchanged. No live knowledge store is consulted.
    """
    pending = [payload for payload in payloads
               if payload.get("rendered_text_ref") and "rendered_text" not in payload]
    if not pending:
        return
    refs = list(dict.fromkeys(payload["rendered_text_ref"] for payload in pending))
    texts = {}
    for start in range(0, len(refs), REPLAY_PAGE_SIZE):
        page = refs[start:start + REPLAY_PAGE_SIZE]
        texts.update((row["ref"], row["rendered_text"]) for row in db.query(
            f"SELECT ref,rendered_text FROM run_knowledge_text WHERE run_id=? AND ref IN ({','.join('?' for _ in page)})",
            (owner_id, *page)))
    for payload in pending:
        ref = payload["rendered_text_ref"]
        if ref in texts:
            payload["rendered_text"] = texts[ref]


class EventLog:
    def __init__(self, db: Database, shape: EventTable) -> None:
        self.db = db
        self.shape = shape
        self._subs: dict[str, set[asyncio.Queue]] = {}
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        # A bounded cache avoids rebinding a large text value for every fact.
        self._knowledge_refs: OrderedDict[tuple[str, str], None] = OrderedDict()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def append(self, owner_id: str, type_: str, payload: dict[str, Any], *,
               before_write: Callable[[Any], None] | None = None, **extra: Any) -> int:
        if before_write is None:
            return self.append_many(owner_id, [(type_, payload, extra)])[0]
        return self.append_many(owner_id, [(type_, payload, extra)], before_write=before_write)[0]

    def append_many(self, owner_id: str, records: Iterable[tuple[str, dict[str, Any], dict[str, Any]]], *,
                    before_write: Callable[[Any], None] | None = None) -> list[int]:
        """Commit paired state writes and events together, then publish the batch.

        The optional callback uses this transaction's cursor, never Database.tx
        or Database.execute, so a failed callback/event insert rolls back both.
        """
        records = list(records)
        if not records:
            return []
        shape = self.shape
        events = []
        new_refs = []
        with self.db.tx() as cur:
            if before_write is not None:
                before_write(cur)
            row = cur.execute(f"SELECT COALESCE(MAX(seq), 0) FROM {shape.table} WHERE {shape.owner_column} = ?", (owner_id,)).fetchone()
            seq = int(row[0]) + 1
            for type_, payload, extra in records:
                stored = payload
                ref = payload.get("rendered_text_ref") if shape == RUN_EVENTS and type_ == "fact.knowledge" else None
                if ref and isinstance(payload.get("rendered_text"), str):
                    cache_key = (owner_id, ref)
                    if cache_key not in self._knowledge_refs and cache_key not in new_refs:
                        cur.execute("INSERT OR IGNORE INTO run_knowledge_text(run_id,ref,rendered_text) VALUES (?,?,?)",
                                    (owner_id, ref, payload["rendered_text"]))
                        new_refs.append(cache_key)
                    stored = {key: value for key, value in payload.items() if key != "rendered_text"}
                cols = [shape.owner_column, "seq", "at", shape.type_column, "payload_json", *extra]
                values = [owner_id, seq, now_iso(), type_, dumps(stored), *extra.values()]
                cur.execute(f"INSERT INTO {shape.table}({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", values)
                events.append({"seq": seq, "type": type_, "payload": payload, **extra})
                seq += 1
        for key in new_refs:
            self._knowledge_refs[key] = None
            if len(self._knowledge_refs) > 1024:
                self._knowledge_refs.popitem(last=False)
        for event in events:
            self._publish(owner_id, event)
        return [event["seq"] for event in events]

    def _publish(self, owner_id: str, event: dict[str, Any]) -> None:
        with self._lock:
            queues = list(self._subs.get(owner_id, ()))
        loop = self._loop
        for q in queues:
            if loop is not None:
                loop.call_soon_threadsafe(q.put_nowait, event)
            else:
                q.put_nowait(event)

    def replay(self, owner_id: str, after: int) -> list[dict[str, Any]]:
        """Synchronous full-history API for non-stream readers."""
        return self._read(owner_id, after)

    def _replay_page(self, owner_id: str, after: int) -> list[dict[str, Any]]:
        return self._read(owner_id, after, limit=REPLAY_PAGE_SIZE)

    def _read(self, owner_id: str, after: int, *, limit: int | None = None) -> list[dict[str, Any]]:
        shape = self.shape
        sql = f"SELECT * FROM {shape.table} WHERE {shape.owner_column} = ? AND seq > ? ORDER BY seq"
        params = (owner_id, after)
        if limit is not None:
            sql += " LIMIT ?"
            params += (limit,)
        rows = self.db.query(sql, params)
        out = []
        for r in rows:
            item = {"seq": r["seq"], "type": r[shape.type_column], "payload": loads(r["payload_json"], {})}
            for col in shape.extra_columns:
                item[col] = r[col]
            out.append(item)
        if shape == RUN_EVENTS:
            resolve_knowledge_payloads(self.db, owner_id, (item["payload"] for item in out if item["type"] == "fact.knowledge"))
        return out

    def last_seq(self, owner_id: str) -> int:
        row = self.db.one(f"SELECT COALESCE(MAX(seq), 0) AS s FROM {self.shape.table} WHERE {self.shape.owner_column} = ?", (owner_id,))
        return int(row["s"]) if row else 0

    async def subscribe(self, owner_id: str, after: int) -> AsyncIterator[dict[str, Any]]:
        """先回放，再实时；发出终态事件后结束；空闲 15 秒产出一条 ping 事件。"""
        queue: asyncio.Queue = asyncio.Queue()
        with self._lock:
            self._subs.setdefault(owner_id, set()).add(queue)
        try:
            last = after
            while True:
                # Keep the storage read, JSON decode and referenced text load
                # together off the loop. Registering above catches any append
                # racing a page; last also deduplicates it in the live queue.
                reading = asyncio.create_task(run_in_pool("saves", self._replay_page, owner_id, last))
                try:
                    page = await asyncio.shield(reading)
                except asyncio.CancelledError:
                    # A cancelled await cannot stop the storage thread. Finish
                    # this page before removing its subscription, and never
                    # submit another page after cancellation. Shield the drain
                    # from ASGI cancel scopes and repeated Task.cancel() calls.
                    with CancelScope(shield=True):
                        while not reading.done():
                            try:
                                await asyncio.shield(reading)
                            except asyncio.CancelledError:
                                continue
                            except Exception:
                                break
                        if not reading.cancelled():
                            reading.exception()
                    raise
                for event in page:
                    last = event["seq"]
                    yield event
                    if self.shape.is_terminal(event):
                        return
                if len(page) < REPLAY_PAGE_SIZE:
                    break
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=PING_INTERVAL_S)
                except TimeoutError:
                    yield {"seq": 0, "type": "ping", "payload": {}}
                    continue
                if event["seq"] <= last:
                    continue
                last = event["seq"]
                yield event
                if self.shape.is_terminal(event):
                    return
        finally:
            with self._lock:
                subs = self._subs.get(owner_id)
                if subs:
                    subs.discard(queue)
                    if not subs:
                        self._subs.pop(owner_id, None)
