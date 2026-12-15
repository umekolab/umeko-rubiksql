"""Incremental conversation storage; preserve the public hydrated state shape."""
from __future__ import annotations

import asyncio
import copy

from .db import dumps, loads, now_iso

COLLECTIONS = ("messages", "tool_calls", "records", "reads", "progress", "model_requests", "protocol_failures")
VERSION = "_p395_incremental"
TRACKER = "_p395_saved"
WRITER = "_p395_writer"


def hydrate(db, state):
    if not state.pop(VERSION, False):
        return state
    for name in COLLECTIONS:
        state[name] = []
    state["record_data"] = {}
    aliases = {}
    for row in db.query("SELECT collection,item_key,record_json FROM diagnosis_agent_items WHERE conversation_id=? ORDER BY collection,position",
                        (state["conversation_id"],)):
        value = loads(row["record_json"])
        if row["collection"] == "record_data":
            state["record_data"][row["item_key"]] = value
        elif row["collection"] == "record_alias":
            aliases[row["item_key"]] = value
        else:
            state[row["collection"]].append(value)
    def resolve(key):
        if key in aliases:
            state["record_data"][key] = resolve(aliases.pop(key))
        return state["record_data"][key]
    for key in list(aliases):
        resolve(key)
    state[TRACKER] = {"counts": {name: len(state[name]) for name in COLLECTIONS},
                      "records": set(state["record_data"]),
                      "requests": {index: dumps(value) for index, value in enumerate(state["model_requests"])}}
    return state


def save(db, state, clean):
    """Called by one sequential worker per conversation, never the event loop."""
    saved = state[TRACKER]
    counts = saved.setdefault("counts", {})
    known_records = saved.setdefault("records", set())
    requests = saved.setdefault("requests", {})
    updates = []
    cid, scope = state["conversation_id"], state["scope"]
    for name in COLLECTIONS:
        values = state.get(name, ())
        # A timed request may already have been stored before its final timing
        # fields arrive. Older completed requests never change afterwards.
        start = max(0, counts.get(name, 0) - 1) if name == "model_requests" else counts.get(name, 0)
        for index in range(start, len(values)):
            text = dumps(clean(values[index]))
            if name != "model_requests" or requests.get(index) != text:
                updates.append((cid, name, str(index), index, text))
    aliases = {call["record_id"]: call["arguments"]["record_id"] for call in state.get("tool_calls", ())
               if call["name"] == "read_tool_result" and call["arguments"].get("record_id")
               and not call["arguments"].get("saved_result_id")}
    for key, value in state.get("record_data", {}).items():
        if key not in known_records:
            original = aliases.get(key)
            collection, payload = ("record_alias", original) if original in state["record_data"] else ("record_data", value)
            updates.append((cid, collection, key, 0, dumps(clean(payload))))
    metadata = {key: value for key, value in state.items()
                if key not in {*COLLECTIONS, "record_data", TRACKER, WRITER}}
    metadata[VERSION] = True
    text = dumps(clean(metadata))
    with db.tx() as cur:
        if scope.get("run_id"):
            cur.execute("INSERT OR REPLACE INTO diagnosis_model_requests(id,run_id,record_json) VALUES (?,?,?)",
                        (cid, scope["run_id"], text))
        else:
            cur.execute("INSERT OR REPLACE INTO admin_diagnosis_model_requests(id,exchange_id,diagnosis_id,record_json) VALUES (?,?,?,?)",
                        (cid, cid, scope.get("diagnosis_id"), text))
            cur.execute("UPDATE admin_diagnosis_exchanges SET status=?,ended_at=? WHERE id=?",
                        (state["status"], None if state["status"] == "running" else now_iso(), cid))
        for row in updates:
            cur.execute("INSERT OR REPLACE INTO diagnosis_agent_items(conversation_id,collection,item_key,position,record_json) VALUES (?,?,?,?,?)", row)
    counts.update({name: len(state.get(name, ())) for name in COLLECTIONS})
    known_records.update(state.get("record_data", {}))
    for _, name, key, _, value in updates:
        if name == "model_requests":
            requests[int(key)] = value


class Writer:
    """Capture immutable history references and move cleaning/JSON/SQL to a thread."""
    def __init__(self, save):
        self.save, self.pending, self.latest = save, None, None
        self.published = None

    def request(self, state):
        state.setdefault(TRACKER, {})
        # Tool values/history are immutable once appended. Only TimedClient's
        # last request is updated in place while the provider stream is active.
        view = {key: value for key, value in state.items() if key != WRITER}
        for name in COLLECTIONS:
            view[name] = tuple(state.get(name, ()))
        if view["model_requests"]:
            view["model_requests"] = (*view["model_requests"][:-1], copy.deepcopy(view["model_requests"][-1]))
        view["record_data"] = dict(state["record_data"])
        # Multiple synchronous callbacks in one model/tool turn can share one
        # save. Every progress/request entry remains in the latest history view.
        # Keep the captured view after _write consumes the queue. Its public
        # history is immutable; only the private save tracker changes in SQL
        # workers. Readers must never traverse the live in-flight request.
        self.published = self.latest = view
        if self.pending is None or self.pending.done():
            if self.pending is not None:
                self.pending.result()
            self.pending = asyncio.create_task(self._write())

    async def _write(self):
        while self.latest is not None:
            view, self.latest = self.latest, None
            await asyncio.to_thread(self.save, view)

    async def flush(self):
        if self.pending is not None:
            await self.pending
