"""Always-on, additive run facts; observations never enter model messages."""
from __future__ import annotations

import json
import logging
import time
from copy import deepcopy
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime

from rubiksql_hb.observation import OBSERVER

CURRENT = ContextVar("run_facts", default=None)
_PHASE = ContextVar("run_request_phase", default=None)


class Facts:
    def __init__(self, emit):
        self.emit = emit
        self.step = 0
        self.pending_knowledge = []
        self.requests = {}

    @property
    def phase(self):
        return _PHASE.get()

    @contextmanager
    def request_phase(self, phase):
        token = _PHASE.set(phase)
        try:
            yield
        finally:
            _PHASE.reset(token)

    def mark_answer_request(self, logical_id):
        """Annotate only the actual completed request that supplied an answer."""
        record = next((item for item in reversed(list(self.requests.values()))
                       if item.get("logical_id") == logical_id and item.get("completed") is True), None)
        if record is not None:
            self.record("model_request", **{**record, "phase": "answer"})

    def record(self, event, **payload):
        try:
            if event == "model_request" and payload.get("id"):
                self.requests[payload["id"]] = {**self.requests.get(payload["id"], {}), **payload}
            if event == "action" and payload.get("kind") == "retry":
                from ..llm.request_facts import note_retry
                note_retry(self, reason=payload.get("message"))
            self.emit("fact." + event, {"step": self.step, **payload})
        except Exception:
            logging.getLogger(__name__).exception("Unable to record run observation")

    def deliver_knowledge(self):
        pending, self.pending_knowledge = self.pending_knowledge, []
        for payload in pending:
            self.record("knowledge", **payload, delivered_at=datetime.now(UTC).isoformat())

    @contextmanager
    def logical_request(self, identity=None):
        from ..ids import new_id
        from ..llm.request_facts import LOGICAL
        token = LOGICAL.set(identity or LOGICAL.get() or new_id())
        try:
            yield
        finally:
            LOGICAL.reset(token)

    @contextmanager
    def span(self, category, **metadata):
        started = time.time()
        try:
            yield
        finally:
            ended = time.time()
            self.record("span", category=category, started=started, ended=ended, **metadata)
            if category == "waiting" and metadata.get("operation") == "model_retry_delay":
                from ..llm.request_facts import note_retry
                note_retry(self, wait=ended - started)

    @contextmanager
    def sql_observer(self, call_id):
        records = []
        def observe(record):
            records.append(record)
            self.record("span", call_id=call_id, **record)
        token = OBSERVER.set(observe)
        try:
            yield records
        finally:
            OBSERVER.reset(token)

    def knowledge(self, source_id, name, result, text, *, call_id=None):
        try:
            self._knowledge(source_id, name, result, text, call_id=call_id)
        except Exception:
            logging.getLogger(__name__).exception("Unable to observe delivered knowledge")

    def _knowledge(self, source_id, name, result, text, *, call_id=None):
        # Preserve the exact served envelope alongside identity candidates. We never
        # fetch current knowledge to reconstruct what a historical request saw.
        # Only row shells are edited below. Snapshot the small identity/metadata
        # fields at the final boundary, rather than copying the entire tool page.
        rows = [dict(row) if isinstance(row, dict) else row for row in result] if isinstance(result, list) else []
        if isinstance(result, dict):
            rows = [{key: value for key, value in result.items() if key != "columns"}] if result.get("desc") or result.get("overview") else []
            for key in ("tables", "columns", "examples", "rules", *(("rows",) if name == "query_knowledge" else ())):
                for row in result.get(key) or []:
                    if isinstance(row, dict):
                        rows.append({"table": result.get("table") or result.get("table_name"), **row})
            if result.get("fragment") is not None:
                rows.append({"desc": result["fragment"], "table": result.get("table"), "field": result.get("field")})
        # Catalog/table pages contain real nested column records. Walk only the
        # returned page, never a later page, field reader, or current rule store.
        for row in list(rows):
            if not isinstance(row, dict):
                continue
            for column in row.get("columns") or []:
                if isinstance(column, dict):
                    rows.append({"table": row.get("table") or row.get("table_name") or row.get("name"), **column})
        for row in list(rows):
            if not isinstance(row, dict):
                continue
            own = row.get("personal_description")
            if not isinstance(own, dict) or own.get("source_id") != source_id:
                continue
            target = own.get("describes")
            if not isinstance(target, dict) or not own.get("owner_key") or not own.get("entity_id"):
                continue
            # Producer metadata comes from the actual own Rule. The outer desc
            # contains both sources; retain them as distinct delivered statements.
            row["desc"] = own.get("public_content") or ""
            row["_own_only"] = not row["desc"]
            rows.append({"desc": own.get("content"), "entity_id": own["entity_id"],
                         "title": own.get("title"), "table": target.get("table"), "column": target.get("column"),
                         "saved_by_user": True, "personal_identity": own, "_kind": "description"})
        from ..ids import new_id
        text_ref = call_id or new_id()
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or row.get("error"):
                continue
            if row.get("_own_only"):
                continue
            # Empty results and debug/summary envelopes are not knowledge rows.
            # In particular, wrapping tool text as an example fabricates [?]
            # and sql_length: 0 instead of preserving a retrieved example.
            if not any(row.get(key) is not None for key in (
                "desc", "overview", "content", "rule", "sql", "question", "title",
                "table", "table_name", "name", "column", "col_name", "synonym", "canonical", "value",
            )):
                continue
            metadata = row.get("knowledge_metadata") or row.get("provenance") or {}
            if not isinstance(metadata, dict):
                metadata = {}
            personal_identity = row.get("personal_identity") if isinstance(row.get("personal_identity"), dict) else {}
            kind = row.get("_kind") or ("rule" if row.get("title") and row.get("desc") or "rule" in name else "example" if row.get("sql") or "example" in name else "description")
            table = row.get("table_name") or row.get("table")
            column = row.get("column") or (row.get("name") if table and row.get("name") != table else None)
            ref = row.get("title") if kind == "rule" else json.dumps({"sourceId": source_id, "kind": "column" if column else "table", "table": table, "column": column}, ensure_ascii=False) if table else None
            original_source = row.get("source") if isinstance(row.get("source"), str) else personal_identity.get("source") or metadata.get("description_source")
            original_source = original_source if isinstance(original_source, str) else None
            labels = {"manual": "人工写的", "chat": "对话里确认", "auto": "自动学到", "public": "公共"}
            source = original_source if original_source in labels.values() else labels.get(original_source)
            content = str(row.get("desc") or row.get("overview") or row.get("content") or row.get("rule") or json.dumps(row, ensure_ascii=False, default=str))
            if kind == "example":
                from rubiksql_hb.model_render import model_tool_content
                content = model_tool_content(name, [row], {"entity": "example"})
            self.pending_knowledge.append(dict(id=str(row.get("virtual_id") or row.get("object_id") or row.get("entity_id") or f"{call_id or name}:{index}"),
                        call_id=call_id, source_id=source_id,
                        kind=kind, ref=ref, table=table, column=column, personal=bool(row.get("saved_by_user")),
                        owner_key=personal_identity.get("owner_key"), knowledge_version=personal_identity.get("knowledge_version"),
                        title=str(row.get("title") or row.get("table") or row.get("name") or name),
                        content=content, description=row.get("desc"),
                        rendered_text=text, rendered_text_ref=text_ref, source=source,
                        added_at=row.get("added_at") or row.get("created_at"),
                        identity={**{key: deepcopy(row[key]) for key in ("virtual_id", "object_id", "entity_id", "title", "tags", "table", "table_name", "name", "column", "knowledge_metadata", "saved_by_user", "describes") if key in row}, **deepcopy(personal_identity), "original_source": original_source},
                        metadata=deepcopy(metadata)))


class ObservedClient:
    """Same stream and arguments; times main and auxiliary requests alike."""
    def __init__(self, client, facts):
        self.client, self.facts = client, facts

    def __getattr__(self, name):
        return getattr(self.client, name)

    async def stream(self, messages, *, tools, system):
        model = getattr(getattr(self.client, "spec", None), "model", None)
        self.facts.record("model", model=model)
        with self.facts.logical_request(), self.facts.span("model", model=model):
            async for chunk in self.client.stream(messages, tools=tools, system=system):
                current = getattr(getattr(self.client, "spec", None), "model", None)
                if current != model:
                    self.facts.record("model", model=current)
                    model = current
                yield chunk
