"""Validate the same logical targets at preview and atomic confirmation."""
from __future__ import annotations

import json
from pathlib import Path

import knowledge_store as store
from scope_admin import AdminError, _inspect


def fail(code, status=409):
    raise AdminError(status, {"error": code, "error_code": code})


def targets(bridge, record):
    owner, kind = record["owner_id"], record["owner_kind"]
    ids = {item.get("logical_source_id") for item in record["items"]}
    ids.add(record.get("logical_source_id"))
    ids.discard(None)
    if not ids:
        return {}
    with bridge.mutex:
        if kind == "session":
            with bridge.session_scope(owner):
                rows = bridge._visible_rows()
        else:
            scopes = bridge.state.get("scopes", {})
            rows = [row for key in {owner, "global"}
                    for row in scopes.get(key, {}).get("files", {}).values()]
        result = {}
        for row in rows:
            source = row.get("source_id")
            if source not in ids or not row.get("ready") or row.get("cancelled"):
                continue
            tables = row.get("tables")
            if not tables and row.get("db"):
                tables, _ = _inspect(Path(bridge.root) / row["db"])
            result[source] = (row["engine_id"], tuple(
                (table["name"], tuple((c["name"], c.get("type")) for c in table["columns"]))
                for table in tables or ()))
        if ids != result.keys():
            fail("schema_changed")
        return result


def replay(root, kind, owner, preview_id, commit_id):
    if not isinstance(commit_id, str) or not commit_id.strip():
        fail("commit_id_required", 400)
    with store.database(root) as db:
        if db is None or not db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='knowledge_preview_commits'").fetchone():
            return None
        row = db.execute("SELECT * FROM knowledge_preview_commits WHERE commit_id=?", (commit_id,)).fetchone()
        if row:
            if (row["owner_kind"], row["owner_id"], row["preview_id"]) != (kind, owner, preview_id):
                fail("commit_conflict")
            return json.loads(row["response_json"])


def commit(root, bridge, kind, owner, preview_id, payload):
    import knowledge_preview as preview
    commit_id = payload.get("commit_id")
    with bridge.mutex, preview._LOCK:
        prior = replay(root, kind, owner, preview_id, commit_id)
        if prior is not None:
            return prior
        record = preview._PREVIEWS.get(preview_id)
        if not record or (record["owner_kind"], record["owner_id"]) != (kind, owner):
            fail("preview_not_found", 404)
        if preview._expired(record):
            fail("preview_expired", 410)
        if record["status"] != "ready":
            fail("preview_not_ready")
        items = payload.get("items", record["items"])
        if not isinstance(items, list) or not items or not all(isinstance(i, dict) for i in items):
            fail("invalid_items", 400)
        items = [dict(i, logical_source_id=i.get("logical_source_id", record.get("logical_source_id")))
                 for i in items]
        descriptions = record["kind"] == "descriptions"
        if descriptions and any(not isinstance(i["logical_source_id"], str)
                                or not i["logical_source_id"].strip() for i in items):
            fail("invalid_items", 400)
        current = targets(bridge, dict(record, items=items))
        if any(record["targets"][key] != value for key, value in current.items()
               if key in record["targets"]):
            fail("schema_changed")
        with store.atomic(root):
            if descriptions:
                saved = store.upsert_descriptions(root, kind, owner, items)
            else:
                saved = [store.create_rule(root, kind, owner, item) for item in items]
            response = dict(commit_id=commit_id, preview_id=preview_id, committed=len(saved), items=saved)
            store.save_preview_commit(root, commit_id, preview_id, kind, owner, response)
        record.update(status="committed", commit_id=commit_id)
    if descriptions:
        from description_admin import project
        project(bridge, kind, owner, saved)
    return response

