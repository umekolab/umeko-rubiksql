"""Project exact-owner descriptions only. Narrower scopes use the run overlay."""
import hashlib
import hmac
from urllib.parse import urlencode

import httpx

import knowledge_store as store
from scope_admin import AdminError, _inspect


def apply_items(bridge, target, items, *, deleted=(), cancelled=lambda: False):
    if not items and not deleted:
        return True
    eid = target["engine_id"]
    tables = target.get("tables") or _inspect(bridge.root / target["db"])[0]
    schema = {t["name"]: {c["name"] for c in t["columns"]} for t in tables}
    owner_key = hmac.new(str(bridge.state["secret"]).encode(), b"umeko-desktop-owner-v1",
                         hashlib.sha256).hexdigest()[:16]
    relay = getattr(bridge, "relay", None)
    if cancelled():
        return False
    if relay is not None:
        relay.query_activity(1)
    try:
        if relay is not None:
            bridge.http.get(relay.embed_endpoint() + "/models",
                            headers={"Authorization": "Bearer " + relay.embed_token},
                            timeout=30).raise_for_status()
        for item in [*items, *deleted]:
            if cancelled():
                return False
            table, column = item["table_name"], item.get("column_name") or ""
            remove = item in deleted or not item.get("enabled", True) or not item.get("content", "").strip()
            from rubiksql_hb.identifiers import RelationIdentifier
            relation = RelationIdentifier(schema="main", relation=table).stable_id
            key = dict(owner_key=owner_key, source_id=eid, kind="column" if column else "table", table=relation)
            if column:
                key["column"] = column
            if table not in schema or (column and column not in schema[table]):
                state = "unmatched_column"
            elif remove:
                try:
                    bridge.api("/user-descriptions?" + urlencode(key), method="DELETE")
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code != 404:
                        raise
                state = "cleared"
            else:
                bridge.api("/user-descriptions", dict(key, desc=item["content"], origin="hand",
                                                      skip_safety=True), method="PUT")
                state = "applied"
            if item not in deleted and not cancelled():
                store.set_projection(bridge.root, item["id"], eid, item["revision"], state)
        return not cancelled()
    finally:
        if relay is not None:
            relay.query_activity(-1)


def project(bridge, kind, owner, items, *, deleted=()):
    group = "sessions" if kind == "session" else "scopes"
    with bridge.mutex:
        files = bridge.state.get(group, {}).get(owner, {}).get("files", {})
        rows = [dict(row) for row in files.values() if row.get("ready") and not row.get("cancelled")]
    for row in rows:
        source = row.get("source_id") or row.get("source")
        active = [i for i in items if i["logical_source_id"] == source]
        removed = [i for i in deleted if i["logical_source_id"] == source]
        apply_items(bridge, row, active, deleted=removed)


def put(bridge, kind, owner, body):
    from preview_commit import targets
    items = body.get("items", [body])
    if not isinstance(items, list) or not items or not all(
            isinstance(i, dict) and isinstance(i.get("logical_source_id"), str)
            and i["logical_source_id"] for i in items):
        raise AdminError(400, dict(error="invalid_items", error_code="invalid_items"))
    with bridge.mutex:
        targets(bridge, dict(owner_kind=kind, owner_id=owner, items=items))
        saved = store.upsert_descriptions(bridge.root, kind, owner, items)
        revision = store.get_revision(bridge.root, kind, owner)
    project(bridge, kind, owner, saved)
    return dict(items=saved, revision=revision)


def remove(bridge, kind, owner, item_id):
    with bridge.mutex:
        rows = store.list_descriptions(bridge.root, kind, owner)
        item = next((x for x in rows if x["id"] == item_id), None)
        if item is None or not store.delete_description(bridge.root, kind, owner, item_id):
            raise AdminError(404, dict(error="description_not_found", error_code="description_not_found"))
        revision = store.get_revision(bridge.root, kind, owner)
    project(bridge, kind, owner, [], deleted=[item])
    return dict(deleted_description_id=item_id, revision=revision)

