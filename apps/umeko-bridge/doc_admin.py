"""Stage scope documents under opaque names and publish only after engine success."""
from contextlib import contextmanager
from pathlib import Path
import shutil
from uuid import uuid4

from contract import DOCUMENT_FORMATS
from knowledge_store import delete_document, ensure_container, list_documents, upsert_document
from scope_admin import AdminError


def list_for(root, kind, owner):
    return list_documents(root, kind, owner)


def _current(root, kind, owner, did):
    for row in list_documents(root, kind, owner):
        if row["id"] == did:
            return row
    raise AdminError(404, {"error": "document_not_found"})


def _ready(bridge, kind, owner):
    if not bridge.started.wait(180) or bridge.failed:
        raise RuntimeError("engine unavailable")
    if kind == "session" and (owner in bridge.deleting_sessions or owner not in bridge.state["sessions"]):
        raise AdminError(404, {"error": "unknown_session"})


@contextmanager
def _activity(bridge):
    with bridge.mutex:
        bridge.document_imports += 1
    relay = bridge.relay
    try:
        relay.query_activity(1)
        try:
            bridge.http.get(relay.embed_endpoint() + "/models",
                            headers={"Authorization": "Bearer " + relay.embed_token},
                            timeout=30).raise_for_status()
            yield
        finally:
            relay.query_activity(-1)
    finally:
        with bridge.mutex:
            bridge.document_imports -= 1


def add(root, bridge, kind, owner, payload):
    return _publish(root, bridge, kind, owner, payload)


def replace(root, bridge, kind, owner, doc_id, payload):
    return _publish(root, bridge, kind, owner, payload, doc_id)


def _publish(root, bridge, kind, owner, payload, doc_id=None):
    with bridge._session_lock(("documents", kind, owner)):
        _ready(bridge, kind, owner)
        old = _current(root, kind, owner, doc_id) if doc_id else {}
        source = Path(payload.get("path") or old.get("staged_path") or "")
        fmt = source.suffix.lower().lstrip(".")
        if fmt not in DOCUMENT_FORMATS or not source.is_file():
            raise ValueError("invalid document path or format")
        if fmt == "docx":
            with source.open("rb") as handle:
                if handle.read(8) == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
                    raise AdminError(400, {"error": "encrypted_document", "error_code": "encrypted_document"})
        name = payload.get("display_name") or payload.get("name") or (
            source.name if payload.get("path") else old["display_name"])
        if not isinstance(name, str) or not name.strip():
            raise ValueError("invalid display name")
        target = payload.get("logical_source_id", old.get("logical_source_id"))
        if target is not None and (not isinstance(target, str) or not target.strip()):
            raise ValueError("invalid target")
        did = doc_id or "doc_" + uuid4().hex[:16]
        with _activity(bridge):
            # Serialize admission with the session deletion marker, never with embedding.
            with bridge._session_lock(owner):
                _ready(bridge, kind, owner)
                cid = ensure_container(root, kind, owner)["container_id"]
                mapping = bridge.api("/document-containers", dict(
                    container_id=cid, logical_source_id=target, use_model_metadata=False))
                col = mapping["collection_id"]
                ensure_container(root, kind, owner, cid, mapping["default_collection_id"])
                if target is not None:
                    ensure_container(root, kind, owner, cid, col, target)
                final = Path(root) / "docs" / cid / (did + "." + fmt)
                final.parent.mkdir(parents=True, exist_ok=True)
                backup = final.with_suffix(".bak")
                if final.exists():
                    final.replace(backup)
                try:
                    shutil.copyfile(backup if source == final else source, final)
                except BaseException:
                    final.unlink(missing_ok=True)
                    if backup.exists():
                        backup.replace(final)
                    raise
            path = f"/document-containers/{cid}/collections/{old.get('collection_id', col)}/documents"
            request = dict(path=str(final), display_name=name, document_id=did, target_collection_id=col)
            try:
                reply = bridge.api(path + "/" + did, request, "PUT") if old else bridge.api(path, request)
            except BaseException:
                final.unlink(missing_ok=True)
                if backup.exists():
                    backup.replace(final)
                raise
            backup.unlink(missing_ok=True)
            if old and Path(old["staged_path"]) != final:
                Path(old["staged_path"]).unlink(missing_ok=True)
            record = dict(reply, document_id=did, display_name=name, format=fmt, staged_path=str(final),
                          source_path=payload.get("path") or old.get("source_path"))
            return upsert_document(root, kind, owner, record, cid, col)


def remove(root, bridge, kind, owner, doc_id):
    with bridge._session_lock(("documents", kind, owner)):
        _ready(bridge, kind, owner)
        old = _current(root, kind, owner, doc_id)
        reply = bridge.api(f"/document-containers/{old['container_id']}/collections/{old['collection_id']}"
                   f"/documents/{doc_id}", method="DELETE")
        ok = delete_document(root, kind, owner, doc_id, reply["container"])
        Path(old["staged_path"]).unlink(missing_ok=True)
        return {"deleted_document_id": doc_id, "deleted": ok}
