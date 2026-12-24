"""Bridge-owned cold-readable SQLite metadata store."""
from __future__ import annotations
import json, re, sqlite3, time
from contextlib import closing
from pathlib import Path
from uuid import uuid4

OWNER_KINDS={'global','project','session'}
CONTAINER_RE=re.compile(r'^dc_[0-9a-f]{12,32}$',re.ASCII)
SCHEMA='''
CREATE TABLE IF NOT EXISTS knowledge_items(id TEXT PRIMARY KEY,kind TEXT NOT NULL,owner_kind TEXT NOT NULL,owner_id TEXT NOT NULL,logical_source_id TEXT,table_name TEXT,column_name TEXT,title TEXT NOT NULL,rule_key TEXT,content TEXT NOT NULL,triggers_json TEXT,enabled INTEGER NOT NULL DEFAULT 1,revision INTEGER NOT NULL DEFAULT 1,origin TEXT NOT NULL DEFAULT 'hand',created_at REAL NOT NULL,updated_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS idx_knowledge_owner ON knowledge_items(owner_kind,owner_id,kind);
CREATE TABLE IF NOT EXISTS document_containers(id TEXT PRIMARY KEY,owner_kind TEXT NOT NULL,owner_id TEXT NOT NULL,default_collection_id TEXT,revision INTEGER NOT NULL DEFAULT 1,state TEXT NOT NULL DEFAULT 'active',created_at REAL NOT NULL,updated_at REAL NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS container_owner ON document_containers(owner_kind,owner_id);
CREATE TABLE IF NOT EXISTS document_collections(container_id TEXT NOT NULL,collection_id TEXT NOT NULL,logical_source_id TEXT,revision INTEGER NOT NULL DEFAULT 1,PRIMARY KEY(container_id,collection_id),FOREIGN KEY(container_id) REFERENCES document_containers(id) ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS document_records(id TEXT PRIMARY KEY,container_id TEXT NOT NULL,collection_id TEXT NOT NULL,logical_source_id TEXT,display_name TEXT NOT NULL,source_path TEXT,staged_path TEXT,format TEXT NOT NULL,page_count INTEGER,chunk_count INTEGER,revision INTEGER NOT NULL DEFAULT 1,state TEXT NOT NULL DEFAULT 'ready',error TEXT,warnings_json TEXT,document_revision INTEGER NOT NULL DEFAULT 1,metadata_method TEXT DEFAULT 'local_only',created_at REAL NOT NULL,updated_at REAL NOT NULL,FOREIGN KEY(container_id) REFERENCES document_containers(id) ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS knowledge_projections(item_id TEXT NOT NULL,engine_id TEXT NOT NULL,applied_revision INTEGER NOT NULL,state TEXT NOT NULL,error TEXT,updated_at REAL NOT NULL,PRIMARY KEY(item_id,engine_id));
'''

from contextlib import contextmanager


def path_for(root):
    return Path(root) / "knowledge.sqlite3"


@contextmanager
def database(root, *, write=False):
    path = path_for(root)
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.is_file():
        yield None
        return
    target = path.resolve().as_uri() + ("?mode=rwc" if write else "?mode=ro")
    with closing(sqlite3.connect(target, uri=True, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        if write:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA foreign_keys=ON")
            db.executescript(SCHEMA)
            db.execute("BEGIN IMMEDIATE")
        with db:
            yield db


def initialize(root):
    with database(root, write=True):
        pass


def _owner(kind, owner):
    if kind not in OWNER_KINDS or not owner or (kind == "global") != (owner == "global"):
        raise ValueError("invalid owner")


def _rule(row):
    item = dict(row)
    item["enabled"] = bool(item["enabled"])
    item["triggers"] = json.loads(item.pop("triggers_json") or "[]")
    return item


def list_rules(root, kind, owner):
    _owner(kind, owner)
    with database(root) as db:
        if db is None:
            return []
        return [_rule(r) for r in db.execute("""
            SELECT * FROM knowledge_items WHERE kind='rule' AND owner_kind=? AND owner_id=?
            ORDER BY updated_at DESC,id""", (kind, owner))]


def _write_rule(root, kind, owner, payload, rule_id=None):
    _owner(kind, owner)
    with database(root, write=True) as db:
        now = time.time()
        if rule_id:
            row = db.execute("""SELECT * FROM knowledge_items WHERE id=? AND kind='rule'
                              AND owner_kind=? AND owner_id=?""", (rule_id, kind, owner)).fetchone()
            if not row:
                return None
            item = _rule(row)
            item["revision"] += 1
        else:
            item = dict(id="rule_" + uuid4().hex[:16], kind="rule", owner_kind=kind, owner_id=owner,
                        logical_source_id=None, rule_key=None, triggers=[], enabled=True, revision=1,
                        origin="hand", created_at=now)
        for field in ("title", "content", "origin", "logical_source_id", "rule_key", "enabled", "triggers"):
            if field in payload:
                item[field] = payload[field]
        for field in ("title", "content", "origin"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError("invalid " + field)
        for field in ("logical_source_id", "rule_key"):
            if item[field] is not None and not isinstance(item[field], str):
                raise ValueError("invalid " + field)
        if not isinstance(item["enabled"], bool) or not isinstance(item["triggers"], list):
            raise ValueError("invalid enabled or triggers")
        item.update(updated_at=now, triggers_json=json.dumps(item.pop("triggers"), ensure_ascii=False))
        db.execute("""INSERT INTO knowledge_items(id,kind,owner_kind,owner_id,logical_source_id,title,
                      rule_key,content,triggers_json,enabled,revision,origin,created_at,updated_at)
                      VALUES (:id,:kind,:owner_kind,:owner_id,:logical_source_id,:title,:rule_key,
                      :content,:triggers_json,:enabled,:revision,:origin,:created_at,:updated_at)
                      ON CONFLICT(id) DO UPDATE SET logical_source_id=:logical_source_id,title=:title,
                      rule_key=:rule_key,content=:content,triggers_json=:triggers_json,enabled=:enabled,
                      revision=:revision,origin=:origin,updated_at=:updated_at""", item)
        return _rule(item)


def create_rule(root, kind, owner, payload):
    return _write_rule(root, kind, owner, payload)


def update_rule(root, kind, owner, rule_id, payload):
    return _write_rule(root, kind, owner, payload, rule_id)


def delete_rule(root, kind, owner, rule_id):
    with database(root, write=True) as db:
        return bool(db.execute("""DELETE FROM knowledge_items WHERE id=? AND kind='rule'
                               AND owner_kind=? AND owner_id=?""", (rule_id, kind, owner)).rowcount)


def ensure_container(root, kind, owner, cid=None, col=None, logical_source_id=None):
    _owner(kind, owner)
    with database(root, write=True) as db:
        row = db.execute("SELECT * FROM document_containers WHERE owner_kind=? AND owner_id=?",
                         (kind, owner)).fetchone()
        if row:
            if row["state"] != "active" or cid and row["id"] != cid:
                raise ValueError("inactive or mismatched container")
            cid = row["id"]
        else:
            if cid:
                raise ValueError("container removed")
            cid = "dc_" + uuid4().hex[:16]
            now = time.time()
            db.execute("""INSERT INTO document_containers(id,owner_kind,owner_id,created_at,updated_at)
                          VALUES(?,?,?,?,?)""", (cid, kind, owner, now, now))
        existing = db.execute("""SELECT collection_id FROM document_collections
                                 WHERE container_id=? AND logical_source_id IS ?""",
                              (cid, logical_source_id)).fetchone()
        if existing:
            if col and existing[0] != col:
                raise ValueError("collection mismatch")
            col = existing[0]
        elif col:
            db.execute("""INSERT INTO document_collections(container_id,collection_id,logical_source_id)
                          VALUES(?,?,?)""", (cid, col, logical_source_id))
            if logical_source_id is None:
                db.execute("UPDATE document_containers SET default_collection_id=? WHERE id=?", (col, cid))
        return dict(container_id=cid, collection_id=col)


def list_documents(root, kind=None, owner=None, cid=None):
    with database(root) as db:
        if db is None:
            return []
        sql = """SELECT d.*,c.owner_kind,c.owner_id,c.revision AS container_revision
                 FROM document_records d JOIN document_containers c ON c.id=d.container_id
                 WHERE d.state='ready' AND c.state='active'"""
        params = []
        if kind:
            _owner(kind, owner)
            sql += " AND c.owner_kind=? AND c.owner_id=?"
            params.extend((kind, owner))
        if cid:
            sql += " AND c.id=?"
            params.append(cid)
        return [_document(r) for r in db.execute(sql + " ORDER BY d.updated_at DESC,d.id", params)]


def _document(row):
    item = dict(row)
    item["document_id"] = item["id"]
    item["warnings"] = json.loads(item.pop("warnings_json") or "[]")
    return item


def sync_container_revision(db, cid, col, container):
    """Mirror the engine revision in the document record transaction."""
    if container["id"] != cid:
        raise ValueError("unexpected engine container")
    db.execute("UPDATE document_containers SET revision=?,updated_at=? WHERE id=?",
               (container["revision"], time.time(), cid))
    db.execute("""UPDATE document_collections SET revision=revision+1
                  WHERE container_id=? AND collection_id=?""", (cid, col))


def upsert_document(root, kind, owner, p, cid, col):
    did = p.get("document_id") or p["id"]
    with database(root, write=True) as db:
        target = db.execute("""SELECT x.logical_source_id FROM document_containers c
                            JOIN document_collections x ON c.id=x.container_id
                            WHERE c.id=? AND x.collection_id=? AND c.owner_kind=? AND c.owner_id=?
                            AND c.state='active'""", (cid, col, kind, owner)).fetchone()
        if not target:
            raise ValueError("container unavailable")
        old = db.execute("SELECT * FROM document_records WHERE id=?", (did,)).fetchone()
        if old and old["container_id"] != cid:
            raise ValueError("document owner mismatch")
        now = time.time()
        revision = old["revision"] + 1 if old else 1
        db.execute("""INSERT OR REPLACE INTO document_records
                      (id,container_id,collection_id,logical_source_id,display_name,source_path,
                       staged_path,format,page_count,chunk_count,revision,warnings_json,
                       document_revision,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                   (did, cid, col, target[0], p["display_name"], p["source_path"], p["staged_path"],
                    p["format"], p.get("page_count"), p.get("chunk_count"), revision,
                    json.dumps(p.get("warnings") or []), revision, old["created_at"] if old else now, now))
        sync_container_revision(db, cid, col, p["container"])
        return _document(db.execute("SELECT * FROM document_records WHERE id=?", (did,)).fetchone())


def delete_document(root, kind, owner, did, container):
    with database(root, write=True) as db:
        row = db.execute("""SELECT d.* FROM document_records d JOIN document_containers c
                            ON c.id=d.container_id WHERE d.id=? AND c.owner_kind=? AND c.owner_id=?""",
                         (did, kind, owner)).fetchone()
        if not row:
            return False
        db.execute("DELETE FROM document_records WHERE id=?", (did,))
        sync_container_revision(db, row["container_id"], row["collection_id"], container)
        return True


def library(root, kind, owner):
    from scope_admin import read_sources
    file = Path(root) / "bridge.json"
    state = json.loads(file.read_text("utf8")) if file.exists() else {}
    result = dict(sources=read_sources(root, state, kind, owner)["sources"],
                  documents=list_documents(root, kind, owner), rules=list_rules(root, kind, owner))
    result["counts"] = {key: len(items) for key, items in result.items()}
    return result


def mark_deleting(root, kind, owner):
    if not path_for(root).exists():
        return []
    with database(root, write=True) as db:
        db.execute("UPDATE document_containers SET state='deleting' WHERE owner_kind=? AND owner_id=?",
                   (kind, owner))
        return [r[0] for r in db.execute("SELECT id FROM document_containers WHERE owner_kind=? AND owner_id=?",
                                        (kind, owner))]


def purge_owner(root, kind, owner):
    with database(root, write=True) as db:
        ids = [r[0] for r in db.execute("SELECT id FROM document_containers WHERE owner_kind=? AND owner_id=?",
                                        (kind, owner))]
        db.execute("DELETE FROM document_containers WHERE owner_kind=? AND owner_id=?", (kind, owner))
        db.execute("DELETE FROM knowledge_items WHERE owner_kind=? AND owner_id=?", (kind, owner))
        return ids
