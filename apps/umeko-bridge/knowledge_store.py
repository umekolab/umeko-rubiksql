"""Bridge-owned cold-readable SQLite metadata store."""
from __future__ import annotations
import json, re, sqlite3, time, threading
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
CREATE TABLE IF NOT EXISTS knowledge_revisions(scope_key TEXT PRIMARY KEY,revision INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS knowledge_preview_commits(commit_id TEXT PRIMARY KEY,preview_id TEXT NOT NULL,owner_kind TEXT NOT NULL,owner_id TEXT NOT NULL,response_json TEXT NOT NULL,created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS knowledge_synonyms(
 id TEXT PRIMARY KEY, revision INTEGER NOT NULL DEFAULT 1,
 scope TEXT NOT NULL, scope_id TEXT NOT NULL, logical_source_id TEXT,
 table_name TEXT, column_name TEXT, synonym TEXT NOT NULL, canonical TEXT NOT NULL,
 enabled INTEGER NOT NULL DEFAULT 1, updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_knowledge_synonyms_owner
 ON knowledge_synonyms(scope,scope_id,logical_source_id,table_name,column_name);
CREATE TABLE IF NOT EXISTS knowledge_examples(
 id TEXT PRIMARY KEY, revision INTEGER NOT NULL DEFAULT 1,
 scope TEXT NOT NULL, scope_id TEXT NOT NULL, logical_source_id TEXT,
 question TEXT NOT NULL, sql TEXT NOT NULL, referenced_tables_json TEXT NOT NULL DEFAULT '[]',
 notes TEXT, origin_run_id TEXT, origin_frame_id TEXT,
 verified_by_user INTEGER NOT NULL DEFAULT 0, enabled INTEGER NOT NULL DEFAULT 1,
 updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_knowledge_examples_owner
 ON knowledge_examples(scope,scope_id,logical_source_id);
'''

from contextlib import contextmanager

_ACTIVE_DB = threading.local()


class RevisionConflict(ValueError):
    """Raised when an optimistic knowledge update uses a stale revision."""

    def __init__(self, expected, current):
        self.expected = expected
        self.current = current
        super().__init__(f"revision conflict: expected {expected}, current {current}")


def path_for(root):
    return Path(root) / "knowledge.sqlite3"


@contextmanager
def database(root, *, write=False):
    path = path_for(root)
    active = getattr(_ACTIVE_DB, "connection", None)
    active_root = getattr(_ACTIVE_DB, "root", None)
    if active is not None and active_root == str(path.resolve()):
        # Nested store helpers participate in the outer transaction.  This is
        # important for preview commit, which writes its idempotency row and
        # canonical items atomically.
        yield active
        return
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
            _migrate_schema(db)
        previous = (getattr(_ACTIVE_DB, "connection", None), getattr(_ACTIVE_DB, "root", None))
        if write:
            _ACTIVE_DB.connection, _ACTIVE_DB.root = db, str(path.resolve())
        try:
            with db:
                yield db
        finally:
            if write:
                _ACTIVE_DB.connection, _ACTIVE_DB.root = previous


def initialize(root):
    with database(root, write=True):
        pass


@contextmanager
def atomic(root):
    """Expose one atomic bridge-store transaction to admin/preview code.

    Callers must use this only for local SQLite work.  Network calls remain
    outside the transaction so an unavailable engine cannot hold the database
    writer lock.
    """
    with database(root, write=True) as db:
        yield db


def _migrate_schema(db):
    """Apply small, transaction-safe migrations for stores created by Wave A.

    The bridge deliberately keeps this migration in the same transaction used by
    every writer.  A description's table-level column is represented by an empty
    string so SQLite's unique index treats it as one canonical row.
    """
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND name='idx_description_identity'").fetchone():
        return
    # Existing databases may have pre-canonical NULL column values.  Keep the
    # newest row for a duplicate identity before creating the partial index.
    db.execute("UPDATE knowledge_items SET column_name='' WHERE kind='description' AND column_name IS NULL")
    db.execute("UPDATE knowledge_items SET title=CASE WHEN column_name='' OR column_name IS NULL THEN table_name ELSE table_name||'.'||column_name END WHERE kind='description' AND (title IS NULL OR title='')")
    dupes = db.execute("""SELECT owner_kind,owner_id,COALESCE(logical_source_id,''),COALESCE(table_name,''),COALESCE(column_name,''),COUNT(*)
                         FROM knowledge_items WHERE kind='description'
                         GROUP BY owner_kind,owner_id,COALESCE(logical_source_id,''),COALESCE(table_name,''),COALESCE(column_name,'') HAVING COUNT(*)>1""").fetchall()
    for owner_kind, owner_id, source_id, table_name, column_name, _ in dupes:
        rows = db.execute("""SELECT id FROM knowledge_items WHERE kind='description' AND owner_kind=? AND owner_id=?
                            AND COALESCE(logical_source_id,'')=? AND COALESCE(table_name,'')=? AND COALESCE(column_name,'')=?
                            ORDER BY updated_at DESC,id""", (owner_kind,owner_id,source_id,table_name,column_name)).fetchall()
        for old in rows[1:]:
            db.execute("DELETE FROM knowledge_projections WHERE item_id=?", (old[0],))
            db.execute("DELETE FROM knowledge_items WHERE id=?", (old[0],))
    db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS idx_description_identity ON knowledge_items(
                owner_kind, owner_id, COALESCE(logical_source_id,''), COALESCE(table_name,''), COALESCE(column_name,''))
                WHERE kind='description'""")


def _scope_key(kind, owner):
    return f"{kind}:{owner}"


def get_revision(root, kind, owner):
    _owner(kind, owner)
    with database(root) as db:
        if db is None:
            return 0
        row = db.execute("SELECT revision FROM knowledge_revisions WHERE scope_key=?", (_scope_key(kind, owner),)).fetchone()
        return int(row[0]) if row else 0


def _bump_revision(db, kind, owner):
    key = _scope_key(kind, owner)
    db.execute("INSERT INTO knowledge_revisions(scope_key,revision) VALUES(?,1) ON CONFLICT(scope_key) DO UPDATE SET revision=knowledge_revisions.revision+1", (key,))
    return int(db.execute("SELECT revision FROM knowledge_revisions WHERE scope_key=?", (key,)).fetchone()[0])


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
        _bump_revision(db, kind, owner)
        return _rule(item)


def create_rule(root, kind, owner, payload):
    return _write_rule(root, kind, owner, payload)


def update_rule(root, kind, owner, rule_id, payload):
    return _write_rule(root, kind, owner, payload, rule_id)


def delete_rule(root, kind, owner, rule_id):
    _owner(kind, owner)
    with database(root, write=True) as db:
        changed = bool(db.execute("""DELETE FROM knowledge_items WHERE id=? AND kind='rule'
                               AND owner_kind=? AND owner_id=?""", (rule_id, kind, owner)).rowcount)
        if changed:
            _bump_revision(db, kind, owner)
        return changed


def _description(row, projection=None):
    item = dict(row)
    item["column_name"] = item.get("column_name") or ""
    item["enabled"] = bool(item.get("enabled", 1))
    if projection is not None:
        projection = dict(projection)
        item["projection"] = projection
        item["projection_state"] = projection.get("state")
        if projection.get("state") == "unmatched_column":
            item["unmatched_column"] = True
    else:
        item.setdefault("projection", None)
        item.setdefault("projection_state", None)
    return item


def list_descriptions(root, kind, owner, source_id=None, engine_id=None):
    """Return canonical descriptions with the most recent projection state.

    ``engine_id`` is optional because the cold GET admin path has no live
    engine.  When omitted, the newest projection for each item is returned.
    """
    _owner(kind, owner)
    with database(root) as db:
        if db is None:
            return []
        sql = "SELECT * FROM knowledge_items WHERE kind='description' AND owner_kind=? AND owner_id=?"
        params = [kind, owner]
        if source_id is not None:
            sql += " AND logical_source_id=?"
            params.append(source_id)
        sql += " ORDER BY updated_at DESC,id"
        rows = db.execute(sql, params).fetchall()
        result = []
        for row in rows:
            if engine_id:
                projection = db.execute("SELECT * FROM knowledge_projections WHERE item_id=? AND engine_id=?", (row["id"], engine_id)).fetchone()
            else:
                projection = db.execute("SELECT * FROM knowledge_projections WHERE item_id=? ORDER BY updated_at DESC,engine_id LIMIT 1", (row["id"],)).fetchone()
            result.append(_description(row, projection))
        return result


def _description_identity(db, kind, owner, source, table, column):
    return db.execute("""SELECT * FROM knowledge_items WHERE kind='description' AND owner_kind=? AND owner_id=?
                        AND COALESCE(logical_source_id,'')=COALESCE(?, '') AND COALESCE(table_name,'')=COALESCE(?, '')
                        AND COALESCE(column_name,'')=COALESCE(?, '')""", (kind, owner, source, table, column)).fetchone()


def upsert_descriptions(root, kind, owner, items):
    """Upsert one or more canonical table/column descriptions.

    The return value is always a list, allowing the bridge route to use the
    same function for its single-item and batch forms.
    """
    _owner(kind, owner)
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list) or not items:
        raise ValueError("items must be a non-empty list")
    now = time.time()
    result = []
    with database(root, write=True) as db:
        for payload in items:
            if not isinstance(payload, dict):
                raise ValueError("invalid description")
            table = payload.get("table_name")
            column = payload.get("column_name") or ""
            content = payload.get("content")
            source = payload.get("logical_source_id")
            if not isinstance(table, str) or not table.strip():
                raise ValueError("invalid table_name")
            if not isinstance(column, str) or not isinstance(content, str):
                raise ValueError("invalid description")
            if source is not None and not isinstance(source, str):
                raise ValueError("invalid logical_source_id")
            if "enabled" in payload and not isinstance(payload["enabled"], bool):
                raise ValueError("invalid enabled")
            row = _description_identity(db, kind, owner, source, table, column)
            if row:
                item = dict(row)
                item["revision"] = int(item.get("revision") or 0) + 1
                item["updated_at"] = now
                item["title"] = f"{table}.{column}" if column else table
                item["content"] = content
                if "enabled" in payload:
                    item["enabled"] = int(payload["enabled"])
                if payload.get("origin") is not None:
                    if not isinstance(payload["origin"], str):
                        raise ValueError("invalid origin")
                    item["origin"] = payload["origin"]
                db.execute("""UPDATE knowledge_items SET table_name=?,column_name=?,title=?,content=?,enabled=?,origin=?,revision=?,updated_at=? WHERE id=?""",
                           (table,column,item["title"],content,item["enabled"],item["origin"],item["revision"],now,item["id"]))
            else:
                iid = "description_" + uuid4().hex[:16]
                item = dict(id=iid,kind="description",owner_kind=kind,owner_id=owner,
                            logical_source_id=source,table_name=table,column_name=column,
                            title=f"{table}.{column}" if column else table,content=content,
                            enabled=int(payload.get("enabled", True)),revision=1,
                            origin=payload.get("origin") or "hand",created_at=now,updated_at=now)
                if not isinstance(item["origin"], str):
                    raise ValueError("invalid origin")
                db.execute("""INSERT INTO knowledge_items(id,kind,owner_kind,owner_id,logical_source_id,table_name,column_name,title,content,enabled,revision,origin,created_at,updated_at)
                              VALUES(:id,:kind,:owner_kind,:owner_id,:logical_source_id,:table_name,:column_name,:title,:content,:enabled,:revision,:origin,:created_at,:updated_at)""", item)
            result.append(item)
            _bump_revision(db, kind, owner)
        # Return the actual rows, including stable SQLite types.
        for i, item in enumerate(result):
            row = db.execute("SELECT * FROM knowledge_items WHERE id=?", (item["id"],)).fetchone()
            result[i] = _description(row)
    return result


def create_description(root, kind, owner, payload):
    return upsert_descriptions(root, kind, owner, payload)[0]


def delete_description(root, kind, owner, item_id):
    _owner(kind, owner)
    with database(root, write=True) as db:
        row = db.execute("SELECT id FROM knowledge_items WHERE id=? AND kind='description' AND owner_kind=? AND owner_id=?", (item_id,kind,owner)).fetchone()
        if not row:
            return False
        # There is no FK cascade on projections by design.  Clean these rows in
        # the same transaction as the monotonic revision bump.
        db.execute("DELETE FROM knowledge_projections WHERE item_id=?", (item_id,))
        db.execute("DELETE FROM knowledge_items WHERE id=?", (item_id,))
        _bump_revision(db, kind, owner)
        return True


def set_projection(root, item_id, engine_id, applied_revision, state="applied", error=None):
    if not item_id or not engine_id:
        raise ValueError("invalid projection identity")
    with database(root, write=True) as db:
        if not db.execute("SELECT 1 FROM knowledge_items WHERE id=? AND kind='description' AND revision=?",
                          (item_id, applied_revision)).fetchone():
            return  # An edit or delete won the race with this projection.
        db.execute("""INSERT INTO knowledge_projections(item_id,engine_id,applied_revision,state,error,updated_at)
                      VALUES(?,?,?,?,?,?) ON CONFLICT(item_id,engine_id) DO UPDATE SET applied_revision=excluded.applied_revision,
                      state=excluded.state,error=excluded.error,updated_at=excluded.updated_at""",
                   (item_id,engine_id,int(applied_revision),state,error,time.time()))


def clear_projections(root, *, item_id=None, engine_id=None):
    if item_id is None and engine_id is None:
        return
    with database(root, write=True) as db:
        if item_id is not None and engine_id is not None:
            db.execute("DELETE FROM knowledge_projections WHERE item_id=? AND engine_id=?", (item_id,engine_id))
        elif item_id is not None:
            db.execute("DELETE FROM knowledge_projections WHERE item_id=?", (item_id,))
        else:
            db.execute("DELETE FROM knowledge_projections WHERE engine_id=?", (engine_id,))


def clear_engine_projections(root, engine_id):
    """Remove all projection rows for a retired/deleted logical engine."""
    clear_projections(root, engine_id=engine_id)


def save_preview_commit(root, commit_id, preview_id, kind, owner, response):
    if not all(isinstance(x, str) and x for x in (commit_id, preview_id, kind, owner)):
        raise ValueError("invalid commit identity")
    encoded = json.dumps(response, ensure_ascii=False, separators=(",", ":"))
    with database(root, write=True) as db:
        old = db.execute("SELECT response_json FROM knowledge_preview_commits WHERE commit_id=?", (commit_id,)).fetchone()
        if old:
            return json.loads(old[0]), False
        db.execute("INSERT INTO knowledge_preview_commits(commit_id,preview_id,owner_kind,owner_id,response_json,created_at) VALUES(?,?,?,?,?,?)",
                   (commit_id,preview_id,kind,owner,encoded,time.time()))
        return response, True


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


# v0.5 run-level knowledge overlays.  These are kept in dedicated tables so
# old v0.4 knowledge.sqlite3 files can be opened and migrated without changing
# the canonical rule/description representation.
def _overlay_scope(kind, owner):
    _owner(kind, owner)
    return kind, owner


def _optional_text(payload, field):
    value = payload.get(field)
    if value is not None and not isinstance(value, str):
        raise ValueError("invalid " + field)
    return value


def _overlay_row(row, *, example=False):
    item = dict(row)
    item["enabled"] = bool(item.get("enabled", 1))
    if example:
        item["verified_by_user"] = bool(item.get("verified_by_user", 0))
        item["referenced_tables"] = json.loads(item.pop("referenced_tables_json") or "[]")
    return item


def _overlay_table_exists(db, table):
    return bool(db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone())


def list_synonyms(root, kind, owner, *, source_id=None, table_name=None, enabled=None):
    _overlay_scope(kind, owner)
    with database(root) as db:
        if db is None or not _overlay_table_exists(db, "knowledge_synonyms"):
            return []
        sql = "SELECT * FROM knowledge_synonyms WHERE scope=? AND scope_id=?"
        params = [kind, owner]
        if source_id is not None:
            sql += " AND logical_source_id=?"
            params.append(source_id)
        if table_name is not None:
            sql += " AND table_name=?"
            params.append(table_name)
        if enabled is not None:
            sql += " AND enabled=?"
            params.append(int(bool(enabled)))
        sql += " ORDER BY updated_at DESC,id"
        return [_overlay_row(row) for row in db.execute(sql, params)]


def _validate_synonym(payload, current=None):
    item = dict(current or {})
    item.setdefault("logical_source_id", None)
    item.setdefault("table_name", None)
    item.setdefault("column_name", None)
    for field in ("logical_source_id", "table_name", "column_name"):
        if field in payload:
            item[field] = _optional_text(payload, field)
    for field in ("synonym", "canonical"):
        if field in payload:
            value = payload[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError("invalid " + field)
            item[field] = value
    if not item.get("synonym") or not item.get("canonical"):
        raise ValueError("synonym and canonical are required")
    if "enabled" in payload:
        if not isinstance(payload["enabled"], bool):
            raise ValueError("invalid enabled")
        item["enabled"] = payload["enabled"]
    item.setdefault("enabled", True)
    return item


def create_synonym(root, kind, owner, payload):
    _overlay_scope(kind, owner)
    item = _validate_synonym(payload)
    now = time.time()
    item.update(id="synonym_" + uuid4().hex[:16], revision=1, scope=kind,
                scope_id=owner, updated_at=now)
    with database(root, write=True) as db:
        db.execute("""INSERT INTO knowledge_synonyms
            (id,revision,scope,scope_id,logical_source_id,table_name,column_name,
             synonym,canonical,enabled,updated_at)
            VALUES(:id,:revision,:scope,:scope_id,:logical_source_id,:table_name,
             :column_name,:synonym,:canonical,:enabled,:updated_at)""", item)
        _bump_revision(db, kind, owner)
    return item


def update_synonym(root, kind, owner, synonym_id, payload):
    _overlay_scope(kind, owner)
    expected = payload.get("revision")
    if not isinstance(expected, int) or isinstance(expected, bool):
        raise ValueError("revision is required")
    with database(root, write=True) as db:
        row = db.execute("SELECT * FROM knowledge_synonyms WHERE id=? AND scope=? AND scope_id=?",
                         (synonym_id, kind, owner)).fetchone()
        if not row:
            return None
        if int(row["revision"]) != expected:
            raise RevisionConflict(expected, int(row["revision"]))
        item = _validate_synonym(payload, _overlay_row(row))
        now = time.time()
        revision = expected + 1
        db.execute("""UPDATE knowledge_synonyms SET logical_source_id=?,table_name=?,column_name=?,
                     synonym=?,canonical=?,enabled=?,revision=?,updated_at=? WHERE id=?""",
                   (item.get("logical_source_id"), item.get("table_name"), item.get("column_name"),
                    item["synonym"], item["canonical"], int(item["enabled"]), revision, now, synonym_id))
        _bump_revision(db, kind, owner)
        out = _overlay_row(db.execute("SELECT * FROM knowledge_synonyms WHERE id=?", (synonym_id,)).fetchone())
        return out


def delete_synonym(root, kind, owner, synonym_id, revision=None):
    _overlay_scope(kind, owner)
    with database(root, write=True) as db:
        row = db.execute("SELECT revision FROM knowledge_synonyms WHERE id=? AND scope=? AND scope_id=?",
                         (synonym_id, kind, owner)).fetchone()
        if not row:
            return False
        if revision is not None:
            if not isinstance(revision, int) or isinstance(revision, bool):
                raise ValueError("invalid revision")
            if int(row[0]) != revision:
                raise RevisionConflict(revision, int(row[0]))
        db.execute("DELETE FROM knowledge_synonyms WHERE id=?", (synonym_id,))
        _bump_revision(db, kind, owner)
        return True


def list_examples(root, kind, owner, *, source_id=None, enabled=None):
    _overlay_scope(kind, owner)
    with database(root) as db:
        if db is None or not _overlay_table_exists(db, "knowledge_examples"):
            return []
        sql = "SELECT * FROM knowledge_examples WHERE scope=? AND scope_id=?"
        params = [kind, owner]
        if source_id is not None:
            sql += " AND logical_source_id=?"
            params.append(source_id)
        if enabled is not None:
            sql += " AND enabled=?"
            params.append(int(bool(enabled)))
        sql += " ORDER BY updated_at DESC,id"
        return [_overlay_row(row, example=True) for row in db.execute(sql, params)]


def _validate_example(payload, current=None):
    item = dict(current or {})
    item.setdefault("logical_source_id", None)
    item.setdefault("notes", None)
    item.setdefault("origin_run_id", None)
    item.setdefault("origin_frame_id", None)
    for field in ("logical_source_id", "question", "sql"):
        if field in payload:
            value = payload[field]
            if field == "logical_source_id" and value is None:
                item[field] = None
                continue
            if not isinstance(value, str) or (field != "logical_source_id" and not value.strip()):
                raise ValueError("invalid " + field)
            item[field] = value
    if not item.get("question") or not item.get("sql"):
        raise ValueError("question and sql are required")
    if "referenced_tables" in payload:
        value = payload["referenced_tables"]
        if not isinstance(value, list) or not value or not all(isinstance(x, str) and x for x in value):
            raise ValueError("invalid referenced_tables")
        item["referenced_tables"] = value
    else:
        item.setdefault("referenced_tables", [])
    for field in ("notes", "origin_run_id", "origin_frame_id"):
        if field in payload:
            item[field] = _optional_text(payload, field)
    if "verified_by_user" in payload:
        if not isinstance(payload["verified_by_user"], bool):
            raise ValueError("invalid verified_by_user")
        item["verified_by_user"] = payload["verified_by_user"]
    if "enabled" in payload:
        if not isinstance(payload["enabled"], bool):
            raise ValueError("invalid enabled")
        item["enabled"] = payload["enabled"]
    item.setdefault("verified_by_user", False)
    if item["verified_by_user"] is not True:
        raise ValueError("verified_by_user must be true")
    if not item.get("referenced_tables"):
        raise ValueError("referenced_tables is required")
    item.setdefault("enabled", True)
    return item


def create_example(root, kind, owner, payload):
    _overlay_scope(kind, owner)
    item = _validate_example(payload)
    now = time.time()
    item.update(id="example_" + uuid4().hex[:16], revision=1, scope=kind,
                scope_id=owner, updated_at=now)
    with database(root, write=True) as db:
        encoded_tables = json.dumps(item["referenced_tables"], ensure_ascii=False)
        db.execute("""INSERT INTO knowledge_examples
            (id,revision,scope,scope_id,logical_source_id,question,sql,
             referenced_tables_json,notes,origin_run_id,origin_frame_id,
             verified_by_user,enabled,updated_at)
            VALUES(:id,:revision,:scope,:scope_id,:logical_source_id,:question,:sql,
             :referenced_tables_json,:notes,:origin_run_id,:origin_frame_id,
             :verified_by_user,:enabled,:updated_at)""",
                   {**item, "referenced_tables_json": encoded_tables,
                    "verified_by_user": int(item["verified_by_user"]), "enabled": int(item["enabled"])})
        _bump_revision(db, kind, owner)
    return item


def update_example(root, kind, owner, example_id, payload):
    _overlay_scope(kind, owner)
    expected = payload.get("revision")
    if not isinstance(expected, int) or isinstance(expected, bool):
        raise ValueError("revision is required")
    with database(root, write=True) as db:
        row = db.execute("SELECT * FROM knowledge_examples WHERE id=? AND scope=? AND scope_id=?",
                         (example_id, kind, owner)).fetchone()
        if not row:
            return None
        if int(row["revision"]) != expected:
            raise RevisionConflict(expected, int(row["revision"]))
        item = _validate_example(payload, _overlay_row(row, example=True))
        now = time.time()
        revision = expected + 1
        db.execute("""UPDATE knowledge_examples SET logical_source_id=?,question=?,sql=?,
                     referenced_tables_json=?,notes=?,origin_run_id=?,origin_frame_id=?,
                     verified_by_user=?,enabled=?,revision=?,updated_at=? WHERE id=?""",
                   (item.get("logical_source_id"), item["question"], item["sql"],
                    json.dumps(item["referenced_tables"], ensure_ascii=False), item.get("notes"),
                    item.get("origin_run_id"), item.get("origin_frame_id"), int(item["verified_by_user"]),
                    int(item["enabled"]), revision, now, example_id))
        _bump_revision(db, kind, owner)
        return _overlay_row(db.execute("SELECT * FROM knowledge_examples WHERE id=?", (example_id,)).fetchone(), example=True)


def delete_example(root, kind, owner, example_id, revision=None):
    _overlay_scope(kind, owner)
    with database(root, write=True) as db:
        row = db.execute("SELECT revision FROM knowledge_examples WHERE id=? AND scope=? AND scope_id=?",
                         (example_id, kind, owner)).fetchone()
        if not row:
            return False
        if revision is not None:
            if not isinstance(revision, int) or isinstance(revision, bool):
                raise ValueError("invalid revision")
            if int(row[0]) != revision:
                raise RevisionConflict(revision, int(row[0]))
        db.execute("DELETE FROM knowledge_examples WHERE id=?", (example_id,))
        _bump_revision(db, kind, owner)
        return True


def library(root, kind, owner):
    from scope_admin import read_sources
    file = Path(root) / "bridge.json"
    state = json.loads(file.read_text("utf8")) if file.exists() else {}
    result = dict(sources=read_sources(root, state, kind, owner)["sources"],
                  documents=list_documents(root, kind, owner), rules=list_rules(root, kind, owner),
                  synonyms=list_synonyms(root, kind, owner), examples=list_examples(root, kind, owner))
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
    _owner(kind, owner)
    with database(root, write=True) as db:
        ids = [r[0] for r in db.execute("SELECT id FROM document_containers WHERE owner_kind=? AND owner_id=?",
                                        (kind, owner))]
        item_ids = [r[0] for r in db.execute("SELECT id FROM knowledge_items WHERE owner_kind=? AND owner_id=? AND kind IN ('rule','description')",
                                             (kind, owner))]
        overlay_tables = [table for table in ("knowledge_synonyms", "knowledge_examples")
                          if _overlay_table_exists(db, table)]
        overlay_counts = {table: int(db.execute(f"SELECT COUNT(*) FROM {table} WHERE scope=? AND scope_id=?",
                                                (kind, owner)).fetchone()[0]) for table in overlay_tables}
        if item_ids:
            db.executemany("DELETE FROM knowledge_projections WHERE item_id=?", ((x,) for x in item_ids))
        db.execute("DELETE FROM document_containers WHERE owner_kind=? AND owner_id=?", (kind, owner))
        db.execute("DELETE FROM knowledge_items WHERE owner_kind=? AND owner_id=?", (kind, owner))
        db.execute("DELETE FROM knowledge_preview_commits WHERE owner_kind=? AND owner_id=?", (kind, owner))
        for table in overlay_tables:
            db.execute(f"DELETE FROM {table} WHERE scope=? AND scope_id=?", (kind, owner))
        for _ in item_ids:
            _bump_revision(db, kind, owner)
        for count in overlay_counts.values():
            for _ in range(count):
                _bump_revision(db, kind, owner)
        return ids
