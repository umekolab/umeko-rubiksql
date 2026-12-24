"""Isolated document metadata, trigram full text and persistent HNSW search.

Access is supplied by the trusted service on every read. Entity owners are
ranking hints; only explicit row links select documents by a database row.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
import unicodedata
import uuid
from collections.abc import Callable, Iterable, Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass, is_dataclass
from itertools import islice
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .metadata import owner_display_label, period_matches
from .citations import chunk_page_range, mapped_page_spans


@dataclass(frozen=True)
class DocumentAccess:
    tables: Mapping[str, Iterable[str]]
    collections: Mapping[str, Iterable[str]]


Access = DocumentAccess


def _mapping(value: Any) -> dict:
    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value):
        return asdict(value)
    return dict(vars(value))


def _key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _entity(value: Any) -> tuple[str, str]:
    value = _mapping(value)
    return str(value.get("table", value.get("table_name", ""))), _key(value.get("row_key"))


EMBEDDING_PROFILE_FIELDS = frozenset({'version', 'embedding_model_id', 'model', 'base_url', 'dimension',
                                      'document_prefix', 'query_prefix', 'config_revision'})


def valid_embedding_profile(value: Any) -> bool:
    """Only explicit public single-model configuration can authorize reuse."""
    if not isinstance(value, Mapping) or set(value) != EMBEDDING_PROFILE_FIELDS or type(value.get('version')) is not int or value['version'] != 1:
        return False
    for field in ('embedding_model_id', 'model', 'base_url', 'config_revision'):
        if not isinstance(value.get(field), str) or not value[field]:
            return False
    if any(not isinstance(value.get(field), str) for field in ('document_prefix', 'query_prefix')):
        return False
    dimension = value.get('dimension')
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        return False
    try:
        url = urlsplit(value['base_url'])
        return bool(url.scheme in ('http', 'https') and url.hostname and not
                    (url.username or url.password or url.query or url.fragment))
    except ValueError:
        return False


def same_embedding_profile(left: Any, right: Any) -> bool:
    return valid_embedding_profile(left) and valid_embedding_profile(right) and dict(left) == dict(right)


def valid_embedding_config_revision(value: Any) -> bool:
    """A non-secret saved-config identity can authorize an unchanged-file skip."""
    fields = {'version', 'embedding_model_id', 'config_revision', 'document_prefix', 'query_prefix',
              'fallback_enabled', 'fallbacks'}
    if not isinstance(value, Mapping) or set(value) != fields or type(value.get('version')) is not int or value['version'] != 1:
        return False
    if any(not isinstance(value.get(field), str) or not value[field] for field in ('embedding_model_id', 'config_revision')):
        return False
    if any(not isinstance(value.get(field), str) for field in ('document_prefix', 'query_prefix')):
        return False
    if not isinstance(value.get('fallback_enabled'), bool) or not isinstance(value.get('fallbacks'), list):
        return False
    return all(isinstance(item, Mapping) and set(item) == {'embedding_model_id', 'config_revision'} and
               all(isinstance(item.get(field), str) and item[field] for field in item) for item in value['fallbacks'])


def same_index_metadata(previous: Mapping, current: Mapping) -> bool:
    """Legacy direct-store callers keep their old skip contract when unversioned."""
    if 'index_revision' in current and previous.get('index_revision') != current['index_revision']:
        return False
    if 'embedding_config_revision' in current:
        config = current['embedding_config_revision']
        if not valid_embedding_config_revision(config) or previous.get('embedding_config_revision') != config:
            return False
    elif 'embedding_profile' in current:
        if not same_embedding_profile(previous.get('embedding_profile'), current['embedding_profile']):
            return False
    return True


def lexical_query(query: str) -> str:
    """Reuse the experiment's general ASCII-term / Chinese-trigram OR query."""
    folded = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", query).casefold()).strip()
    terms = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_\-]{2,}", folded)
    for run in re.findall(r"[\u3400-\u9fff]{3,}", folded):
        terms.extend(run[index:index + 3] for index in range(len(run) - 2))
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in dict.fromkeys(terms))


class DocumentStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.root / "documents.sqlite3"), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        # Store-owned locks are deliberately independent from the service lock.
        # Imports, replacement and deletion all use the same keyed lock so a
        # caller cannot accidentally interleave a collection mutation.
        self._mutation_locks: dict[tuple[str, str], threading.RLock] = {}
        self._mutation_locks_guard = threading.Lock()
        # DocumentService attaches its RLock here after construction.  Direct
        # store users can leave it unset.  Mutation code always acquires the
        # keyed lock first and this shared lock second.
        self.service_lock = None
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS document_containers (
                id TEXT PRIMARY KEY,
                generation INTEGER NOT NULL DEFAULT 1,
                revision INTEGER NOT NULL DEFAULT 1,
                state TEXT NOT NULL DEFAULT 'active',
                created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
                updated_at REAL NOT NULL DEFAULT (strftime('%s','now'))
            );
            CREATE TABLE IF NOT EXISTS collections (
                id TEXT PRIMARY KEY, source_id TEXT NOT NULL, name TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}');
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY, source_id TEXT NOT NULL,
                collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
                path TEXT NOT NULL, content_hash TEXT NOT NULL, mtime REAL,
                owners TEXT NOT NULL, row_links TEXT NOT NULL,
                title TEXT, metadata TEXT NOT NULL DEFAULT '{}');
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                path TEXT NOT NULL, page_number INTEGER, section TEXT, text TEXT NOT NULL,
                char_start INTEGER NOT NULL, char_end INTEGER NOT NULL, kind TEXT NOT NULL,
                table_context TEXT);
            CREATE INDEX IF NOT EXISTS document_collection ON documents(source_id,collection_id);
            CREATE INDEX IF NOT EXISTS chunk_document ON chunks(document_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                text, content='chunks', content_rowid='rowid', tokenize='trigram');
            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid,text) VALUES(new.rowid,new.text); END;
            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts,rowid,text) VALUES('delete',old.rowid,old.text); END;
        """)
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(documents)")}
        if "title" not in columns:
            self.db.execute("ALTER TABLE documents ADD COLUMN title TEXT")
        if "metadata" not in columns:
            self.db.execute("ALTER TABLE documents ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}'")
        if "table_context" not in {row[1] for row in self.db.execute("PRAGMA table_info(chunks)")}:
            self.db.execute("ALTER TABLE chunks ADD COLUMN table_context TEXT")
        if "imported_at" not in columns:
            self.db.execute("ALTER TABLE documents ADD COLUMN imported_at REAL")
        collection_columns = {row[1] for row in self.db.execute("PRAGMA table_info(collections)")}
        for field, kind, default in (("container_id", "TEXT", "NULL"),
                                     ("logical_source_id", "TEXT", "NULL"),
                                     ("revision", "INTEGER", "1"),
                                     ("state", "TEXT", "'active'")):
            if field not in collection_columns:
                self.db.execute(f"ALTER TABLE collections ADD COLUMN {field} {kind} DEFAULT {default}")
        document_columns = {row[1] for row in self.db.execute("PRAGMA table_info(documents)")}
        for field, kind, default in (("revision", "INTEGER", "1"), ("state", "TEXT", "'ready'")):
            if field not in document_columns:
                self.db.execute(f"ALTER TABLE documents ADD COLUMN {field} {kind} DEFAULT {default}")
        container_columns = {row[1] for row in self.db.execute("PRAGMA table_info(document_containers)")}
        for field, kind, default in (("revision", "INTEGER", "1"),
                                     ("created_at", "REAL", "(strftime('%s','now'))"),
                                     ("updated_at", "REAL", "(strftime('%s','now'))")):
            if field not in container_columns:
                self.db.execute(f"ALTER TABLE document_containers ADD COLUMN {field} {kind} NOT NULL DEFAULT {default}")
        chunk_columns = {row[1] for row in self.db.execute("PRAGMA table_info(chunks)")}
        for field, kind in (("page_start", "INTEGER"), ("page_end", "INTEGER"), ("page_range_reason", "TEXT")):
            if field not in chunk_columns:
                self.db.execute(f"ALTER TABLE chunks ADD COLUMN {field} {kind}")
        self.db.commit()
        self._vectors = None
        self.db.execute('''CREATE TABLE IF NOT EXISTS metadata_detection_jobs (
            document_id TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
            version INTEGER NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'pending', next_attempt REAL NOT NULL DEFAULT 0,
            error TEXT)''')
        self.db.commit()

    _CONTAINER_RE = re.compile(r"^dc_[0-9a-f]{12,32}$")

    @classmethod
    def validate_container_id(cls, container_id: str) -> str:
        if not isinstance(container_id, str) or not cls._CONTAINER_RE.fullmatch(container_id):
            raise ValueError("invalid document container id")
        return container_id

    def _mutation_lock(self, container_id: str, collection_id: str) -> threading.RLock:
        key = (str(container_id), str(collection_id))
        with self._mutation_locks_guard:
            return self._mutation_locks.setdefault(key, threading.RLock())

    def attach_lock(self, lock) -> None:
        """Attach the service-wide lock used by query and mutation callers."""
        self.service_lock = lock

    def ensure_container(self, container_id: str, *, generation: int = 1,
                         state: str = "active") -> dict:
        """Create or return a durable scope container.

        The database row is the source of truth for generation and deletion
        state.  Existing rows are never reset by a retrying ensure call.
        """
        self.validate_container_id(container_id)
        if state not in {"active", "deleting"}:
            raise ValueError("invalid container state")
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO document_containers(id,generation,revision,state) VALUES(?,?,?,?)",
                (container_id, int(generation), 1, state))
        return self.get_container(container_id)

    def get_container(self, container_id: str) -> dict:
        self.validate_container_id(container_id)
        row = self.db.execute("SELECT * FROM document_containers WHERE id=?", (container_id,)).fetchone()
        if row is None:
            raise KeyError(container_id)
        return dict(row)

    def container_snapshot(self, container_id: str) -> tuple[int, int, str]:
        row = self.get_container(container_id)
        return int(row["generation"]), int(row["revision"]), str(row["state"])

    def bump_container_revision(self, container_id: str, *, generation: bool = False,
                                state: str | None = None) -> dict:
        self.validate_container_id(container_id)
        changes = ["revision=revision+1", "updated_at=strftime('%s','now')"]
        params: list[Any] = []
        if generation:
            changes.append("generation=generation+1")
        if state is not None:
            if state not in {"active", "deleting"}:
                raise ValueError("invalid container state")
            changes.append("state=?")
            params.append(state)
        params.append(container_id)
        with self.db:
            result = self.db.execute(f"UPDATE document_containers SET {','.join(changes)} WHERE id=?", params)
            if result.rowcount != 1:
                raise KeyError(container_id)
        return self.get_container(container_id)

    def mark_container_deleting(self, container_id: str) -> dict:
        """Make a container unavailable before destructive cleanup starts."""
        return self.bump_container_revision(container_id, generation=True, state="deleting")

    def create_container_collection(self, container_id: str, *, logical_source_id: str | None = None,
                                    name: str | None = None, collection_id: str | None = None,
                                    use_model_metadata: bool = False) -> dict:
        self.ensure_container(container_id)
        collection_id = collection_id or uuid.uuid4().hex
        name = name or (logical_source_id or "general")
        metadata = {"kind": "files", "container_id": container_id,
                    "logical_source_id": logical_source_id,
                    "use_model_metadata": bool(use_model_metadata)}
        with self.db:
            self.db.execute("INSERT INTO collections(id,source_id,name,metadata,container_id,logical_source_id,revision,state) VALUES(?,?,?,?,?,?,?,?)",
                            (collection_id, container_id, name, _key(metadata), container_id,
                             logical_source_id, 1, "active"))
        return self.get_collection(container_id, collection_id)

    def list_container_collections(self, container_id: str, *, active_only: bool = True) -> list[dict]:
        self.validate_container_id(container_id)
        sql = "SELECT * FROM collections WHERE container_id=?"
        params: list[Any] = [container_id]
        if active_only:
            sql += " AND COALESCE(state,'active')='active'"
        return [self.get_collection(container_id, row["id"]) for row in self.db.execute(sql, params)]

    def _check_container_active(self, container_id: str, expected_generation: int | None) -> None:
        if not self._CONTAINER_RE.fullmatch(str(container_id)):
            return
        row = self.db.execute("SELECT generation,state FROM document_containers WHERE id=?", (container_id,)).fetchone()
        if row is None or row["state"] != "active" or (expected_generation is not None and int(row["generation"]) != int(expected_generation)):
            raise RuntimeError("document container changed or is deleting")

    def close(self):
        self.db.close()

    def _vector_collection(self):
        if self._vectors is None:
            import chromadb
            self._chroma = chromadb.PersistentClient(path=str(self.root / "chroma"))
            self._vectors = self._chroma.get_or_create_collection(
                "document_chunks", metadata={"hnsw:space": "cosine"}, embedding_function=None)
        return self._vectors

    def create_collection(self, source_id: str, name: str, collection_id: str | None = None,
                          metadata: Mapping | None = None, kind: str = "files") -> dict:
        collection_id = collection_id or uuid.uuid4().hex
        metadata = {"kind": kind, **dict(metadata or {})}
        self.db.execute("INSERT INTO collections(id,source_id,name,metadata,container_id,logical_source_id,revision,state) VALUES(?,?,?,?,?,?,?,?)",
                        (collection_id, source_id, name, _key(metadata),
                         metadata.get("container_id"), metadata.get("logical_source_id"), 1, "active"))
        self.db.commit()
        return self.get_collection(source_id, collection_id)

    def get_collection(self, source_id: str, collection_id: str, *, access=None) -> dict:
        """Administrative lookup for trusted ingestion jobs, not a read endpoint."""
        row = self.db.execute("SELECT * FROM collections WHERE source_id=? AND id=?", (source_id, collection_id)).fetchone()
        if row is None:
            raise KeyError(collection_id)
        result = dict(row)
        result["metadata"] = json.loads(result["metadata"])
        result["collection_id"] = result["id"]
        if result['metadata'].get('kind') == 'files':
            from .redetection import progress
            result['metadata_detection'] = progress(self, collection_id, access)
        return result

    def update_collection(self, source_id: str, collection_id: str, *, name=None, metadata=None):
        current = self.get_collection(source_id, collection_id)
        self.db.execute("UPDATE collections SET name=?,metadata=? WHERE source_id=? AND id=?",
                        (name if name is not None else current["name"], _key(metadata if metadata is not None else current["metadata"]), source_id, collection_id))
        self.db.commit()
        return self.get_collection(source_id, collection_id)

    @staticmethod
    def _scope(access: DocumentAccess | Mapping, kind: str, source_id: str) -> set[str]:
        if access is None:
            raise PermissionError("Document access is required")
        scope = access.get(kind, {}) if isinstance(access, Mapping) else getattr(access, kind)
        return set(scope.get(source_id, ()))

    @classmethod
    def _table_allowed(cls, access, source_id, table):
        scope = cls._scope(access, "tables", source_id)
        return table in scope or "*" in scope

    def list_collections(self, source_id: str, access: DocumentAccess) -> list[dict]:
        scope = self._scope(access, "collections", source_id)
        result = []
        for row in self.db.execute("SELECT * FROM collections WHERE source_id=? AND COALESCE(state,'active')='active' ORDER BY name,id", (source_id,)):
            item = self.get_collection(source_id, row["id"], access=access)
            table = item["metadata"].get("table")
            if item["metadata"].get("kind") == "column":
                if not table or not self._table_allowed(access, source_id, table):
                    continue
            elif row["id"] not in scope and "*" not in scope:
                continue
            result.append(item)
        return result

    def _delete_vectors(self, ids):
        id_list = list(ids)
        if not id_list or (self._vectors is None and not (self.root / "chroma").exists()):
            return
        vectors = self._vector_collection()
        batch_size = self._chroma.get_max_batch_size()
        for start in range(0, len(id_list), batch_size):
            vectors.delete(ids=id_list[start:start + batch_size])

    def delete_collection(self, source_id: str, collection_id: str):
        mutation = self._mutation_lock(source_id, collection_id)
        with mutation:
            with self.service_lock or nullcontext():
                ids = [r[0] for r in self.db.execute("SELECT c.id FROM chunks c JOIN documents d ON d.id=c.document_id WHERE d.source_id=? AND d.collection_id=?", (source_id, collection_id))]
                self._delete_vectors(ids)
                with self.db:
                    self.db.execute("DELETE FROM collections WHERE source_id=? AND id=?", (source_id, collection_id))
                if self._CONTAINER_RE.fullmatch(str(source_id)):
                    self.bump_container_revision(source_id)

    def delete_document(self, container_id: str, collection_id: str, document_id: str,
                        *, expected_generation: int | None = None, batch_size: int = 10) -> None:
        """Atomically remove one document after ownership verification."""
        self.validate_container_id(container_id)
        mutation = self._mutation_lock(container_id, collection_id)
        with mutation:
            with self.service_lock or nullcontext():
                self._check_container_active(container_id, expected_generation)
                row = self.db.execute(
                    "SELECT id FROM documents WHERE id=? AND source_id=? AND collection_id=?",
                    (document_id, container_id, collection_id)).fetchone()
                if row is None:
                    raise KeyError(document_id)
                with self.db:
                    self.db.execute("UPDATE documents SET state='deleting',metadata=json_set(metadata,'$._indexing',1) WHERE id=?", (document_id,))
                self._delete_document_batches(document_id, max(1, int(batch_size)))
                with self.db:
                    self.db.execute("UPDATE collections SET revision=COALESCE(revision,1)+1 WHERE id=? AND container_id=?",
                                    (collection_id, container_id))
                self.bump_container_revision(container_id)

    def list_container_documents(self, container_id: str, *, collection_id: str | None = None,
                                 active_only: bool = True) -> list[dict]:
        self.validate_container_id(container_id)
        sql = "SELECT d.*,c.logical_source_id AS collection_logical_source_id,c.revision AS collection_revision FROM documents d JOIN collections c ON c.id=d.collection_id WHERE d.source_id=?"
        params: list[Any] = [container_id]
        if collection_id is not None:
            sql += " AND d.collection_id=?"
            params.append(collection_id)
        if active_only:
            sql += " AND COALESCE(d.state,'ready')='ready' AND json_extract(d.metadata,'$._indexing') IS NULL AND COALESCE(c.state,'active')='active'"
        sql += " ORDER BY d.imported_at,d.id"
        output = []
        for row in self.db.execute(sql, params):
            item = dict(row)
            metadata = json.loads(item.get("metadata") or "{}")
            item["display_name"] = metadata.get("display_name") or Path(item["path"]).name
            item["logical_source_id"] = metadata.get("logical_source_id", item.get("collection_logical_source_id"))
            item["format"] = Path(item["path"]).suffix.lower().lstrip(".")
            item["document_id"] = item["id"]
            item["revision"] = int(item.get("revision") or 1)
            item["warnings"] = metadata.get("parse_warnings", [])
            item["chunk_count"] = self.db.execute("SELECT COUNT(*) FROM chunks WHERE document_id=?", (item["id"],)).fetchone()[0]
            ranges = self.db.execute("SELECT page_start,page_end FROM chunks WHERE document_id=?", (item["id"],)).fetchall()
            pages = {p for start, end in ranges if start and end for p in range(start, end + 1)}
            item["page_count"] = len(pages) if pages else None
            item.pop("metadata", None)
            output.append(item)
        return output

    def delete_container(self, container_id: str, *, batch_size: int = 10) -> None:
        """Mark then purge a scope container and its persisted vectors."""
        self.validate_container_id(container_id)
        # Admission is invalidated under the service lock, then that lock is
        # released before waiting on per-collection locks.  New imports now
        # fail their generation/state check instead of joining the purge.
        with self.service_lock or nullcontext():
            self.mark_container_deleting(container_id)
            collections = [row["id"] for row in self.db.execute(
                "SELECT id FROM collections WHERE container_id=? OR source_id=? ORDER BY id", (container_id, container_id))]
        locks = [self._mutation_lock(container_id, cid) for cid in collections]
        # Locks are acquired in collection-id order to avoid deadlocks with a
        # concurrent single-document operation.
        for lock in locks:
            lock.acquire()
        try:
            with self.service_lock or nullcontext():
                docs = [row[0] for row in self.db.execute("SELECT id FROM documents WHERE source_id=?", (container_id,))]
                for document_id in docs:
                    self._delete_document_batches(document_id, max(1, int(batch_size)))
                self._delete_vectors_for_source(container_id)
                with self.db:
                    self.db.execute("DELETE FROM collections WHERE container_id=? OR source_id=?", (container_id, container_id))
                    self.db.execute("DELETE FROM document_containers WHERE id=?", (container_id,))
                dictionary = self.root / f"dictionary-{container_id}.json"
                try:
                    dictionary.unlink()
                except FileNotFoundError:
                    pass
        finally:
            for lock in reversed(locks):
                lock.release()

    def _delete_vectors_for_source(self, source_id: str) -> None:
        if self._vectors is None and not (self.root / "chroma").exists():
            return
        rows = self._vector_collection().get(where={"source_id": source_id}, include=[])
        ids = rows.get("ids", []) if rows else []
        if ids:
            self._delete_vectors(ids)

    def sync_documents(self, source_id: str, collection_id: str, documents: Iterable,
                       embed_many: Callable | None = None, *, replace_missing: bool = True,
                       batch_size: int = 10, lock=None, legacy_embedding_profile=None, reuse_stats=None,
                       on_document_error: Callable | None = None, preserve_document_ids=None,
                       expected_generation: int | None = None) -> dict:
        """Serialize one complete collection mutation.

        The per-collection lock spans consumption of the input iterator as
        well as staging, publication and missing-document deletion.  This is
        important for append calls because the old implementation only held a
        caller lock around individual SQL batches.
        """
        mutation = self._mutation_lock(source_id, collection_id)
        with mutation:
            self._check_container_active(source_id, expected_generation)
            result = self._sync_documents_unlocked(
                source_id, collection_id, documents, embed_many,
                replace_missing=replace_missing, batch_size=batch_size,
                lock=lock or self.service_lock,
                legacy_embedding_profile=legacy_embedding_profile, reuse_stats=reuse_stats,
                on_document_error=on_document_error, preserve_document_ids=preserve_document_ids,
                expected_generation=expected_generation)
            return result

    def _advance_revision(self, source_id, collection_id):
        # Part of the same transaction as the published document and chunks.
        if self._CONTAINER_RE.fullmatch(source_id):
            self.db.execute("UPDATE collections SET revision=revision+1 WHERE id=? AND source_id=?",
                            (collection_id, source_id))
            self.db.execute("UPDATE document_containers SET revision=revision+1,updated_at=? WHERE id=?",
                            (time.time(), source_id))

    def _sync_documents_unlocked(self, source_id: str, collection_id: str, documents: Iterable,
                       embed_many: Callable | None = None, *, replace_missing: bool = True,
                       batch_size: int = 10, lock=None, legacy_embedding_profile=None, reuse_stats=None,
                       on_document_error: Callable | None = None, preserve_document_ids=None,
                       expected_generation: int | None = None) -> dict:
        """Consume documents once; publish each complete document after bounded writes.

        A failed document leaves its old version visible. With an explicit
        per-document error callback, later files continue; failed input identities
        remain present for missing-file deletion. Deletion happens only after
        the complete input iterator succeeds. Staged document
        IDs are absent from the vector query's permitted-ID prefilter.
        """
        guard = lock or nullcontext()
        batch_size = max(1, int(batch_size))
        with guard:
            if not self.db.execute("SELECT 1 FROM collections WHERE source_id=? AND id=?", (source_id, collection_id)).fetchone():
                raise KeyError(collection_id)
            # A process can be killed between durable batches or during publish.
            # Recover only this collection's hidden rows, using their chunk IDs
            # even when a partial publish changed vector metadata already.
            while orphan := self.db.execute(
                    "SELECT id FROM documents WHERE source_id=? AND collection_id=? AND json_extract(metadata,'$._indexing') IS NOT NULL LIMIT 1",
                    (source_id, collection_id)).fetchone():
                self._delete_document_batches(orphan[0], batch_size)
            old = {r['id']: dict(r) for r in self.db.execute(
                "SELECT * FROM documents WHERE source_id=? AND collection_id=? AND json_extract(metadata,'$._indexing') IS NULL",
                (source_id, collection_id))}
        seen, changed, unchanged = set(), 0, 0
        for raw in documents:
            doc = _mapping(raw)
            doc_id = str(doc.get('document_id', doc.get('id')) or uuid.uuid4().hex)
            if doc_id in seen:
                raise ValueError('Duplicate document id')
            seen.add(doc_id)
            try:
                was_changed = self._sync_document(source_id, collection_id, doc_id, doc, old.get(doc_id),
                    embed_many, batch_size, guard, legacy_embedding_profile, reuse_stats,
                    expected_generation=expected_generation)
            except Exception as exc:
                if on_document_error is None:
                    raise
                on_document_error(doc, exc)
                continue
            changed += was_changed
            unchanged += 1 - was_changed
            del doc, raw
        seen.update(set(old).intersection(preserve_document_ids or ()))
        removed = set(old) - seen if replace_missing else set()
        for doc_id in removed:
            with guard:
                with self.db:
                    self.db.execute("UPDATE documents SET metadata=json_set(metadata,'$._indexing',1) WHERE id=?", (doc_id,))
                self._delete_document_batches(doc_id, batch_size)
        return {'changed': changed, 'unchanged': unchanged, 'deleted': len(removed), 'document_ids': list(seen)}

    def _insert_document(self, doc_id, source_id, collection_id, path, digest, mtime, owners, links, title, metadata, imported_at=None, revision=1, state='ready'):
        self.db.execute("INSERT INTO documents(id,source_id,collection_id,path,content_hash,mtime,owners,row_links,title,metadata,imported_at,revision,state) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (doc_id, source_id, collection_id, path, digest, mtime, _key(owners), _key(links), title, _key(metadata),
                         time.time() if imported_at is None else imported_at, int(revision or 1), state))

    def _delete_document_batches(self, doc_id, batch_size):
        """Caller holds its store lock; never retain all chunk/vector IDs."""
        while True:
            ids = [row[0] for row in self.db.execute('SELECT id FROM chunks WHERE document_id=? LIMIT ?', (doc_id, batch_size))]
            if not ids:
                break
            self._delete_vectors(ids)
            with self.db:
                self.db.executemany('DELETE FROM chunks WHERE id=?', ((identity,) for identity in ids))
        with self.db:
            self.db.execute('DELETE FROM documents WHERE id=?', (doc_id,))

    def _sync_document(self, source_id, collection_id, doc_id, doc, previous, embed_many, batch_size, guard,
                       legacy_embedding_profile=None, reuse_stats=None, *, expected_generation=None):
        move_from = doc.get("move_from")
        if move_from:
            with guard:
                prior = self.db.execute("SELECT * FROM documents WHERE id=? AND source_id=? AND collection_id=?",
                                        (doc_id, source_id, move_from)).fetchone()
                if not prior:
                    raise KeyError(doc_id)
                previous = dict(prior)
        previous = previous or {}
        path, digest = str(doc['path']), str(doc['content_hash'])
        owners, links = doc.get('owners', []), doc.get('row_links', [])
        title = doc.get('title', previous.get('title'))
        metadata = dict(doc.get('metadata', json.loads(previous.get('metadata', '{}'))))
        metadata.pop('_indexing', None)
        previous_metadata = json.loads(previous.get('metadata', '{}'))
        old_profile = previous_metadata.get('embedding_profile')
        if old_profile is None:
            old_profile = legacy_embedding_profile
        reuse_previous = bool(previous and same_embedding_profile(old_profile, metadata.get('embedding_profile')))
        with guard:
            existing = self.db.execute('SELECT source_id,collection_id FROM documents WHERE id=?', (doc_id,)).fetchone()
            if existing and tuple(existing) != (source_id, move_from or collection_id):
                raise ValueError('Document id belongs to another source or collection')
            self._check_container_active(source_id, expected_generation)
            if previous and not move_from and previous['content_hash'] == digest and same_index_metadata(previous_metadata, metadata):
                with self.db:
                    self.db.execute('UPDATE documents SET path=?,mtime=?,owners=?,row_links=?,title=?,metadata=?,imported_at=?,revision=COALESCE(revision,1)+1 WHERE id=?',
                        (path, doc.get('mtime'), _key(owners), _key(links), title, _key(metadata), time.time(), doc_id))
                    self._advance_revision(source_id, collection_id)
                    if previous['path'] != path:
                        self.db.execute('UPDATE chunks SET path=? WHERE document_id=?', (path, doc_id))
                return 0
            if previous and 'chunks' not in doc:
                raise ValueError('Index or embedding configuration changed; original chunks are required')
            stage_id = uuid.uuid4().hex
            with self.db:
                self._insert_document(stage_id, source_id, collection_id, path, digest, doc.get('mtime'), owners, links, title,
                                      {**metadata, '_indexing': True}, state='indexing')
        supplied = iter(doc['vectors']) if doc.get('vectors') is not None else None
        chunks = iter(doc.get('chunks', ()))
        has_vectors = False
        published = False
        staged_vector_ids: set[str] = set()
        try:
            while True:
                batch = [_mapping(value) for value in islice(chunks, batch_size)]
                if not batch:
                    break
                texts = [chunk['text'] for chunk in batch]
                vectors = list(islice(supplied, len(batch))) if supplied is not None else [chunk.get('embedding') for chunk in batch]
                if supplied is None:
                    reused = 0
                    if reuse_previous:
                        with guard:
                            candidates = {}
                            for position, text in enumerate(texts):
                                if vectors[position] is not None:
                                    continue
                                found = self.db.execute('SELECT id FROM chunks WHERE document_id=? AND text=? COLLATE BINARY ORDER BY rowid LIMIT 1',
                                                        (doc_id, text)).fetchone()
                                if found:
                                    candidates[position] = found[0]
                            if candidates:
                                saved = self._vector_collection().get(ids=list(dict.fromkeys(candidates.values())), include=['embeddings'])
                                values = saved.get('embeddings')
                                cached = dict(zip(saved['ids'], values)) if values is not None else {}
                                for position, identity in candidates.items():
                                    vector = cached.get(identity)
                                    if vector is not None and len(vector) == metadata['embedding_profile']['dimension']:
                                        vectors[position] = list(vector)
                                        reused += 1
                    missing = [position for position, vector in enumerate(vectors) if vector is None]
                    if missing and embed_many is not None:
                        generated = list(embed_many([texts[position] for position in missing]))
                        if len(generated) != len(missing):
                            raise ValueError('One vector is required per chunk')
                        for position, vector in zip(missing, generated):
                            vectors[position] = vector
                        del generated, vector
                    elif missing:
                        if len(missing) != len(vectors):
                            raise ValueError('One vector is required per chunk')
                        vectors = None
                    if reuse_stats is not None:
                        reuse_stats['reused_chunks'] = reuse_stats.get('reused_chunks', 0) + reused
                        reuse_stats['embedded_chunks'] = reuse_stats.get('embedded_chunks', 0) + (len(missing) if embed_many else 0)
                    # No cached result array survives the current batch.
                    if reuse_previous:
                        candidates = saved = values = cached = None
                        vector = None
                if vectors is not None and len(vectors) != len(batch):
                    raise ValueError('One vector is required per chunk')
                ids = [uuid.uuid4().hex for _ in batch]
                with guard:
                    self._check_container_active(source_id, expected_generation)
                    with self.db:
                        for identity, chunk in zip(ids, batch):
                            location = chunk_page_range(chunk)
                            # A legacy page_number proves a start, not an end.
                            # Native parser chunks now supply explicit bounds.
                            if (location['page_start'] is not None and location['page_end'] is None
                                    and Path(path).suffix.lower() not in {'.pdf', '.xlsx'}):
                                location = chunk_page_range({'page_start': location['page_start'], 'page_end': location['page_start']})
                            elif location['page_range_reason'] == 'legacy_start_page_only':
                                # Leave one pending repair for supplied legacy
                                # PDF/XLSX chunks. The first read can use their
                                # original path before durably retaining a start.
                                location = {**location, 'page_start': None, 'page_range_reason': None}
                            self.db.execute('INSERT INTO chunks(id,document_id,path,page_number,section,text,char_start,char_end,kind,table_context,page_start,page_end,page_range_reason) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                                (identity, stage_id, str(chunk.get('path', path)), location['page_number'], chunk.get('section'), chunk['text'],
                                 chunk.get('char_start', 0), chunk.get('char_end', len(chunk['text'])), chunk.get('kind', 'text'),
                                 _key(chunk['table_context']) if chunk.get('table_context') is not None else None,
                                 location['page_start'], location['page_end'], location['page_range_reason']))
                    if vectors is not None:
                        self._check_container_active(source_id, expected_generation)
                        staged_vector_ids.update(ids)
                        self._vector_collection().upsert(ids=ids, documents=texts, embeddings=vectors,
                            metadatas=[{'document_id': stage_id, 'source_id': source_id, 'collection_id': '__staging__:' + stage_id} for _ in ids])
                        has_vectors = True
                del batch, texts, vectors, ids
            if supplied is not None and next(supplied, None) is not None:
                raise ValueError('One vector is required per chunk')
            with guard:
                self._check_container_active(source_id, expected_generation)
                # Queries use this same lock. Publish vector metadata and SQL
                # identities together before releasing it; old vectors stay
                # intact until all new batches and metadata updates succeed.
                if has_vectors:
                    cursor = self.db.execute('SELECT id FROM chunks WHERE document_id=?', (stage_id,))
                    while rows := cursor.fetchmany(batch_size):
                        self._vector_collection().update(ids=[row[0] for row in rows],
                            metadatas=[{'document_id': doc_id, 'source_id': source_id, 'collection_id': collection_id} for _ in rows])
                old_stage = uuid.uuid4().hex if previous else None
                self._check_container_active(source_id, expected_generation)
                with self.db:
                    self._advance_revision(source_id, collection_id)
                    if move_from:
                        self.db.execute("UPDATE collections SET revision=revision+1 WHERE id=?", (move_from,))
                    if previous:
                        self._insert_document(old_stage, source_id, collection_id, previous['path'], previous['content_hash'], previous['mtime'],
                            json.loads(previous['owners']), json.loads(previous['row_links']), previous['title'],
                            {**json.loads(previous['metadata']), '_indexing': True}, previous.get('imported_at'))
                        self.db.execute('UPDATE chunks SET document_id=? WHERE document_id=?', (old_stage, doc_id))
                        self.db.execute('DELETE FROM documents WHERE id=?', (doc_id,))
                    self._insert_document(doc_id, source_id, collection_id, path, digest, doc.get('mtime'), owners, links, title, metadata,
                                          revision=int(previous.get('revision') or 1) + 1 if previous else 1)
                    self.db.execute('UPDATE chunks SET document_id=? WHERE document_id=?', (doc_id, stage_id))
                    self.db.execute('DELETE FROM documents WHERE id=?', (stage_id,))
                published = True
                if old_stage:
                    self._delete_document_batches(old_stage, batch_size)
            return 1
        except BaseException:
            with guard:
                # Delete the tracked Chroma IDs directly.  SQLite chunk rows
                # can already have been cascaded by a container purge, so
                # relying on _delete_document_batches alone leaks vectors.
                if not published:
                    self._delete_vectors(staged_vector_ids)
                self._delete_document_batches(stage_id, batch_size)
            raise

    def iter_metadata_documents(self, source_id: str, collection_id=None, document_ids=None):
        """Trusted backfill input; read existing chunks without vectors or parsing."""
        sql, params = "SELECT * FROM documents WHERE source_id=? AND json_extract(metadata,'$._indexing') IS NULL", [source_id]
        if collection_id is not None:
            sql += " AND collection_id=?"
            params.append(collection_id)
        if document_ids is not None:
            if not document_ids:
                return
            sql += " AND id IN (" + ",".join("?" for _ in document_ids) + ")"
            params.extend(document_ids)
        for row in self.db.execute(sql + " ORDER BY path,id", params).fetchall():
            doc = dict(row)
            doc["metadata"] = json.loads(doc["metadata"])
            doc["chunks"] = [self._chunk(chunk) for chunk in self.db.execute(
                "SELECT * FROM chunks WHERE document_id=? ORDER BY char_start,rowid", (doc["id"],))]
            yield doc

    def update_document_metadata(self, source_id: str, documents: Iterable[Mapping]) -> int:
        """Administrative metadata-only update; content/chunk/vector identities stay."""
        records = [(doc.get("title"), _key(doc.get("metadata", {})), source_id,
                    doc.get("document_id", doc.get("id"))) for doc in documents]
        with self.db:
            result = self.db.executemany("UPDATE documents SET title=?,metadata=? WHERE source_id=? AND id=?", records)
        return result.rowcount

    def _metadata_view(self, source_id, doc, access):
        metadata = json.loads(doc["metadata"]) if isinstance(doc.get("metadata"), str) else dict(doc.get("metadata") or {})

        def evidence(items):
            return [dict(item) for item in (items or []) if not item.get("source_table")
                    or self._table_allowed(access, source_id, item["source_table"])]

        def evidenced(item):
            if not isinstance(item, Mapping):
                return None
            visible = evidence(item.get("evidence", []))
            if item.get("evidence") and not visible:
                return None
            return {**dict(item), "evidence": visible}

        title_evidence = evidence(metadata.get("title_evidence", []))
        title_visible = not metadata.get("title_evidence") or bool(title_evidence)
        doc["title"] = doc.get("title") if title_visible else None
        periods = [value for item in metadata.get("periods", []) if (value := evidenced(item)) is not None]
        visible = {
            "title_evidence": title_evidence,
            "title_confidence": metadata.get("title_confidence") if title_visible else None,
            "reporting_period": evidenced(metadata.get("reporting_period")),
            "document_subject": evidenced(metadata.get("document_subject")),
            "periods": periods,
            "dates": [value for item in metadata.get("dates", []) if (value := evidenced(item)) is not None],
            "period_conflict": bool(metadata.get("period_conflict")) if len(periods) == len(metadata.get("periods", [])) else False,
            "schema_version": metadata.get("schema_version"),
            "index_revision": metadata.get("index_revision"),
            "embedding_profile": metadata.get("embedding_profile"),
            "embedding_config_revision": metadata.get("embedding_config_revision"),
            "inference_scope": metadata.get("inference_scope"),
            "title_unknown_reason": metadata.get("title_unknown_reason"),
            "reporting_period_unknown_reason": metadata.get("reporting_period_unknown_reason"),
            "document_subject_unknown_reason": metadata.get("document_subject_unknown_reason"),
            "metadata_method": metadata.get("metadata_method"),
            "display_name": metadata.get("display_name"),
            "logical_source_id": metadata.get("logical_source_id"),
            "document_revision": metadata.get("document_revision", doc.get("revision", 1)),
            "use_model_metadata": metadata.get("use_model_metadata"),
            "metadata_format_version": metadata.get("metadata_format_version"),
            "parse_warnings": metadata.get("parse_warnings", []),
            "warning_count": metadata.get("warning_count", len(metadata.get("parse_warnings", []))),
        }
        doc["metadata"] = visible
        doc.update(visible)
        doc["period"] = visible["reporting_period"]
        doc["display_title"] = doc.get("title") or visible.get("display_name") or Path(doc["path"]).name or doc["path"]
        doc["possible_owners"] = []
        for owner in doc["owners"]:
            first_evidence = next(iter(owner.get("evidence") or []), {})
            location = next(iter(first_evidence.get("occurrences") or []), {})
            doc["possible_owners"].append({
                "label": owner_display_label(owner), "source_id": source_id, "table": owner.get("table"),
                "key": owner.get("row_key"), "row_key": owner.get("row_key"),
                "matched_value": "; ".join(map(str, owner.get("matched_values", []))) or None,
                "matched_column": "; ".join(map(str, owner.get("source_columns", []))) or None,
                "evidence_ref": {"page_number": location.get("page", location.get("page_number")),
                                 "start": location.get("start"), "end": location.get("end"),
                                 "source_column": first_evidence.get("source_column")} if first_evidence else None,
                "matched_values": owner.get("matched_values", []), "source_columns": owner.get("source_columns", []),
                "confidence": owner.get("confidence"),
                "source": "database_match",
            })
        subject = visible['document_subject']
        if subject and subject.get('name'):
            doc['possible_owners'].append({
                'label': subject['name'], 'matched_value': subject['name'],
                'source': 'document_body', 'evidence': subject.get('evidence', []),
            })
        return doc

    def _visible(self, source_id, access, collection_id=None, entities=None):
        scope = self._scope(access, "collections", source_id)
        # Untrusted/unauthorized entities never participate in document selection.
        entity_keys = {_entity(e) for e in (entities or []) if self._table_allowed(access, source_id, _entity(e)[0])}
        rows = self.db.execute("SELECT * FROM documents WHERE source_id=? AND json_extract(metadata,'$._indexing') IS NULL ORDER BY path,id", (source_id,))
        result = []
        for row in rows:
            if collection_id is not None and row["collection_id"] != collection_id:
                continue
            collection = self.get_collection(source_id, row["collection_id"])
            metadata = collection["metadata"]
            if metadata.get("kind") == "column":
                table = metadata.get("table")
                if not table or not self._table_allowed(access, source_id, table):
                    continue
            elif row["collection_id"] not in scope and "*" not in scope:
                continue
            doc = dict(row)
            links = json.loads(doc["row_links"])
            allowed_links = [e for e in links if self._table_allowed(access, source_id, _entity(e)[0])]
            if links and not allowed_links:
                continue
            if links and entities is not None and not any(_entity(e) in entity_keys for e in allowed_links):
                continue
            doc["row_links"] = allowed_links
            doc["owners"] = [e for e in json.loads(doc["owners"]) if self._table_allowed(access, source_id, _entity(e)[0])]
            doc["document_id"] = doc["id"]
            doc["doc_id"] = doc["id"]
            doc["collection_name"] = collection["name"]
            result.append(self._metadata_view(source_id, doc, access))
        return result

    def list_documents(self, source_id: str, access: DocumentAccess, collection_id=None, entities=None):
        documents = self._visible(source_id, access, collection_id, entities)
        for document in documents:
            # List cards need the persisted page evidence too. Do not load full
            # chunk text or repair/reparse old files just to display a count.
            ranges = self.db.execute(
                'SELECT DISTINCT page_start,page_end FROM chunks WHERE document_id=?',
                (document['id'],)).fetchall()
            complete = bool(ranges) and all(start is not None and end is not None
                                           and start > 0 and end >= start for start, end in ranges)
            page_numbers = sorted({page for start, end in ranges
                                   for page in range(start, end + 1)}) if complete else []
            # A gap or a range starting after page 1 proves only a partial
            # document; its number of observed pages is not a total page count.
            document['page_numbers'] = page_numbers if (page_numbers and page_numbers[0] == 1
                                                        and len(page_numbers) == page_numbers[-1]) else None
        return documents

    def canonical_document_ids(self, source_id: str, access: DocumentAccess, *, collection_id=None,
                               collection_ids=None, entities=None, preferred_collection_ids=None) -> set[str]:
        """Choose a permitted file copy before any lexical/vector result limit.

        Existing product content identities are used as stored, without reading
        file bytes. Row-linked column documents keep their independent identity.
        Legacy imports lacking a timestamp use persistent insertion order.
        """
        docs = self._visible(source_id, access, collection_id, entities)
        if collection_ids is not None:
            docs = [doc for doc in docs if doc['collection_id'] in collection_ids]
        orders = {row['id']: row['import_order'] for row in self.db.execute(
            'SELECT id,rowid AS import_order FROM documents WHERE source_id=?', (source_id,))}
        chosen = {}
        for doc in docs:
            kind = self.get_collection(source_id, doc['collection_id'])['metadata'].get('kind', 'files')
            identity = ('file', doc['content_hash']) if kind == 'files' and doc.get('content_hash') else ('document', doc['id'])
            priority = (doc['collection_id'] in (preferred_collection_ids or ()),
                        doc.get('imported_at') or 0, orders.get(doc['id'], 0), doc['id'])
            previous = chosen.get(identity)
            if previous is None or priority > previous[0]:
                chosen[identity] = (priority, doc['id'])
        return {value[1] for value in chosen.values()}

    def backfill_page_ranges(self, source_id, document_id, *, source_text, pages):
        """Trusted retained-source repair; never reimport or change chunk text.

        Accept the original normalized text plus physical page spans, including
        legacy page/start/end dictionaries. The caller owns source provenance;
        each stored body must still match that text exactly before use.
        """
        if not self.db.execute('SELECT 1 FROM documents WHERE source_id=? AND id=?', (source_id, document_id)).fetchone():
            raise KeyError(document_id)
        self._repair_document_page_ranges(document_id, source_text=source_text, source_pages=pages)

    def _repair_document_page_ranges(self, document_id, *, source_text=None, source_pages=None):
        """Repair legacy locations in place, with no import or vector changes.

        Stored mappings win. Otherwise current per-page extraction is usable
        only after exact source/display alignment; offsets alone prove nothing
        across parser revisions. Failed alignment retains an existing starting
        page; it does not establish that the old starting page was wrong.
        """
        document = self.db.execute('SELECT * FROM documents WHERE id=?', (document_id,)).fetchone()
        if document is None:
            return
        where = 'page_end IS NULL' if source_text is not None else 'page_start IS NULL AND page_range_reason IS NULL'
        rows = self.db.execute(f'SELECT * FROM chunks WHERE document_id=? AND {where}', (document_id,)).fetchall()
        if not rows:
            return
        metadata = json.loads(document['metadata'])
        pages = source_pages if source_pages is not None else metadata.get('pages')
        page_text = None
        attempted = False
        retained_alignment = False

        def load_source_pages():
            nonlocal pages, page_text, attempted, retained_alignment
            if attempted:
                return pages, page_text
            attempted = True
            candidate_text = source_text if source_text is not None else metadata.get('source_text')
            if isinstance(candidate_text, str) and isinstance(pages, list) and pages:
                normalized = []
                previous_end = 0
                for raw in pages:
                    if not isinstance(raw, Mapping):
                        normalized = []
                        break
                    number, start, end = (raw.get('page_number', raw.get('page')),
                                          raw.get('char_start', raw.get('start')), raw.get('char_end', raw.get('end')))
                    if (any(type(value) is not int for value in (number, start, end)) or number < 1 or
                            not previous_end <= start <= end <= len(candidate_text)):
                        normalized = []
                        break
                    normalized.append({'page_number': number, 'char_start': start, 'char_end': end,
                                       'text': candidate_text[start:end]})
                    previous_end = end
                if normalized:
                    pages, page_text = normalized, candidate_text
                    retained_alignment = True
                    return pages, page_text
            if not (isinstance(pages, list) and pages and all(isinstance(page, dict) and
                    all(key in page for key in ('page_number', 'char_start', 'char_end', 'text')) for page in pages)):
                pages = []
                path = Path(document['path'])
                if path.is_file():
                    try:
                        from .parsing import parse_file
                        pages = [asdict(page) for page in parse_file(path, document_id=document_id)]
                    except Exception:
                        pages = []
            if pages:
                # Require the page offset contract as well as exact chunk text.
                cursor, parts = 0, []
                for page in pages:
                    if (type(page['page_number']) is not int or page['page_number'] < 1 or
                            page['char_start'] != cursor or not isinstance(page['text'], str) or
                            page['char_end'] != cursor + len(page['text'])):
                        pages = []
                        break
                    parts.append(page['text'])
                    cursor = page['char_end'] + 2
                if pages:
                    page_text = '\n\n'.join(parts)
            return pages, page_text

        for row in rows:
            chunk = dict(row)
            chunk['table_context'] = json.loads(chunk['table_context']) if chunk['table_context'] else None
            spans = mapped_page_spans(chunk)
            location = chunk_page_range(chunk)
            page = chunk.get('page_number')
            # Plain formats have one logical page. An index_revision alone is
            # insufficient for PDF provenance: prepared imports also set it.
            known_single = Path(document['path']).suffix.lower() not in {'.pdf', '.xlsx'}
            if not spans and known_single and type(page) is int and page > 0:
                location = chunk_page_range({'page_start': page, 'page_end': page})
            elif not spans:
                available, text = load_source_pages()
                context = chunk['table_context'] or {}
                left, right = context.get('body_start_in_chunk', 0), context.get('body_end_in_chunk', len(chunk['text']))
                body = chunk['text'][left:right] if type(left) is int and type(right) is int and 0 <= left < right <= len(chunk['text']) else ''
                start, end = chunk['char_start'], chunk['char_end']
                if text is not None and body:
                    # Reuse the retained-source helper's exact suffix contract:
                    # a repeated display header can precede an unchanged body.
                    original_body = text[start:end] if 0 <= start < end <= len(text) else ''
                    if retained_alignment and original_body and chunk['text'].endswith(original_body):
                        left = len(chunk['text']) - len(original_body)
                        body = original_body
                    elif text[start:end] != body:
                        # A unique exact occurrence can recover offsets after a
                        # parser revision; ambiguous repeated text stays unknown.
                        start = text.find(body)
                        end = start + len(body)
                        if start < 0 or text.find(body, start + 1) >= 0:
                            start = end = -1
                    if start >= 0:
                        spans = [{'page_number': source['page_number'],
                                  'char_start': max(start, source['char_start']), 'char_end': min(end, source['char_end']),
                                  'start_in_chunk': left + max(start, source['char_start']) - start,
                                  'end_in_chunk': left + min(end, source['char_end']) - start}
                                 for source in available if max(start, source['char_start']) < min(end, source['char_end'])]
                        if spans:
                            chunk['char_start'], chunk['char_end'] = start, end
                            chunk['table_context'] = {**context, 'page_spans': spans}
                            location = chunk_page_range(chunk)
                if location['page_end'] is None and type(page) is int and page > 0:
                    location = chunk_page_range({'page_start': page})
                elif location['page_start'] is None:
                    location['page_range_reason'] = 'source_text_alignment_unavailable' if available else 'source_page_evidence_unavailable'
            with self.db:
                self.db.execute('UPDATE chunks SET page_number=?,page_start=?,page_end=?,page_range_reason=?,table_context=?,char_start=?,char_end=? WHERE id=?',
                    (location['page_number'], location['page_start'], location['page_end'], location['page_range_reason'],
                     _key(chunk['table_context']) if chunk['table_context'] is not None else None,
                     chunk['char_start'], chunk['char_end'], chunk['id']))

    def _chunk(self, row):
        """Decode context and resolve note spans only inside this same document."""
        chunk = dict(row)
        if chunk.get('page_start') is None and chunk.get('page_range_reason') is None:
            self._repair_document_page_ranges(chunk['document_id'])
            chunk = dict(self.db.execute('SELECT * FROM chunks WHERE id=?', (chunk['id'],)).fetchone())
        context = chunk.get("table_context")
        if isinstance(context, str):
            context = json.loads(context)
        if context is not None:
            context = dict(context)
            notes, ids = [], []
            for reference in context.get("note_refs", []):
                reference = dict(reference)
                start, end = reference.get("char_start"), reference.get("char_end")
                matches = []
                if isinstance(start, int) and isinstance(end, int) and end > start:
                    matches = [r[0] for r in self.db.execute(
                        "SELECT id FROM chunks WHERE document_id=? AND char_start<? AND char_end>? ORDER BY page_number,char_start,rowid",
                        (chunk["document_id"], end, start))]
                reference["chunk_ids"] = matches
                notes.append(reference)
                ids.extend(matches)
            context["note_refs"] = notes
            context["note_chunk_ids"] = list(dict.fromkeys(ids))
        chunk["table_context"] = context
        return chunk

    def read_document(self, source_id: str, document_id: str, access: DocumentAccess,
                      chunk_id=None, around: int = 0):
        doc = next((d for d in self._visible(source_id, access) if d["id"] == document_id), None)
        if doc is None:
            raise PermissionError("Document unavailable")
        chunks = [self._chunk(r) for r in self.db.execute("SELECT * FROM chunks WHERE document_id=? ORDER BY char_start,rowid", (document_id,))]
        if chunk_id is not None:
            position = next((i for i, chunk in enumerate(chunks) if chunk["id"] == chunk_id), None)
            if position is None:
                raise KeyError(chunk_id)
            around = max(0, int(around))
            chunks = chunks[max(0, position - around):position + around + 1]
        for chunk in chunks:
            chunk.update(chunk_id=chunk["id"], doc_id=document_id, source_id=source_id, collection_id=doc["collection_id"], page=chunk["page_number"])
            chunk.update({field: doc[field] for field in ("collection_name", "title", "display_title", "possible_owners", "reporting_period", "period",
                "title_unknown_reason", "reporting_period_unknown_reason", "metadata_method", "inference_scope",
                "display_name", "logical_source_id", "document_revision", "use_model_metadata")})
        doc["chunks"] = chunks
        doc["text"] = "\n\n".join(chunk["text"] for chunk in chunks)
        complete_range = all(chunk.get('page_start') is not None and chunk.get('page_end') is not None for chunk in chunks)
        doc["page_numbers"] = sorted({page for chunk in chunks if chunk.get('page_start') is not None
                                      for page in range(chunk['page_start'], (chunk.get('page_end') or chunk['page_start']) + 1)})
        doc["page_number"] = doc["page_numbers"][0] if complete_range and len(doc["page_numbers"]) == 1 else None
        doc["page"] = doc["page_number"]
        ends = [chunk['page_end'] for chunk in chunks if chunk.get('page_end') is not None]
        first = min(chunks, key=lambda chunk: chunk['char_start']) if chunks else {}
        doc.update(page_start=first.get('page_start'),
                   page_end=max(ends) if ends and complete_range else None,
                   page_range_reason=next((chunk.get('page_range_reason') for chunk in chunks if chunk.get('page_range_reason')), None))
        if not complete_range and first.get('page_start') is not None:
            doc['page'] = doc['page_number'] = first['page_start']
        return doc

    def search(self, source_id: str, query: str, access: DocumentAccess, *, entities=None,
               limit: int = 10, embed_many: Callable | None = None, query_vector=None,
               collection_id=None, collection_ids=None, period=None, canonical_document_ids=None):
        if limit < 1:
            return []
        # Configuration profiles may share one vector index. Restrict a profile
        # only after ordinary ACL filtering; this never grants collection access.
        canonical = (self.canonical_document_ids(source_id, access, collection_id=collection_id,
                                                collection_ids=collection_ids, entities=entities)
                     if canonical_document_ids is None else set(canonical_document_ids))
        docs = {d["id"]: d for d in self._visible(source_id, access, collection_id, entities)
                if d['id'] in canonical and (collection_ids is None or d['collection_id'] in collection_ids)}
        if not docs:
            return []
        marks = ",".join("?" for _ in docs)
        candidate_limit = max(100, limit)
        expression = lexical_query(query)
        if expression:
            lexical = [r[0] for r in self.db.execute(f"SELECT c.id FROM chunks_fts JOIN chunks c ON c.rowid=chunks_fts.rowid WHERE chunks_fts MATCH ? AND c.document_id IN ({marks}) ORDER BY bm25(chunks_fts),c.id LIMIT ?", (expression, *docs, candidate_limit))]
        else:
            pattern = "%" + query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            lexical = [r[0] for r in self.db.execute(f"SELECT id FROM chunks WHERE document_id IN ({marks}) AND text LIKE ? ESCAPE '\\' ORDER BY id LIMIT ?", (*docs, pattern, candidate_limit))] if query.strip() else []
        semantic = []
        if query_vector is None and embed_many:
            query_vector = embed_many([query])[0]
        if query_vector is not None and (self._vectors is not None or (self.root / "chroma").exists()):
            vectors = self._vector_collection()
            if vectors.count():
                matches = vectors.query(query_embeddings=[list(query_vector)], n_results=candidate_limit,
                                        where={"document_id": {"$in": list(docs)}}, include=["distances"])
                semantic = matches["ids"][0]
        scores = {}
        for ranking in (lexical, semantic):
            for rank, chunk_id in enumerate(ranking, 1):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (60 + rank)
        permitted_entities = {_entity(e) for e in (entities or []) if self._table_allowed(access, source_id, _entity(e)[0])}
        # The experiment's document boost also admits owner-matched chunks
        # outside either top-100 retrieval list. Ownership remains a soft score,
        # never a restriction on the retrieval pool.
        owner_docs = [doc_id for doc_id, doc in docs.items()
                      if permitted_entities and any(_entity(e) in permitted_entities for e in doc["owners"])]
        period_docs = {doc_id for doc_id, doc in docs.items() if period_matches(doc["reporting_period"], period)}
        boosted_docs = set(owner_docs) | period_docs
        if boosted_docs:
            owner_marks = ",".join("?" for _ in boosted_docs)
            for row in self.db.execute(f"SELECT id FROM chunks WHERE document_id IN ({owner_marks})", list(boosted_docs)):
                scores.setdefault(row[0], 0.0)
        results = []
        for chunk_id, score in scores.items():
            row = self.db.execute("SELECT * FROM chunks WHERE id=?", (chunk_id,)).fetchone()
            if row is None or row["document_id"] not in docs:
                continue
            chunk = self._chunk(row)
            doc = docs[chunk["document_id"]]
            boost = 1.0 / 61 if permitted_entities and any(_entity(e) in permitted_entities for e in doc["owners"]) else 0.0
            period_boost = 1.0 / 61 if chunk["document_id"] in period_docs else 0.0
            chunk.update(chunk_id=chunk["id"], doc_id=chunk["document_id"], source_id=source_id, collection_id=doc["collection_id"], owners=doc["owners"], row_links=doc["row_links"], score=score + boost + period_boost, owner_boost=boost, period_boost=period_boost, page=chunk["page_number"])
            chunk.update({field: doc[field] for field in ("collection_name", "title", "display_title", "possible_owners", "title_evidence", "title_confidence", "reporting_period", "period", "periods", "dates", "period_conflict",
                "title_unknown_reason", "reporting_period_unknown_reason", "metadata_method", "inference_scope",
                "display_name", "logical_source_id", "document_revision", "use_model_metadata")})
            results.append(chunk)
        return sorted(results, key=lambda r: (-r["score"], r["path"], r["char_start"], r["id"]))[:limit]
