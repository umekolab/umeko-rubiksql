"""Version-scoped, engine-owned projections of HB value-search data.

HB remains authoritative. Complete immutable sidecar generations are published
through one replaced JSON pointer. Searches read only engine SQLite files and a
float32 memmap; they never acquire HB's workspace/context locks. Missing/stale
generations return to the existing product path while one worker builds them.
"""
from __future__ import annotations

from array import array
from contextlib import contextmanager, nullcontext
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Iterable
import uuid

import numpy as np

from .persisted_generation import read_generations
from .sidecar_generations import claim_generation, collect_generations, disk_guard

log = logging.getLogger(__name__)
FORMAT_VERSION = 1
PAGE = 2048
JSON_FIELDS = {"knowledge_metadata", "profile_metrics", "pks", "tags", "triggers", "tables"}
BOOL_FIELDS = {"disabled", "is_pk", "from_sample", "is_text"}
IDENTITY_FIELDS = ("source_id", "version", "dimension", "model", "embedding_model_id", "built_at",
                   "schema_version", "generation", "engine_build")


class SidecarUnavailable(RuntimeError):
    """The old product path must handle this request."""


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _identity(workspace: Any) -> dict[str, Any]:
    path = Path(workspace.directory) / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    return {"format_version": FORMAT_VERSION, "workspace_id": str(workspace.id),
            **{key: meta.get(key) for key in IDENTITY_FIELDS}}


def _fields(entity: type) -> list[str]:
    # The sidecar contains scalar fields only, including full original text and
    # sample/profile flags. Vector storage is exported separately, never decoded.
    return [name for name, descriptor in entity.schema().fields.items()
            if not name.endswith(("_vec", "_vector"))
            and "Vector" not in type(descriptor.dtype).__name__]


def _metadata_pages(workspace: Any, entity: type, fields: list[str], *, check=None) -> Iterable[list[dict[str, Any]]]:
    """Project bounded pages in the pinned SQLite backend before HB decoding."""
    from sqlalchemy import select

    raw = workspace._ws
    backend = raw.backends.get("main")
    if getattr(backend, "identifier", None) != "sqlite":
        raise SidecarUnavailable("value sidecar needs the product SQLite scalar backend")
    schema = entity.schema()
    table = backend.tables.get(schema.entity_id)
    side = backend._side_specs.get(schema.entity_id, {})
    if table is None or any(name not in table.c and name not in side for name in fields):
        raise SidecarUnavailable("unsupported scalar field storage route")
    expressions = []
    if side:
        from heavenbase.backends.sql.base import _side_present_column
    for name in fields:
        if name in side:
            expressions.append(side[name].json_expr(table, backend.db.dialect, resolver=backend.module_resolver))
            present = _side_present_column(name)
            if present in table.c:
                expressions.append(table.c[present])
        else:
            expressions.append(table.c[name])
    offset = 0
    while True:
        if check is not None:
            check()
        statement = select(*expressions).order_by(table.c.object_id).limit(PAGE).offset(offset)
        # Backend connection protection is bounded to one page. No HB context
        # or workspace-wide lock is needed for these read-only SQL projections.
        with getattr(backend, "_lock", nullcontext()):
            rows = backend.db.orm_execute(statement, readonly=True).to_dicts()
        if not rows:
            return
        decoded = []
        for row in rows:
            item = {}
            for name in fields:
                value = row.get(name)
                if name in side:
                    value = None if row.get(_side_present_column(name)) == 0 else side[name].decode(value)
                descriptor = schema.get(name)
                item[name] = value if value is None else descriptor.dtype.decode(value)
            decoded.append(item)
        yield decoded
        offset += len(rows)
        if len(rows) < PAGE:
            return


def _encoded(name: str, value: Any) -> Any:
    if value is not None and (name in JSON_FIELDS or isinstance(value, (dict, list, tuple))):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return int(value) if isinstance(value, bool) else value


def _decoded(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    for name, value in result.items():
        if value is not None and name in JSON_FIELDS:
            result[name] = json.loads(value)
        elif value is not None and name in BOOL_FIELDS:
            result[name] = bool(value)
    return result


def _sampled(row: dict[str, Any]) -> bool:
    metadata = row.get("knowledge_metadata") or {}
    sampling = (row.get("profile_metrics") or {}).get("sampling") or {}
    return bool(row.get("from_sample") or metadata.get("enum_from_sample")
                or sampling.get("sampled") or sampling.get("exact") is False)


def _is_text(row: dict[str, Any]) -> bool:
    return row.get("datatype_anno") == "CATEGORICAL" or any(
        token in str(row.get("datatype_orig") or "").upper() for token in ("CHAR", "TEXT", "STRING", "CLOB"))


def _create_entity(connection: sqlite3.Connection, name: str, fields: list[str], *, extra: tuple[str, ...] = ()) -> None:
    definitions = [f'{_quote(field)} {"INTEGER" if field in BOOL_FIELDS or field == "n_rows" else "TEXT"}'
                   + (" PRIMARY KEY" if field == "object_id" else "") for field in fields]
    definitions.extend(extra)
    connection.execute(f"CREATE TABLE {_quote(name)} ({','.join(definitions)})")


def _fill_entity(connection: sqlite3.Connection, workspace: Any, entity: type, name: str, *, columns: bool = False, check=None) -> list[str]:
    fields = _fields(entity)
    extras = ("is_text INTEGER NOT NULL", "from_sample INTEGER NOT NULL") if columns else ()
    if name == "enums":
        extras += ("value_fold TEXT NOT NULL", "vector_row INTEGER UNIQUE")
    _create_entity(connection, name, fields, extra=extras)
    selected = fields + (["is_text", "from_sample"] if columns else []) + (["value_fold"] if name == "enums" else [])
    sql = f"INSERT INTO {_quote(name)} ({','.join(map(_quote, selected))}) VALUES ({','.join('?' for _ in selected)})"
    for page in _metadata_pages(workspace, entity, fields, check=check):
        values = []
        for row in page:
            if columns:
                row = {**row, "is_text": _is_text(row), "from_sample": _sampled(row)}
            if name == "enums":
                row = {**row, "value_fold": str(row.get("value") or "").casefold()}
            values.append(tuple(_encoded(field, row.get(field)) for field in selected))
        connection.executemany(sql, values)
        connection.commit()
    if name == "tables":
        connection.execute('CREATE INDEX table_scope ON tables(db_id,name)')
    elif name == "columns":
        connection.execute('CREATE INDEX column_scope ON columns(db_id,table_name,name)')
        connection.execute('CREATE INDEX text_scope ON columns(db_id,is_text,disabled,table_name,name)')
    else:
        connection.execute('CREATE INDEX enum_scope ON enums(db_id,table_name,col_name)')
    connection.commit()
    return fields


def _build_schema(workspace: Any, directory: Path, *, check=None) -> None:
    connection = sqlite3.connect(directory / "metadata.sqlite")
    try:
        _fill_entity(connection, workspace, workspace.entities.Table, "tables", check=check)
        _fill_entity(connection, workspace, workspace.entities.Column, "columns", columns=True, check=check)
    finally:
        connection.close()


def _build_enums(workspace: Any, directory: Path, dimension: int, *, check=None) -> str:
    connection = sqlite3.connect(directory / "enums.sqlite")
    matrix = None
    try:
        _fill_entity(connection, workspace, workspace.entities.EnumValue, "enums", check=check)
        count = connection.execute("SELECT COUNT(*) FROM enums").fetchone()[0]
        target = directory / "enum_vectors.npy"
        matrix = np.lib.format.open_memmap(target, mode="w+", dtype=np.float32, shape=(count, dimension)) if count else None
        if matrix is None:
            np.save(target, np.zeros((0, dimension), dtype=np.float32))
        collection = workspace.vec_backend()._collection(workspace.entities.EnumValue.schema().entity_id)
        offset = 0
        while True:
            if check is not None:
                check()
            got = collection.get(limit=PAGE, offset=offset, include=["embeddings"])
            ids = list(got.get("ids") or [])
            if not ids:
                break
            vectors = np.asarray(got["embeddings"], dtype=np.float32)
            if vectors.shape != (len(ids), dimension) or offset + len(ids) > count:
                raise SidecarUnavailable("enum vector dimensions/count do not match scalar records")
            if matrix is None:
                raise SidecarUnavailable("enum vectors exist without scalar records")
            matrix[offset:offset + len(ids)] = vectors
            before = connection.total_changes
            connection.executemany("UPDATE enums SET vector_row=? WHERE object_id=? AND vector_row IS NULL",
                                   [(offset + index, str(object_id)) for index, object_id in enumerate(ids)])
            if connection.total_changes - before != len(ids):
                raise SidecarUnavailable("enum vector IDs do not align with scalar records")
            connection.commit()
            offset += len(ids)
            if len(ids) < PAGE:
                break
        if offset != count:
            raise SidecarUnavailable("enum scalar/vector record counts differ")
        if matrix is not None:
            matrix.flush()
            matrix._mmap.close()
            matrix = None
        connection.execute("CREATE TABLE coverage AS SELECT db_id,table_name,col_name,COUNT(*) AS value_count FROM enums GROUP BY db_id,table_name,col_name")
        connection.execute("CREATE UNIQUE INDEX coverage_scope ON coverage(db_id,table_name,col_name)")
        method = "fts5_trigram"
        try:
            connection.execute("CREATE VIRTUAL TABLE enum_fts USING fts5(value_fold,content='enums',content_rowid='rowid',tokenize='trigram')")
            connection.execute("INSERT INTO enum_fts(rowid,value_fold) SELECT rowid,value_fold FROM enums")
        except sqlite3.OperationalError:
            connection.execute("DROP TABLE IF EXISTS enum_fts")
            method = "substring_postings"
        connection.commit()
        return method
    finally:
        try:
            if matrix is not None:
                matrix._mmap.close()
        finally:
            connection.close()


def _readonly(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    connection.execute("PRAGMA mmap_size=268435456")
    connection.execute("PRAGMA cache_size=-16384")
    return connection


def _scope(alias: str, *, db_id: str | None = None, tables=None, cols=None, allowed=None,
           column_field: str = "col_name", table_field: str = "table_name") -> tuple[list[str], list[Any]]:
    clauses: list[str] = []
    args: list[Any] = []
    if db_id is not None:
        clauses.append(f"{alias}.db_id=?")
        args.append(db_id)
    for field, values in ((table_field, tables), (table_field, allowed), (column_field, cols)):
        if values is not None:
            values = sorted(set(values))
            clauses.append(f"{alias}.{_quote(field)} IN (SELECT value FROM json_each(?))")
            args.append(json.dumps(values, ensure_ascii=False))
    return clauses, args


class ValueSidecar:
    """A complete immutable metadata generation and enum generation."""

    def __init__(self, root: Path, pointer: dict[str, Any]) -> None:
        self.root, self.identity = root, pointer["identity"]
        self.schema_directory = root / pointer["metadata"]
        self.enum_directory = root / pointer["enums"]
        self.literal_method = pointer.get("literal_method", "substring_postings")
        self._generation_leases = []
        with disk_guard(root):
            try:
                for generation in set((pointer["metadata"], pointer["enums"])):
                    self._generation_leases.append(claim_generation(root, generation))
                self._metadata = _readonly(self.schema_directory / "metadata.sqlite")
                self._enums = _readonly(self.enum_directory / "enums.sqlite")
                self._fields = {name: [row["name"] for row in connection.execute(f"PRAGMA table_info({_quote(name)})")]
                                for connection, names in ((self._metadata, ("tables", "columns")), (self._enums, ("enums",))) for name in names}
            except BaseException:
                for connection in (getattr(self, "_metadata", None), getattr(self, "_enums", None)):
                    if connection is not None:
                        connection.close()
                for lease in self._generation_leases:
                    lease.release()
                collect_generations(root)
                raise
        self._lock = threading.RLock()
        self._index = None
        self._enum_metadata: tuple[dict[str, Any], ...] | None = None
        self._enum_by_id: dict[str, dict[str, Any]] | None = None
        self._postings: dict[str, array] | None = None
        self._closed = False
        self._retiring = False
        self._readers = 0
        self._reader_local = threading.local()
        log.info("value sidecar %s literal method=%s", self.identity["workspace_id"], self.literal_method)

    def _check(self) -> None:
        if self._closed or (self._retiring and not getattr(self._reader_local, "depth", 0)):
            raise SidecarUnavailable("sidecar generation is retired")

    @contextmanager
    def reading(self):
        """Pin one immutable generation across a query without an exclusive lock.

        Retirement rejects new readers. Readers already inside this context can
        complete all metadata/vector steps before the handles are closed.
        """
        with self._lock:
            self._check()
            self._readers += 1
            self._reader_local.depth = getattr(self._reader_local, "depth", 0) + 1
        try:
            yield self
        finally:
            with self._lock:
                self._reader_local.depth -= 1
                self._readers -= 1
                if self._retiring and not self._readers:
                    self._close_handles()
                closed = self._closed
            if closed:
                collect_generations(self.root)

    def _select(self, name: str, fields: list[str] | tuple[str, ...] | None, clauses: list[str], args: list[Any], *,
                limit: int | None = None, offset: int = 0, join: str = "", order: str = "e.object_id") -> list[dict[str, Any]]:
        self._check()
        fields = list(fields) if fields is not None else [field for field in self._fields[name] if field not in {"value_fold", "vector_row"}]
        if any(field not in self._fields[name] for field in fields):
            raise ValueError("unknown sidecar projection field")
        if not fields:
            raise ValueError("empty sidecar projection")
        selected = ",".join("e." + _quote(field) for field in fields)
        sql = f"SELECT {selected} FROM {_quote(name)} e {join}"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY " + order + " LIMIT ? OFFSET ?"
        args = [*args, -1 if limit is None else max(0, int(limit)), max(0, int(offset))]
        connection = self._enums if name == "enums" else self._metadata
        return [_decoded(row) for row in connection.execute(sql, args)]

    def enum_index(self):
        """Lazily bind exact retrieval to raw read-only mmap vectors."""
        from .vector_index import ExactVectorIndex
        with self._lock:
            self._check()
            if self._index is None:
                fields = [field for field in self._fields["enums"] if field not in {"value_fold", "vector_row"}]
                rows = tuple(_decoded(row) for row in self._enums.execute(
                    "SELECT " + ",".join(map(_quote, fields)) + " FROM enums ORDER BY vector_row"))
                matrix = np.load(self.enum_directory / "enum_vectors.npy", mmap_mode="r", allow_pickle=False)
                if matrix.shape != (len(rows), self.identity["dimension"]):
                    raise SidecarUnavailable("sidecar vector shape differs from its metadata")
                self._index = ExactVectorIndex([row["object_id"] for row in rows], [row["db_id"] for row in rows],
                                              [row["table_name"] for row in rows], matrix,
                                              columns=[row["col_name"] for row in rows])
                self._enum_metadata = rows
                self._enum_by_id = {row["object_id"]: row for row in rows}
            return self._index

    @property
    def index(self):
        return self.enum_index()

    def enum_rows(self, object_ids: Iterable[str], fields: list[str] | None = None) -> list[dict[str, Any]]:
        ids = list(object_ids)
        if not ids:
            return []
        with self._lock:
            self.enum_index()
            if fields is not None and any(field not in self._fields["enums"] or field in {"value_fold", "vector_row"} for field in fields):
                raise ValueError("unknown enum metadata projection field")
            found = self._enum_by_id
            return [{field: found[object_id].get(field) for field in fields} if fields is not None else dict(found[object_id])
                    for object_id in ids if object_id in found]

    def enum_metadata(self) -> tuple[dict[str, Any], ...]:
        """All scalar enum facts, loaded once with the index; callers must not mutate them."""
        with self._lock:
            self.enum_index()
            return self._enum_metadata

    def rows(self, entity: str | type, *, db_id: str | None = None, tables=None, cols=None, allowed=None,
             fields: list[str] | None = None, limit: int | None = None, offset: int = 0) -> list[dict[str, Any]]:
        name = entity if isinstance(entity, str) else entity.__name__
        name = {"TableEntity": "tables", "ColumnEntity": "columns", "EnumValueEntity": "enums"}.get(name, name)
        if name not in self._fields:
            raise ValueError("entity has no value sidecar projection")
        clauses, args = _scope("e", db_id=db_id, tables=tables, cols=cols, allowed=allowed,
                               column_field="name" if name == "columns" else "col_name",
                               table_field="name" if name == "tables" else "table_name")
        with self._lock:
            return self._select(name, fields, clauses, args, limit=limit, offset=offset)

    def columns(self, db_id: str | None = None, *, tables=None, cols=None, allowed=None, fields: list[str] | None = None,
                limit: int | None = None, offset: int = 0, text_only: bool = False) -> list[dict[str, Any]]:
        fields = fields or ["object_id", "db_id", "table_name", "name", "datatype_orig", "datatype_anno", "disabled", "is_text", "from_sample"]
        clauses, args = _scope("e", db_id=db_id, tables=tables, cols=cols, allowed=allowed, column_field="name")
        if text_only:
            clauses.extend(["e.is_text=1", "COALESCE(e.disabled,0)=0"])
        with self._lock:
            return self._select("columns", fields, clauses, args, limit=limit, offset=offset)

    def coverage(self, db_id: str | None = None, *, tables=None, cols=None, allowed=None) -> list[dict[str, Any]]:
        columns = self.columns(db_id, tables=tables, cols=cols, allowed=allowed)
        clauses, args = _scope("e", db_id=db_id, tables=tables, cols=cols, allowed=allowed)
        sql = "SELECT db_id,table_name,col_name FROM coverage e" + (" WHERE " + " AND ".join(clauses) if clauses else "")
        with self._lock:
            self._check()
            indexed = {(row["db_id"], row["table_name"], row["col_name"]) for row in self._enums.execute(sql, args)}
        return [{"table_name": row["table_name"], "col_name": row["name"],
                 "indexed": (row["db_id"], row["table_name"], row["name"]) in indexed,
                 "from_sample": row["from_sample"], "disabled": row["disabled"], "is_text": row["is_text"]} for row in columns]

    def _posting_candidates(self, keyword: str) -> list[int]:
        if self._postings is None:
            postings: dict[str, array] = {}
            for row in self._enums.execute("SELECT rowid,value_fold FROM enums"):
                text = row["value_fold"]
                tokens = set(text) | {text[i:i + 2] for i in range(len(text) - 1)} | set(re.findall(r"[a-z0-9]+", text))
                for token in tokens:
                    postings.setdefault(token, array("I")).append(row["rowid"])
            self._postings = postings
        tokens = [keyword] if len(keyword) < 2 else list({keyword[i:i + 2] for i in range(len(keyword) - 1)})
        lists = [self._postings.get(token, ()) for token in tokens]
        if not lists or any(not values for values in lists):
            return []
        lists.sort(key=len)
        found = set(lists[0])
        for values in lists[1:]:
            found.intersection_update(values)
        return sorted(found)

    def literal(self, keyword: str, db_id: str, *, tables=None, cols=None, allowed=None,
                limit: int = 100, offset: int = 0, fields: list[str] | None = None) -> list[dict[str, Any]]:
        """Literal case-insensitive containment; '%'/'_' have no wildcard meaning."""
        folded = str(keyword).casefold()
        clauses, args = _scope("e", db_id=db_id, tables=tables, cols=cols, allowed=allowed)
        join = ""
        with self._lock:
            self._check()
            if folded and len(folded) >= 3 and self.literal_method == "fts5_trigram":
                join = "JOIN enum_fts ON enum_fts.rowid=e.rowid"
                clauses.append("enum_fts MATCH ?")
                args.append('"' + folded.replace('"', '""') + '"')
            elif folded and self.literal_method == "substring_postings":
                ids = self._posting_candidates(folded)
                if not ids:
                    return []
                clauses.append("e.rowid IN (SELECT value FROM json_each(?))")
                args.append(json.dumps(ids))
            # This final condition also handles short Chinese strings through a
            # scope-indexed SQLite instr scan when FTS trigram cannot represent them.
            clauses.append("instr(e.value_fold,?)>0")
            args.append(folded)
            return self._select("enums", fields, clauses, args, limit=limit, offset=offset, join=join)

    def _close_handles(self) -> None:
        if not self._closed:
            self._closed = True
            self._metadata.close()
            self._enums.close()
            self._index = None
            self._enum_metadata = None
            self._enum_by_id = None
            self._postings = None
            # Marker deletion belongs to the collector's disk guard. Another
            # collector can open a released marker before this reader returns.
            for lease in self._generation_leases:
                lease.release()
            self._generation_leases.clear()

    def close(self) -> None:
        with self._lock:
            self._retiring = True
            if not self._readers:
                self._close_handles()
            closed = self._closed
        if closed:
            collect_generations(self.root)


class ValueSidecarManager:
    """One lazy/background builder per KnowledgeWorkspace instance."""

    def __init__(self, workspace: Any) -> None:
        self.workspace = workspace
        self.root = Path(workspace.directory) / "engine_sidecar"
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._ready: ValueSidecar | None = None
        self._building = False
        self._closed = False
        self._revision = 0
        self._attempted: tuple | None = None
        self._pointer_generation: tuple[str | None, str | None] | None = None
        self._thread: threading.Thread | None = None
        self._builder_ident: int | None = None

    def _pointer(self) -> dict[str, Any] | None:
        try:
            pointer = json.loads((self.root / "ready.json").read_text(encoding="utf-8"))
            for key in ("metadata", "enums"):
                name = pointer.get(key)
                if name is not None and (not isinstance(name, str) or Path(name).name != name):
                    return None
            source = read_generations(self.workspace.directory)
            for key, dependencies in (("metadata", ("tables", "columns")),
                                      ("enums", ("tables", "columns", "enums"))):
                expected = {name: source.get(name) for name in dependencies}
                recorded = pointer.get("source_generations", {}).get(key, {name: None for name in dependencies})
                if recorded != expected:
                    pointer[key] = None
            return pointer
        except (OSError, ValueError, TypeError):
            return None

    def _write_pointer(self, pointer: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.root / (".ready-" + uuid.uuid4().hex + ".json")
        temporary.write_text(json.dumps(pointer, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(temporary, self.root / "ready.json")

    def _load_ready(self, identity: dict[str, Any]) -> ValueSidecar | None:
        with disk_guard(self.root):
            return self._load_ready_locked(identity)

    def _load_ready_locked(self, identity: dict[str, Any]) -> ValueSidecar | None:
        pointer = self._pointer()
        generation = (pointer.get("metadata"), pointer.get("enums")) if pointer and pointer.get("identity") == identity else None
        if generation != self._pointer_generation:
            self._pointer_generation = generation
            self._attempted = None
        if self._ready is not None:
            current = (self._ready.schema_directory.name, self._ready.enum_directory.name)
            if self._ready.identity == identity and current == generation:
                return self._ready
            self._ready.close()
            self._ready = None
        if not pointer or pointer.get("identity") != identity or not pointer.get("metadata") or not pointer.get("enums"):
            return None
        try:
            self._ready = ValueSidecar(self.root, pointer)
        except (OSError, ValueError, sqlite3.Error):
            log.warning("cannot open value sidecar for %s", identity["workspace_id"], exc_info=True)
            return None
        return self._ready

    def get_or_start(self) -> ValueSidecar | None:
        """Ready versions return immediately; old versions keep using the old path."""
        with self._condition:
            if self._closed:
                return None
            try:
                identity = _identity(self.workspace)
            except (OSError, ValueError):
                return None
            ready = self._load_ready(identity)
            if ready is not None:
                return ready
            source = read_generations(self.workspace.directory)
            attempt = (identity, self._revision, tuple(source.get(name) for name in ("tables", "columns", "enums")))
            if not self._building and self._attempted != attempt:
                self._attempted = attempt
                self._building = True
                self._thread = threading.Thread(target=self._background, args=(identity, self._revision),
                                                name=f"value-sidecar-{self.workspace.id}", daemon=True)
                self._thread.start()
            return None

    def _build(self, identity: dict[str, Any], revision: int) -> ValueSidecar:
        leases = []
        # Long exports share a dedicated writer lock; opening ready data and
        # returning to the native reader only need the short generation guard.
        with disk_guard(self.root, ".exports.lock"):
            try:
                return self._build_locked(identity, revision, leases)
            finally:
                with disk_guard(self.root):
                    for lease in leases:
                        lease.release()
                collect_generations(self.root)

    def _build_locked(self, identity, revision, leases):
        source = read_generations(self.workspace.directory)
        dependencies = ("tables", "columns", "enums")
        def check() -> None:
            with self._condition:
                if self._closed or revision != self._revision:
                    raise SidecarUnavailable("workspace closed or changed during sidecar export")
            current = read_generations(self.workspace.directory)
            if any(current.get(name) != source.get(name) for name in dependencies):
                raise SidecarUnavailable("source changed during sidecar export")
        check()
        self.root.mkdir(parents=True, exist_ok=True)
        def claim(generation):
            leases.append(claim_generation(self.root, generation))
        with disk_guard(self.root):
            pointer = self._pointer()
            metadata = pointer.get("metadata") if pointer and pointer.get("identity") == identity else None
            if metadata is not None:
                claim(metadata)
        generation = "generation-" + uuid.uuid4().hex
        temporary = self.root / (".building-" + generation)
        with disk_guard(self.root):
            temporary.mkdir()
            claim(temporary.name)
        if metadata is None:
            _build_schema(self.workspace, temporary, check=check)
            metadata = generation
        method = _build_enums(self.workspace, temporary, int(identity["dimension"]), check=check)
        check()
        with disk_guard(self.root):
            os.replace(temporary, self.root / generation)
            claim(generation)
        complete = {"identity": identity, "metadata": metadata, "enums": generation, "literal_method": method,
                    "source_generations": {"metadata": {name: source.get(name) for name in ("tables", "columns")},
                                           "enums": {name: source.get(name) for name in dependencies}}}
        with self._condition, disk_guard(self.root):
            check()
            if self._closed or revision != self._revision or _identity(self.workspace) != identity:
                raise SidecarUnavailable("workspace changed while sidecar was being built")
            self._write_pointer(complete)
            self._ready = ValueSidecar(self.root, complete)
            return self._ready

    def _background(self, identity: dict[str, Any], revision: int) -> None:
        with self._condition:
            self._builder_ident = threading.get_ident()
        try:
            self._build(identity, revision)
        except Exception:
            log.warning("value sidecar build failed; product fallback remains active", exc_info=True)
        finally:
            with self._condition:
                self._building = False
                self._builder_ident = None
                self._condition.notify_all()

    def build_now(self) -> ValueSidecar:
        """Publish hook: build once after native knowledge verification/publication."""
        with self._condition:
            while self._building and not self._closed:
                self._condition.wait()
            if self._closed:
                raise SidecarUnavailable("sidecar manager is closed")
            identity = _identity(self.workspace)
            ready = self._load_ready(identity)
            if ready is not None:
                return ready
            self._building = True
            self._builder_ident = threading.get_ident()
            revision = self._revision
        try:
            return self._build(identity, revision)
        finally:
            with self._condition:
                self._building = False
                self._builder_ident = None
                self._condition.notify_all()

    def invalidate(self, entity_name: str | type) -> None:
        name = entity_name if isinstance(entity_name, str) else entity_name.__name__
        if name not in {"EnumValue", "EnumValueEntity", "Column", "ColumnEntity", "Table", "TableEntity"}:
            return
        with self._condition, disk_guard(self.root):
            self._revision += 1
            if self._ready is not None:
                self._ready.close()
                self._ready = None
            pointer = self._pointer()
            if pointer:
                pointer["enums"] = None
                if name not in {"EnumValue", "EnumValueEntity"}:
                    pointer["metadata"] = None
                self._write_pointer(pointer)
            self._condition.notify_all()
        collect_generations(self.root)

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._revision += 1
            if self._ready is not None:
                self._ready.close()
                self._ready = None
            owns_build = self._builder_ident == threading.get_ident()
            background = self._thread
            self._condition.notify_all()
        # Do not release HB while a worker still owns a backend read. Waiting
        # releases the condition; builder finalizers need it to signal exit.
        # A close invoked by the builder itself must never wait for itself.
        if owns_build:
            return
        with self._condition:
            self._condition.wait_for(lambda: not self._building)
        if background is not None and background is not threading.current_thread():
            background.join()
        collect_generations(self.root)
