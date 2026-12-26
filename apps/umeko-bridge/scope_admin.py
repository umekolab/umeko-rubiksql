"""Persistent source administration helpers for the shared bridge."""
from __future__ import annotations
import os, re, sqlite3, time
import httpx
from contextlib import closing
from pathlib import Path
from uuid import uuid4

SCOPE_RE = re.compile(r"^(?:global|[0-9a-f]{12,32})$", re.ASCII)
SESSION_RE = re.compile(r"^[0-9a-f]{12,32}$", re.ASCII)
EXTENSIONS = frozenset((".csv", ".xlsx", ".xls", ".sqlite", ".sqlite3", ".db"))
SQLITE_EXTENSIONS = frozenset((".sqlite", ".sqlite3", ".db"))

class AdminError(Exception):
    def __init__(self, status, payload):
        super().__init__(str(payload))
        self.status = status
        self.payload = payload

def _inspect(path):
    """Read schema and counts from an immutable SQLite file, with no engine."""
    path=Path(path)
    if not path.is_file(): return [], None
    tables=[]
    try:
        uri=path.resolve().as_uri()+"?mode=ro"
        with closing(sqlite3.connect(uri,uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            names=[r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
            for name in names:
                escaped=name.replace('"','""')
                cols=[{"name":r[1],"type":r[2] or "TEXT"} for r in db.execute(f'PRAGMA table_info("{escaped}")')]
                count=db.execute(f'SELECT COUNT(*) FROM "{escaped}"').fetchone()[0]
                tables.append({"name":name,"row_count":int(count),"column_count":len(cols),"columns":cols})
    except (OSError,sqlite3.Error): return [], None
    return tables,sum(t["row_count"] for t in tables)

def _kind(scope_id, kind=None):
    if not isinstance(scope_id,str) or not SCOPE_RE.fullmatch(scope_id):
        raise AdminError(400,{"error":"invalid_scope_id"})
    expected="global" if scope_id=="global" else "project"
    if kind is not None and kind != expected:
        raise AdminError(400,{"error":"scope_kind_mismatch"})
    return expected

def _item(row, owner_id, kind):
    state = row.get("state", "learning")
    if row.get("error"):
        state = "failed"
    elif row.get("ready"):
        state = "ready"
    elif row.get("converting"):
        state = "reading" if row.get("reading") else "received"
    return {"source_id":row.get("source_id") or row.get("source") or "",
            "engine_id":row.get("engine_id", row.get("source")),
            "scope_id":owner_id,"kind":kind,"name":row.get("name"),
            "path":row.get("path"),"filename":Path(row.get("path") or "").name,
            "state":state,
            "progress":row.get("progress",row.get("progress_pct",0)),
            "profiled":bool(row.get("profiled",row.get("profile_columns",False))),
            "tables":row.get("tables") or [],"row_count_total":row.get("row_count_total"),
            "error":row.get("error"),"error_code":row.get("error_code"),
            "starters":row.get("suggested_questions",row.get("starters",[])),
            "created_at":row.get("created_at"),"updated_at":row.get("updated_at"),
            "pending_rebuild":_item(row["pending_rebuild"],owner_id,kind) if row.get("pending_rebuild") else None}

def read_sources(root,state,kind,owner_id,source_id=None):
    """Return persisted source rows. Safe when no Bridge/engine exists."""
    if kind=="session":
        if not SESSION_RE.fullmatch(owner_id or ""): raise AdminError(400,{"error":"invalid_session_id"})
    else: _kind(owner_id,kind)
    group = "sessions" if kind == "session" else "scopes"
    files = state.get(group, {}).get(owner_id, {}).get("files", {})
    if source_id is not None:
        row=next((r for r in files.values() if (r.get("source_id") or r.get("source")) == source_id),None)
        if row is None: raise AdminError(404,{"error":"source_not_found"})
        tables=row.get("tables")
        if not tables:
            db=row.get("db")
            if not db or (Path(root)/db).resolve().parent != Path(root).resolve() or not (Path(root)/db).is_file(): raise AdminError(409,{"error":"schema_not_ready"})
            tables,total=_inspect(Path(root)/db); row["tables"],row["row_count_total"]=tables,total
        return {"source_id":source_id,"scope_id":owner_id,"tables":tables}
    return {"scope_id":owner_id,"kind":kind,"sources":[_item(r,owner_id,kind) for r in files.values()]}

def _path(value):
    try: p=Path(value).resolve(strict=True)
    except (OSError,ValueError,RuntimeError): raise AdminError(400,{"error":"invalid_path"})
    if not p.is_file() or p.suffix.lower() not in EXTENSIONS: raise AdminError(400,{"error":"invalid_path"})
    return p


def _sqlite_error(code, detail=None):
    payload = {"error": code}
    if detail:
        payload["detail"] = str(detail)[:240]
    return AdminError(400, payload)


def _readonly_sqlite_uri(path):
    """Build the read-only URI used for user supplied SQLite files.

    ``file:<absolute-path>?mode=ro`` is intentional here.  Opening the input
    through SQLite's URI read-only mode means validation and the Online Backup
    API cannot create a journal, WAL, or schema change in the user's file.
    """
    return Path(path).resolve().as_uri() + "?mode=ro"


def _copy_sqlite_snapshot(root, path):
    """Validate and copy a user SQLite database into bridge-owned storage.

    The original file is opened read-only and is never used as a purge target.
    A temporary destination is used so a failed backup cannot leave a partial
    snapshot that a later import accidentally consumes.
    """
    root = Path(root).resolve()
    path = Path(path).resolve()
    if path.suffix.lower() not in SQLITE_EXTENSIONS:
        return None
    snapshots = root / "snapshots"
    destination = temporary = None
    try:
        # Verify the file header before opening SQLite.  This gives encrypted
        # databases a deterministic client error rather than an opaque query
        # failure and avoids SQLite's create-on-open fallback for a bad path.
        with path.open("rb") as stream:
            if stream.read(16) != b"SQLite format 3\x00":
                raise _sqlite_error("invalid_sqlite")
        with closing(sqlite3.connect(_readonly_sqlite_uri(path), uri=True)) as source:
            source.execute("PRAGMA query_only=ON")
            integrity = source.execute("PRAGMA integrity_check").fetchone()
            if not integrity or str(integrity[0]).lower() != "ok":
                raise _sqlite_error("corrupt_sqlite", integrity[0] if integrity else None)
            tables = [row[0] for row in source.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )]
            if not tables:
                raise _sqlite_error("empty_sqlite")
            # Empty user tables are not useful sources and are explicitly
            # rejected by the v0.5 snapshot contract.
            if not any(source.execute(
                    'SELECT COUNT(*) FROM "' + name.replace('"', '""') + '"'
                ).fetchone()[0] for name in tables):
                raise _sqlite_error("empty_sqlite")
            try:
                snapshots.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise _sqlite_error("sqlite_snapshot_unavailable", exc)
            destination = snapshots / (uuid4().hex + ".sqlite")
            temporary = destination.with_name(destination.name + ".tmp")
            with closing(sqlite3.connect(temporary)) as destination_db:
                source.backup(destination_db)
                destination_db.commit()
        with temporary.open("rb") as stream:
            if stream.read(16) != b"SQLite format 3\x00":
                raise _sqlite_error("invalid_sqlite_snapshot")
        os.replace(temporary, destination)
    except AdminError:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        if destination is not None:
            destination.unlink(missing_ok=True)
        raise
    except (OSError, sqlite3.Error, ValueError) as exc:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        if destination is not None:
            destination.unlink(missing_ok=True)
        raise _sqlite_error("invalid_sqlite", exc)
    return destination


def _managed_snapshot_path(root, row):
    """Resolve only bridge-owned snapshot paths persisted in a source row."""
    value = row.get("snapshot_path")
    if not value:
        return None
    root = Path(root).resolve()
    try:
        path = (root / value).resolve()
    except (OSError, RuntimeError, ValueError):
        raise ValueError("invalid managed snapshot path")
    snapshots = root / "snapshots"
    if path.parent != snapshots or path.suffix != ".sqlite":
        raise ValueError("invalid managed snapshot path")
    return path

def _new_id(): return "src_"+uuid4().hex[:16]

def _knowledge_revision(root, owner_kind, owner_id):
    from knowledge_store import get_revision
    return get_revision(root, owner_kind, owner_id)


def _description_documents(root, owner_kind, owner_id, source_id, tables, engine_id=None):
    from knowledge_store import list_descriptions
    schema = {t['name']: {c['name'] for c in t['columns']} for t in tables}
    docs, unmatched = {}, []
    for item in list_descriptions(root, owner_kind, owner_id, source_id):
        table, column = item['table_name'], item['column_name']
        if not item['enabled'] or not item['content'].strip():
            continue
        if table not in schema or (column and column not in schema[table]):
            unmatched.append((item['id'], item['revision'], table, column))
            continue
        doc = docs.setdefault(table, dict(relation=table, columns=[]))
        if column:
            doc['columns'].append(dict(name=column, description=item['content']))
        else:
            doc['description'] = item['content']
    return dict(version=1, tables=list(docs.values())), unmatched


def _record_unmatched(root, engine_id, unmatched):
    from knowledge_store import set_projection
    for item_id, revision, _, _ in unmatched:
        set_projection(root, item_id, engine_id, revision, 'unmatched_column')


class AdminMixin:
    def _owners(self):
        for kind, group in (('session', 'sessions'), ('project', 'scopes')):
            for owner_id, owner in self.state.get(group, {}).items():
                yield owner.get('kind', kind), owner_id, owner

    def _purge_version(self, row, force):
        result = {}
        engine = row.get('engine_id')
        if engine:
            try:
                result = self.api('/sources/'+engine+'?purge=true&force='+str(force).lower(),
                                  method='DELETE') or {}
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 404:
                    raise
        deferred = result.get('deferred_deletes', [])
        removed = result.get('removed_files', 0)
        if row.get('db'):
            path = (self.root/row['db']).resolve()
            if path.parent != self.root.resolve() or path.suffix != '.sqlite':
                raise ValueError('invalid database path')
            try:
                path.unlink(missing_ok=True)
                removed += 1
            except OSError:
                deferred.append(str(path))
        snapshot = _managed_snapshot_path(self.root, row)
        if snapshot is not None:
            try:
                snapshot.unlink(missing_ok=True)
                removed += 1
            except OSError:
                deferred.append(str(snapshot))
        if engine:
            from knowledge_store import clear_engine_projections
            clear_engine_projections(self.root, engine)
        with self.mutex:
            if deferred:
                self.state['delete_retries'].extend(deferred)
                self.persist()
        return result.get('purged_jobs', 0), removed, deferred

    def _discard_candidate(self, owner, row):
        with self.mutex:
            candidate = row.pop('pending_rebuild', None)
            if not candidate:
                return
            candidate['cancelled'] = True
            owner.setdefault('retired', []).append(candidate)
            self.persist()
        self._purge_version(candidate, True)
        with self.mutex:
            owner['retired'].remove(candidate)
            self.persist()

    def admin_source(self, kind, owner_id, source_id, action, body, model_id, force):
        if action == 'add':
            self.owner_project(kind, owner_id)
        lock = self._session_lock((kind, owner_id, source_id))
        with lock:
            with self.mutex:
                group = 'sessions' if kind == 'session' else 'scopes'
                owner = self.state.get(group, {}).get(owner_id)
                if not owner or (kind == 'session' and owner_id in self.deleting_sessions):
                    raise AdminError(404, {'error':'owner_not_found'})
                files = owner['files']
                key = next((k for k,r in files.items()
                            if source_id and (r.get('source_id') or r.get('source')) == source_id), None)
                row = files.get(key)
                if action != 'add' and not row:
                    raise AdminError(404, {'error':'source_not_found'})
                if action == 'cancel_rebuild':
                    if not row.get('pending_rebuild'):
                        raise AdminError(409, {'error':'no_pending_rebuild'})
                    # Release the session lock before purging the candidate's
                    # engine source.  E1 remains in ``row`` throughout.
                    candidate = row.get('pending_rebuild')
                    candidate['cancelled'] = True
                    self.persist()
                elif action == 'delete':
                    retired = [r for r in owner.get('retired', [])
                               if r.get('source_id') == source_id or r.get('key') == key]
                    pins = sum(self.pins.get(r.get('engine_id'), 0) for r in [row, *retired])
                    if pins and not force:
                        raise AdminError(409, {'error':'source_in_use', 'active_asks':pins})
                    self.deleting_sources.add((kind, owner_id, source_id))
                    row['cancelled'] = True
                else:
                    path = _path(body.get('path') or (row or {}).get('path'))
                    for other in files.values():
                        if other is row or other.get('cancelled'):
                            continue
                        if os.path.normcase(str(Path(other['path']).resolve())) == os.path.normcase(str(path)):
                            raise AdminError(409, {'error':'duplicate_source',
                                                   'source_id':other.get('source_id') or other.get('source')})
                    if row and (row.get('converting') or row.get('state') in ('learning', 'resuming')):
                        raise AdminError(409, {'error':'source_building'})
            if action == 'cancel_rebuild':
                self._discard_candidate(owner, row)
                with self.mutex:
                    self.persist()
                return _item(row, owner_id, kind)
            if action == 'delete':
                try:
                    self._discard_candidate(owner, row)
                    results = [self._purge_version(r, force) for r in [row, *retired]]
                    with self.mutex:
                        files.pop(key, None)
                        for old in retired:
                            if old in owner['retired']:
                                owner['retired'].remove(old)
                        self.persist()
                    return dict(deleted_source_id=source_id, scope_id=owner_id,
                                purged_jobs=sum(r[0] for r in results),
                                removed_files=sum(r[1] for r in results),
                                deferred_deletes=[p for r in results for p in r[2]])
                finally:
                    with self.mutex:
                        self.deleting_sources.discard((kind, owner_id, source_id))
                        if files.get(key) is row:
                            row.pop('cancelled', None)
                            self.persist()
            if row:
                self._discard_candidate(owner, row)
            # SQLite input is copied into bridge-owned storage before it is
            # scheduled.  The user path remains display/duplicate metadata,
            # while all conversion and purge operations use snapshot_path.
            # Only generated snapshot names are ours. Give a rebuild its own
            # directory entry so retiring either version cannot remove the other.
            if (path.parent == self.root.resolve() / "snapshots"
                    and re.fullmatch(r"[0-9a-f]{32}\.sqlite", path.name)):
                snapshot = path
                if row and path == _managed_snapshot_path(self.root, row):
                    snapshot = path.with_name(uuid4().hex + ".sqlite")
                    snapshot.hardlink_to(path)
            else:
                snapshot = _copy_sqlite_snapshot(self.root, path)
            now = time.time()
            sid = source_id or _new_id()
            target = dict(source_id=sid, source=sid, engine_id=None, db=uuid4().hex+'.sqlite',
                          name=body.get('name') or (row or {}).get('name') or path.name,
                          path=str(path), ready=False, converting=True, progress_pct=0,
                          profile_columns=bool(model_id), chat_model_id=model_id,
                          starter_done=not model_id, suggested_questions=[], retries=0,
                          created_at=(row or {}).get('created_at', now), updated_at=now,
                          project_id=owner['project_id'], state='received',
                          owner_kind=kind, owner_id=owner_id,
                          build_stage='building', is_candidate=bool(row),
                          snapshot_revision=_knowledge_revision(self.root, kind, owner_id))
            if snapshot is not None:
                target['snapshot_path'] = str(snapshot.relative_to(self.root))
            with self.mutex:
                if row:
                    row['pending_rebuild'] = target
                else:
                    files[sid] = row = target
                self.persist()
                result = _item(row, owner_id, kind)
                self.schedule(snapshot or path, target)
                return result

    def recover_admin_scopes(self):
        with self.mutex:
            for kind, owner_id, owner in self._owners():
                for row in owner['files'].values():
                    row.pop('cancelled', None)
                    if row.get('ready') and ('profile_columns' in row or kind != 'session'):
                        row['starter_done'] = True
                    candidate = row.get('pending_rebuild')
                    target = candidate or row
                    # A crash during the post-build phase must never promote a
                    # candidate merely because the engine job was done.  Keep
                    # E1 as the active row and let the monitor re-enter the
                    # description catch-up phase.
                    if candidate:
                        candidate.update(is_candidate=True, owner_kind=kind, owner_id=owner_id)
                        if candidate.get('cancelled'):
                            owner.setdefault('retired', []).append(row.pop('pending_rebuild'))
                            continue
                        if candidate.get('ready') or candidate.get('build_stage') in (
                                'applying_descriptions', 'validating', 'ready_to_swap'):
                            candidate.update(ready=False, build_stage='applying_descriptions')
                            continue
                    if target.get('ready') or target.get('error') or 'profile_columns' not in target:
                        continue
                    target['project_id'] = owner['project_id']
                    if target['profile_columns']:
                        target.update(state='paused', error_code='chat_model_required',
                                      converting=False, chat_model_id=None)
                    elif target.get('converting') or not target.get('job'):
                        target.update(converting=True, state='received')
                        self.schedule(_managed_snapshot_path(self.root, target) or Path(target['path']), target)
                    else:
                        target.update(state='learning', error_code=None)
            self.persist()

    def _description_catchup(self, kind, owner_id, row, target):
        """Apply canonical descriptions to a finished candidate without LLM safety checks."""
        from description_admin import apply_items
        from knowledge_store import list_descriptions
        def cancelled():
            return bool(target.get('cancelled') or row.get('cancelled') or
                        row.get('pending_rebuild') is not target)
        previous = [*target.get('baked_descriptions', []), *target.get('projected_descriptions', [])]
        for _ in range(3):
            if cancelled():
                return False
            target['build_stage'] = 'applying_descriptions'
            revision = _knowledge_revision(self.root, kind, owner_id)
            items = list_descriptions(self.root, kind, owner_id, row['source_id'])
            current = {(x['table_name'], x['column_name']) for x in items}
            prior = {(x['table_name'], x['column_name']): x for x in previous}
            deleted = [x for key, x in prior.items() if key not in current]
            if not apply_items(self, target, items, deleted=deleted, cancelled=cancelled):
                return False
            previous = target['projected_descriptions'] = items
            target['build_stage'] = 'validating'
            if cancelled():
                return False
            schema, _ = _inspect(self.root / target['db'])
            if not schema or schema != target.get('tables'):
                raise ValueError('candidate schema changed')
            if revision == _knowledge_revision(self.root, kind, owner_id):
                target.update(applied_revision=revision, build_stage='ready_to_swap')
                return True
        with self.mutex:
            if not cancelled():
                target.update(ready=False, error='knowledge changed during rebuild',
                              error_code='knowledge_revision_churn', build_stage='failed')
                self.persist()
        return False

    def monitor_admin_scopes(self):
        with self.mutex:
            owners = list(self._owners())
        for kind, owner_id, owner in owners:
            with self.mutex:
                rows = list(owner['files'].values())
                retired = list(owner.get('retired', []))
            for row in rows:
                target = row.get('pending_rebuild') or row
                if ('profile_columns' not in target or target.get('cancelled') or row.get('cancelled')
                        or target.get('converting') or target.get('error') or target.get('state') == 'paused'):
                    continue
                try:
                    if not target.get('ready') and target.get('build_stage') not in (
                            'applying_descriptions', 'validating', 'ready_to_swap'):
                        self.refresh(target)
                    if target is not row and target.get('build_stage') in (
                            'applying_descriptions', 'validating', 'ready_to_swap'):
                        # Network calls stay outside self.mutex.  The identity
                        # check below is the short atomic swap boundary.
                        if not self._description_catchup(kind, owner_id, row, target):
                            continue
                        with self.mutex:
                            current_revision = _knowledge_revision(self.root, kind, owner_id)
                            if (row.get('pending_rebuild') is not target or target.get('cancelled')
                                    or row.get('cancelled') or current_revision != target.get('applied_revision')):
                                continue
                            target.update(ready=True, is_candidate=False, state='ready')
                            target.pop('projected_descriptions', None)
                            target['build_stage'] = 'active'
                            target['updated_at'] = time.time()
                            old = {k: row.get(k) for k in (
                                'db', 'snapshot_path', 'engine_id', 'source_id', 'source')}
                            owner.setdefault('retired', []).append(old)
                            row.clear()
                            row.update(target)
                            row.pop('pending_rebuild', None)
                            self.persist()
                        continue
                    elif not target.get('starter_done') and target is row:
                        with self.state.activate(owner):
                            self.generation(row)
                except (httpx.HTTPError, KeyError, ValueError, sqlite3.Error, OSError):
                    if target is not row and target.get('build_stage') != 'building':
                        with self.mutex:
                            if row.get('pending_rebuild') is target and not target.get('cancelled'):
                                target.update(error='description catch-up failed', error_code='build_error',
                                              ready=False, build_stage='failed')
                                self.persist()
                    continue
            for old in retired:
                with self.mutex:
                    if not old.get('source_id') or self.pins.get(old.get('engine_id')):
                        continue
                with self._session_lock((kind, owner_id, old['source_id'])):
                    if old not in owner['retired']:
                        continue
                    try:
                        self._purge_version(old, bool(old.get('cancelled')))
                    except httpx.HTTPError:
                        continue
                    with self.mutex:
                        owner['retired'].remove(old)
                        self.persist()
