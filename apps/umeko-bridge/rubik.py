"""Shared data bridge and process entry points."""
import sys
import os

# Keep numerical libraries from reserving one thread arena per logical CPU.
# This module is imported by the frozen stdio/daemon entry point before any
# engine or third-party import, so the defaults must be set at module import.
for _thread_env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_thread_env, '1')

if sys.platform == 'win32' and not getattr(sys, 'frozen', False):
    import win_platform  # Frozen builds install this as a runtime hook.

os.environ['PYTHON_DOTENV_DISABLED'] = '1'
if (__name__ == '__main__' and os.environ.get('RUBIK_SHARED_MODE') == '1'
        and (len(sys.argv) == 1 or sys.argv[1] not in
             ('daemon', 'launch-daemon', 'engine', 'embed', 'number-provenance',
              '--sqlite-smoke', '--multiprocessing-fork'))):
    from slim_stdio import main
    raise SystemExit(main())

import json
import logging
import multiprocessing
from pathlib import Path
import random
import re
import contextvars
from contextlib import contextmanager, nullcontext
from weakref import WeakValueDictionary
from datetime import datetime
from cryptography.fernet import Fernet
from relay import Relay, bypass, validate_url
from concurrent.futures import ThreadPoolExecutor
import secrets
import socket
import subprocess
import threading
import time
from uuid import uuid4
from typing import NamedTuple

import httpx

RECEIVED = '已收到这份数据，马上开始学习。'
READY = '这份数据已经学好了，可以开始提问。'
READING = '正在读取这份数据：{pct}%'
LEARNING = '正在学习这份数据：{pct}%'
RESUMING = '上次没学完，正在接着学：{pct}%'
REBUILD = '正在为新版本重新整理数据：{pct}%'
WAITING = '正在为新版本重新整理数据，整理好后马上回答。'
START_ERROR = '数据功能暂时没能启动，请重新打开 Umeko 后再试。'
FILE_ERROR = '这个文件打不开，或者里面没有表格数据。请换一个没有设密码的 Excel 或 CSV 文件。'
BUILD_ERROR = '这份数据没能学完。请把文件重新拖进来，会从头再学一遍。'
SOURCE_ERROR = '没有找到这份数据，请先把文件拖进来。'
ASK_ERROR = '这个问题这次没能答出来，请换个说法再问一次。'
CLARIFY_ERROR = '之前的追问已经失效，请直接重新提问。'
EMPTY = '还没有添加数据，请先把 Excel 或 CSV 文件拖进来。'
BUSY = '正在准备数据功能，请稍候。'
BACKOFF = (10, 60, 300, 900)
STARTER_GRACE = 60


# Windows MAX_PATH includes the NUL.
HB_LAYOUT = 'v1'
MAX_HB_HOME_LENGTH = 259 - 162 - (len(HB_LAYOUT) + 1)
MAX_HOME_LENGTH = 259 - 154 - 1  # Reserve one extra knowledge version digit (v1..v99).
MAX_EXPORT_DIR_LENGTH = 259 - 59
MAX_WEIGHTS_LENGTH = 259 - 15
_PATH_LIMITS = {'RUBIK_HB_HOME': MAX_HB_HOME_LENGTH,
                'RUBIK_HOME': MAX_HOME_LENGTH, 'RUBIK_WEIGHTS': MAX_WEIGHTS_LENGTH,
                'RUBIK_EXPORT_DIR': MAX_EXPORT_DIR_LENGTH}

_EXPORT_FORBIDDEN = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_EXPORT_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {
    f"{prefix}{i}" for prefix in ("COM", "LPT") for i in range(1, 10)
}


def _utf16_units(value):
    """Return the Windows filename length in UTF-16 code units."""
    return len(value.encode('utf-16-le', errors='surrogatepass')) // 2


def export_filename(name, when=None, suffix=None):
    """Build a short, readable and collision-resistant result filename.

    The complete filename is capped at 55 UTF-16 code units.  ``suffix`` is
    injectable for deterministic tests, while production callers use a fresh
    four-hex nonce for same-second exports.
    """
    stem = Path(str(name or '')).stem
    stem = _EXPORT_FORBIDDEN.sub('_', stem)
    stem = stem.rstrip(' .') or '数据'
    if stem.upper().split('.')[0] in _EXPORT_RESERVED:
        stem = '_' + stem
    stamp = (when or datetime.now()).strftime('%Y%m%d_%H%M%S')
    nonce = (suffix or secrets.token_hex(2)).lower()[:4]
    tail = f'_结果_{stamp}_{nonce}.csv'
    # Keep the readable part, but reserve room for the fixed suffix in UTF-16
    # units rather than Python code points so astral characters are bounded.
    room = max(1, 55 - _utf16_units(tail))
    while _utf16_units(stem) > room:
        stem = stem[:-1]
    return stem + tail


def code_page():
    if os.name == 'nt':
        import ctypes
        return ctypes.windll.kernel32.GetACP()
    return None


def weights_path():
    return Path(os.environ.get('RUBIK_WEIGHTS', Path(sys.executable).parent/'weights'))


def checked_path(name, path):
    limit = _PATH_LIMITS[name]
    try:
        resolved = Path(path).resolve()
        length = len(str(resolved).encode('utf-16-le')) // 2
    except (OSError, RuntimeError, ValueError):
        print(f'{name}: cannot resolve path', file=sys.stderr, flush=True)
        return None
    if length > limit:
        reason = 'path too long'
    elif name != 'RUBIK_EXPORT_DIR' and not str(resolved).isascii() and (page := code_page()) not in (None, 65001):
        reason = f'non-ASCII path requires UTF-8, GetACP={page}'
    else:
        return resolved
    print(f'{name}: {reason}, length={length} limit={limit}', file=sys.stderr, flush=True)
    return None


def _set_child_path(env):
    if os.name == 'nt':
        root = os.environ['SystemRoot']
        env['PATH'] = os.pathsep.join((os.path.join(root, 'System32'), root))


class Homes(NamedTuple):
    root: Path
    hb_root: Path

    @property
    def profile(self):
        return self.hb_root / HB_LAYOUT

    def child_env(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith('RUBIK_CHAT_')}
        self.apply(env)
        _set_child_path(env)
        return env

    def apply(self, env):
        env.update(RUBIK_HOME=str(self.root), RUBIK_HB_HOME=str(self.hb_root),
                   USERPROFILE=str(self.profile), HOME=str(self.profile))


def resolve_homes():
    home = os.environ.get('RUBIK_HOME')
    if home is None:
        try:
            home = Path.home() / '.umeko-rubik'
        except (OSError, RuntimeError, ValueError):
            print('RUBIK_HOME: cannot resolve path', file=sys.stderr, flush=True)
            return None
    root = checked_path('RUBIK_HOME', home)
    if root is None:
        return None
    hb = os.environ.get('RUBIK_HB_HOME', '').strip()
    hb_root = checked_path('RUBIK_HB_HOME', hb or root / 'h')
    if hb_root is None or checked_path('RUBIK_WEIGHTS', weights_path()) is None:
        return None
    return Homes(root, hb_root)


def choose_port(preferred=None):
    for p in ([preferred] if preferred else []) + random.sample(range(30000, 40000), 64):
        with socket.socket() as s:
            try:
                s.bind(('127.0.0.1', p))
                return p
            except OSError:
                continue
    raise OSError('No loopback port available')


def save(path, value):
    tmp=path.with_name(f'.{path.name}.{os.getpid()}.{uuid4().hex}.tmp')
    try:
        tmp.write_text(json.dumps(value,ensure_ascii=False),encoding='utf8')
        for attempt in range(10):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                if attempt==9:
                    raise
                time.sleep(.02)
    finally:
        tmp.unlink(missing_ok=True)


class SessionState(dict):
    """Dict-compatible bridge state with per-thread session overlays.

    The legacy single-home view remains the base mapping.  Host-managed
    requests select a session through ``Bridge.session_scope`` and all legacy
    file/run/project lookups transparently resolve to that session's mapping.
    Session overlays are independent, allowing concurrent asks to wait on
    different model endpoints without swapping shared dictionaries.
    """
    _session_keys = frozenset(('files', 'runs', 'run_sources', 'project', 'retired'))

    def __init__(self, value=None):
        super().__init__(value or {})
        self._active = contextvars.ContextVar('rubik_session_state', default=None)

    def _target(self, key):
        active = self._active.get()
        if active is not None and key in self._session_keys:
            return active
        return self

    def __getitem__(self, key):
        target = self._target(key)
        if target is self:
            return super().__getitem__(key)
        return target[key]

    def __setitem__(self, key, value):
        target = self._target(key)
        if target is self:
            return super().__setitem__(key, value)
        target[key] = value

    def __delitem__(self, key):
        target = self._target(key)
        if target is self:
            return super().__delitem__(key)
        del target[key]

    def get(self, key, default=None):
        target = self._target(key)
        if target is self:
            return super().get(key, default)
        return target.get(key, default)

    def setdefault(self, key, default=None):
        target = self._target(key)
        if target is self:
            return super().setdefault(key, default)
        return target.setdefault(key, default)

    def pop(self, key, *args):
        target = self._target(key)
        if target is self:
            return super().pop(key, *args)
        return target.pop(key, *args)

    @contextmanager
    def activate(self, session):
        token = self._active.set(session)
        try:
            yield
        finally:
            self._active.reset(token)


def message(error):
    return error.get('message', str(error)) if isinstance(error, dict) else str(error)


def cancelling(job):
    return job['status']=='cancelling' or bool(job.get('cancelling'))


def blocking(job):
    return cancelling(job) or job['status'] in ('running','queued','pausing','paused')


def bind_services(services, chat, embedding):
    """Pause stale work and clear relay rows on engine restart.

    Chat credentials are rebound per session by the bridge after a fresh
    request. Updating every persisted row here would leak the first session's
    key into another session.
    """
    models = services.models
    shared = os.environ.get('RUBIK_SHARED_MODE') == '1'
    if not shared:
        # Preserve the standalone v0.1 contract. Shared mode deliberately
        # clears stale relay rows and rebinds them per session.
        for item in models.list_chat():
            models.update_chat(item.id, chat)
    else:
        with models.db.tx() as cur:
            cur.execute("UPDATE jobs SET status='paused' WHERE kind='source_build' "
                        "AND status IN ('queued','running','pausing')")
            cur.execute("DELETE FROM chat_models WHERE base_url LIKE ?", ('http://127.0.0.1:%/relay/%',))
    for item in models.list_embeddings():
        if item.is_active:
            if item.model != embedding['model'] or item.base_url != embedding['base_url']:
                for job in services.jobs.list(limit=-1):
                    if job['kind'] in ('source_build','embedding_rebuild') and job['status'] in (
                            'queued','running','pausing'):
                        services.jobs.pause(job['id'])
        elif item.model == embedding['model'] and item.base_url != embedding['base_url']:
            models.update_embedding(item.id, dict(base_url=embedding['base_url']))


from scope_admin import AdminMixin, _inspect, _managed_snapshot_path
from scope_query import QueryMixin


class Bridge(AdminMixin, QueryMixin):
    strict_source_chat_model = False

    def __init__(self, chat=None):
        self.chat = chat
        self.pending = {}
        self.endpoint_checks = 0
        self.homes = resolve_homes()
        self.children = []
        self.mutex = threading.RLock()
        self.started = threading.Event()
        self.available = threading.Event()
        self.failed = None
        self.http = None
        if self.homes is None:
            self.failed = START_ERROR
            self.started.set()
            self.available.set()
            return
        self.root = self.homes.root
        self.root.mkdir(parents=True, exist_ok=True)
        # Exclusive bridge.lock, before conversion threads are launched.
        for path in self.root.iterdir():
            if (path.match('*.sqlite.tmp*') or
                    re.fullmatch(r'[0-9a-f]{32}\.tmp(?:-journal|-wal|-shm)?', path.name)):
                try:
                    if path.is_file():
                        path.unlink(missing_ok=True)
                except OSError as exc:
                    print('temporary file cleanup deferred',type(exc).__name__,file=sys.stderr)
        self.path = self.root/'bridge.json'
        raw_state = json.loads(self.path.read_text('utf8')) if self.path.exists() else {
            'secret': Fernet.generate_key().decode('ascii'), 'files': {}, 'runs': {}, 'ports': {}}
        self.state = SessionState(raw_state)
        if re.fullmatch(r'[A-Za-z0-9_-]{43}',self.state['secret']):
            self.state['secret']+='='
        self.relay=None
        self.url = None
        self.chat_gate=threading.RLock()
        self.rebound = {}
        self.model_lock = threading.RLock()
        self.session_locks = WeakValueDictionary()
        self.deleting_sessions = set()
        self.chat_model_id=None
        self.chat_models={}
        self._chat_model_active = contextvars.ContextVar('rubik_chat_model_id', default=None)
        self.strict_source_chat_model = (os.environ.get('RUBIK_STRICT_SOURCE_CHAT_MODEL') == '1'
                                         or os.environ.get('RUBIK_SHARED_MODE') == '1')
        self.engine_version=None
        self.state.setdefault('retired',[])
        self.state.setdefault('run_sources',{})
        self.state.setdefault('sessions',{})
        self.state.setdefault('delete_retries',[])
        self.pins = {}
        logging.getLogger('httpx').setLevel(logging.WARNING)
        self.http = httpx.Client(trust_env=False, timeout=180)
        self.token = secrets.token_urlsafe(32)
        self.closing = threading.Event()
        self.importing = set()
        self.document_imports = 0
        # Excel decoding is Python-heavy. Bound competing decoders so the
        # daemon can continue servicing health and MCP requests during imports.
        self.conversions = threading.BoundedSemaphore(2)
        self.worker = self.boot = None
        self.role_children = {}
        groups = [self.state, *self.state['sessions'].values()]
        for row in (r for group in groups for r in group['files'].values()):
            row.setdefault('engine_id',row.get('source'))
            if row.get('error') and row['error'] not in (FILE_ERROR,BUILD_ERROR):
                row['error'] = BUILD_ERROR if row.get('job') else FILE_ERROR
            row.setdefault('ready',row.get('line')==READY)
            row.setdefault('starter_done',False)
            row.setdefault('suggested_questions',[])
            row.setdefault('progress_pct',100 if row['ready'] else (0 if row.get('converting') else 30))
            if not row['ready'] and row.get('job'):
                row['resumed'] = True
        self.deleting_sources = set()
        self.state.setdefault('scopes', {})
        self.collect_old(detached_only=True)
        self.persist()

    def persist(self):
        with self.mutex:
            save(self.path, self.state)

    def _session_lock(self, session_id):
        # Owners and waiters retain the same lock until the last one exits.
        with self.mutex:
            return self.session_locks.setdefault(session_id, threading.RLock())

    def session_scope(self, session_id):
        """Bind a host-managed session to the current async/thread context."""
        if not session_id:
            return nullcontext()
        with self.mutex:
            session = self.state.get('sessions', {}).get(session_id)
            if session is None:
                raise ValueError('unknown session')
            if session_id in self.deleting_sessions or session.get('deleting'):
                raise RuntimeError('session is being deleted')
            session.setdefault('files', {})
            session.setdefault('runs', {})
            session.setdefault('run_sources', {})
            session.setdefault('retired', [])
            session.setdefault('project_id', session.get('project_id'))
        return self.state.activate(session)

    def register_session(self, session_id, *, export_dir=None):
        """Create the token-free persistent session envelope.

        Registration is allowed while the shared bridge is dormant.  The
        first authenticated tool call binds credentials and materializes the
        engine project, so no chat key is needed in the admin request.
        """
        with self.mutex:
            sessions=self.state.setdefault('sessions',{})
            session=sessions.setdefault(session_id,{})
            session['session_id'] = session_id
            session.setdefault('files',{})
            session.setdefault('runs',{})
            session.setdefault('run_sources',{})
            session.setdefault('retired',[])
            session.setdefault('project_id', session.get('project'))
            if session['project_id']:
                session['project'] = session['project_id']
            return session

    def owner_project(self, kind, owner_id):
        """Serialize project allocation per owner without blocking other sessions."""
        session = kind == 'session'
        lock_key = owner_id if session else 'scope:' + owner_id
        with self._session_lock(lock_key):
            with self.mutex:
                if session:
                    owner = self.state['sessions'][owner_id]
                else:
                    owner = self.state.setdefault('scopes', {}).setdefault(owner_id, dict(
                        scope_id=owner_id, kind=kind, project_id=None, files={}, retired=[], past_sources=[]))
                if owner.get('project_id'):
                    return owner['project_id']
            project = self.api('/projects', {'name': kind.title() + '-' + owner_id})['id']
            with self.mutex:
                owner['project_id'] = project
                if session:
                    owner['project'] = project
                self.persist()
            return project

    def _ensure_project(self):
        project = self.state.get('project')
        if project or not getattr(self, 'url', None):
            return project
        project = self.api('/projects', {'name':'Cowork'})['id']
        self.state['project'] = project
        active = self.state._active.get()
        if active is not None:
            active['project_id'] = project
        self.persist()
        return project

    def ensure_session_project(self, session_id):
        with self.session_scope(session_id):
            self.started.wait(180)
            return self.owner_project('session', session_id)

    @contextmanager
    def chat_model_scope(self, model_id):
        token = self._chat_model_active.set(model_id)
        try:
            yield
        finally:
            self._chat_model_active.reset(token)

    def active_chat_model_id(self):
        return self._chat_model_active.get() or (None if self.strict_source_chat_model else self.chat_model_id)

    def rebind_session_chat(self, session_id, model_id):
        """Bind a reconnecting session's persisted sources to a fresh route."""
        if not model_id or not session_id:
            return
        with self._session_lock(session_id):
            with self.mutex:
                session = self.state.get('sessions', {}).get(session_id)
                rows = list((session or {}).get('files', {}).items())
                if self.rebound.get(session_id) == model_id:
                    return
                first = session_id not in self.rebound
            for key, row in rows:
                with self.mutex:
                    current = (self.state.get('sessions', {}).get(session_id, {})
                               .get('files', {}).get(key))
                if current is not row or 'profile_columns' in row:
                    continue
                sid = row.get('engine_id')
                if row.get('converting'):
                    with self.mutex:
                        if (self.state.get('sessions', {}).get(session_id, {})
                                .get('files', {}).get(key)) is row:
                            row['chat_model_id'] = model_id
                    continue
                if not sid:
                    continue
                self.api('/sources/'+sid+'/options', {'chat_model_id':model_id}, 'PATCH')
                with self.mutex:
                    if (self.state.get('sessions', {}).get(session_id, {})
                            .get('files', {}).get(key)) is row:
                        row['chat_model_id'] = model_id
            with self.mutex:
                if session is not None and self.state["sessions"].get(session_id) is session:
                    self.rebound[session_id] = model_id
                    if first:
                        with self.session_scope(session_id):
                            for _, row in rows:
                                if row.get('converting') and 'profile_columns' not in row:
                                    self.schedule(_managed_snapshot_path(self.root, row) or Path(row['path']), row)
                    self.persist()
            if any(row.get('replace_job') for _, row in rows):
                self.replace_builds(only=session_id)

    def delete_session(self, session_id):
        """Serialize purge with same-session rebinds and clear its guard."""
        with self._session_lock(session_id):
            with self.mutex:
                if session_id in self.deleting_sessions:
                    return dict(deleted_sources=0, purged_runs=0, purged_jobs=0,
                                purged_diagnoses=0, removed_files=0, deferred_deletes=[])
                self.deleting_sessions.add(session_id)
                self.rebound.pop(session_id, None)
            try:
                return self._delete_session(session_id)
            finally:
                with self.mutex:
                    self.deleting_sessions.discard(session_id)

    def _delete_session(self, session_id):
        """Purge a host-managed session and its engine/data artifacts.

        Engine-side history deletion is authoritative.  Local SQLite and
        export paths are removed after the API call, with locked paths queued
        for the normal retirement collector.
        """
        with self._session_lock(session_id):
            with self.mutex:
                session = self.state.get('sessions', {}).get(session_id)
                session = session or {}
                files = session.setdefault('files', {})
                for row in list(files.values()):
                    row['cancelled'] = True
                    candidate = row.get('pending_rebuild')
                    if candidate:
                        candidate['cancelled'] = True
                        session.setdefault('retired', []).append(candidate)
                source_ids = {r.get('engine_id') or r.get('source') for r in files.values()
                              if r.get('engine_id') or r.get('source')}
                source_ids.update(r.get('engine_id') for r in session.setdefault('retired', [])
                                  if r.get('engine_id'))
                project_id = session.get('project_id')
                run_ids = set(session.setdefault('runs',{}))
                source_ids.update(session.get('past_sources', []))
            result = dict(deleted_sources=len(source_ids), purged_runs=len(run_ids),
                          purged_jobs=0, purged_diagnoses=0, removed_files=0, deferred_deletes=[])
            # A pure-document session has no SQL project.  Purge its bridge
            # container and staged short-path files independently so Global
            # and Project knowledge remains untouched.
            from knowledge_store import mark_deleting, purge_owner
            container_ids = mark_deleting(self.root, 'session', session_id)
            docs_deferred = []
            if container_ids or project_id:
                if not self.started.wait(15) or self.failed or not getattr(self, 'url', None):
                    raise RuntimeError(START_ERROR)
            for container_id in container_ids:
                try:
                    self.api('/document-containers/' + container_id, method='DELETE')
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code != 404:
                        raise
                docs = (self.root / 'docs' / container_id).resolve()
                if self.root.resolve() not in docs.parents:
                    raise ValueError('Unexpected document staging path')
                try:
                    if docs.exists():
                        import shutil
                        shutil.rmtree(docs)
                        result['removed_files'] += 1
                except OSError:
                    docs_deferred.append(str(docs))
            if project_id:
                payload = {'extra_source_ids': sorted(source_ids)}
                result.update(self.api('/projects/'+project_id+'?purge_history=true', payload, 'DELETE'))
            elif source_ids:
                raise RuntimeError('Source project unavailable')
            purge_owner(self.root, 'session', session_id)
            deferred = docs_deferred + list(result.get('deferred_deletes', []))
            for row in [*files.values(), *session.get('retired', [])]:
                if not row.get('db'):
                    continue
                path = (self.root / row['db']).resolve()
                if path.parent != self.root or path.suffix != '.sqlite':
                    raise ValueError('Unexpected database path')
                try:
                    path.unlink(missing_ok=True)
                    result['removed_files'] += 1
                except OSError:
                    with self.mutex:
                        self.state['retired'].append(dict(
                            key='', db=row['db'], snapshot_path=row.get('snapshot_path'),
                            detached=True, session_deleted=True))
                    deferred.append(str(path))
                snapshot = _managed_snapshot_path(self.root, row)
                if snapshot is not None:
                    try:
                        snapshot.unlink(missing_ok=True)
                        result['removed_files'] += 1
                    except OSError:
                        deferred.append(str(snapshot))
            history = self.root/'history'/(session_id+'.jsonl')
            try:
                history.unlink(missing_ok=True)
            except OSError:
                deferred.append(str(history))
            export = self.root/'exports'/session_id
            try:
                if export.exists():
                    import shutil
                    shutil.rmtree(export)
                    result['removed_files'] += 1
            except OSError:
                deferred.append(str(export))
            with self.mutex:
                for row in session.get('retired', []):
                    row['session_deleted'] = True
                if deferred:
                    self.state.setdefault('delete_retries', []).extend(
                        p for p in deferred if p not in self.state.get('delete_retries', []))
                    result['deferred_deletes'] = deferred
                self.state.get('sessions', {}).pop(session_id, None)
                self.persist()
            return result

    def launch(self, role, args, check, preferred=None, bootstrap=None):
        port = choose_port(preferred)
        command = [sys.executable]
        if not getattr(sys, 'frozen', False):
            command.append(str(Path(__file__).resolve()))
        env = self.homes.child_env()
        # Invoke the real interpreter, not the Windows venv redirector.
        # The Popen handle then belongs to the actual worker.
        if os.name=='nt' and not getattr(sys,'frozen',False) and sys.prefix!=sys.base_prefix:
            command[0]=sys._base_executable
            env['PYTHONPATH']=os.pathsep.join(sys.path)
        if role == 'engine':
            env.update(RUBIK_API_TOKEN=self.token, RUBIK_SECRET_KEY=self.state['secret'],
                       RUBIK_DATA_DIR=str(self.root/'data'), RUBIK_PORT=str(port))
            for key, value in dict(DISABLE_STARTUP_WARM='1', KNOWLEDGE_CACHE_BUDGET_BYTES='134217728',
                                   KNOWLEDGE_CACHE_IDLE_S='300', KNOWLEDGE_CACHE_CAPACITY='4',
                                   QUERY_EMBED_TIMEOUT_S='15').items():
                env.setdefault('RUBIK_' + key, value)
            if self.strict_source_chat_model:
                env.update(RUBIK_SHARED_MODE='1', RUBIK_STRICT_SOURCE_CHAT_MODEL='1',
                           RUBIK_DISABLE_ASSIST_BACKFILL='1')
        started = time.perf_counter()
        proc = subprocess.Popen(command + [role, str(port), *args, str(self.root)], env=bypass(env), cwd=self.root,
                                stdin=subprocess.PIPE if bootstrap else subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        with self.mutex:
            if self.closing.is_set():
                proc.terminate()
                proc.wait()
                raise InterruptedError
            self.children.append(proc)
            self.role_children[role] = proc
        if bootstrap:
            # Send only local entries over an anonymous pipe. EOF without a
            # complete message must fail startup rather than run stale work.
            with proc.stdin as pipe:
                pipe.write(json.dumps(bootstrap()).encode('utf8'))
        url = f'http://127.0.0.1:{port}/v1'
        while time.perf_counter() - started < 180 and proc.poll() is None and not self.closing.is_set():
            try:
                resp = self.http.get(url+check, timeout=2)
                if resp.is_success:
                    print(f'{role} pid={proc.pid} ready_s={time.perf_counter()-started:.3f}',
                          file=sys.stderr, flush=True)
                    return url, resp.json(), port
            except httpx.TransportError:
                pass
            time.sleep(.1)
        raise RuntimeError(f'{role} did not start ({proc.poll()})')

    def api(self, path, data=None, method=None):
        verb = method or ('GET' if data is None else 'POST')
        for delay in (0,.5,1,2):
            if self.closing.wait(delay):
                raise InterruptedError
            try:
                if verb=='PATCH' and data and data.get('verify_endpoint'):
                    self.endpoint_checks += 1
                resp = self.http.request(verb, self.url+path, headers=self.headers, json=data)
                resp.raise_for_status()
                return resp.json() if resp.content else None
            except (httpx.ConnectError,httpx.ConnectTimeout):
                if delay==2:
                    raise
            except httpx.HTTPStatusError as exc:
                if verb!='GET' or exc.response.status_code<500 or delay==2:
                    raise
            except httpx.TransportError:
                if verb!='GET' or delay==2:
                    raise

    def begin(self):
        if self.failed:
            return
        self.boot = threading.Thread(target=self.start, daemon=True)
        self.boot.start()

    def start(self):
        try:
            if not self.strict_source_chat_model:
                self.chat = self.chat or tuple(os.environ['RUBIK_CHAT_'+k] for k in ('URL','KEY','MODEL'))
                validate_url(self.chat[0])
            self.relay = Relay(self.root, preferred=self.state['ports'].get('relay'),
                               secret=self.state['secret'])
            chat = None if self.strict_source_chat_model else self.relay.entry(self.chat)
            weights = weights_path().resolve()
            name = os.environ.get('RUBIK_EMBED_MODEL', 'bge-small-zh-v1.5')
            ports = self.state['ports']
            ep = choose_port(ports.get(name))
            hp = choose_port()
            while hp == ep:
                hp = choose_port()
            with ThreadPoolExecutor(max_workers=2) as pool:
                from persisted import persisted_embedding
                dimension = persisted_embedding(self.root, self.state['secret'], name,
                                                self.relay.embed_endpoint(), self.relay.embed_token)
                if not dimension or self.state.get('rebuild'):
                    _, info, ports[name] = self.launch('embed', [str(weights), name], '/models', ep)
                    self.relay.attach_embed(self.role_children['embed'], port=ports[name], name=name)
                    dimension = None
                def wake_embed():
                    result = self.launch('embed', [str(weights), name], '/models', ports.get(name))
                    self.relay.attach_embed(self.role_children.get('embed'), port=result[-1], name=name)
                    return self.role_children.get('embed'), result[-1]
                self.relay.set_embed_launcher(wake_embed, name=name)
                def bootstrap():
                    # Keep the engine pointed at the authenticated relay.  The
                    # worker remains a separate process and the relay owns its
                    # wake/sleep lifecycle.
                    return dict(chat=chat, embedding=dict(model=name,
                        base_url=self.relay.embed_endpoint(name),
                        api_key=self.relay.embed_token))
                engine = pool.submit(self.launch, 'engine', ['--bind-services'], '/health', hp, bootstrap)
                self.url, health, _ = engine.result()
                self.engine_version=health['version']
            self.relay.set_embed_busy_checker(self._embed_busy)
            ports['relay'] = self.relay.port
            self.persist()
            self.headers = {'Authorization':'Bearer '+self.token}
            if not self.strict_source_chat_model:
                self.configure_chat()
                for row in list(self.state['files'].values()):
                    if row.get('converting'):
                        self.schedule(_managed_snapshot_path(self.root, row) or Path(row['path']), row)
            if not dimension:
                self.activate(name, self.relay.embed_endpoint(name), info['data'][0]['dimensions'])
            with self.mutex:
                self.state.pop('rebuild', None)
                self.persist()
                self.available.set()
                self.recover_admin_scopes()
                self.started.set()
            self.worker = threading.Thread(target=self.monitor, daemon=True)
            self.worker.start()
        except Exception as exc:
            if self.closing.is_set():
                return
            with self.mutex:
                self.failed = START_ERROR
            self.close()
            print('background startup failed', type(exc).__name__, file=sys.stderr)

    def _embed_busy(self):
        """Cheap relay callback preventing unload during engine work."""
        if getattr(self, 'document_imports', 0):
            return True
        if not getattr(self, 'url', None) or self.closing.is_set():
            return True
        try:
            jobs = self.api('/jobs?limit=-1')
            return any(j.get('kind') in ('source_build', 'embedding_rebuild') and
                       j.get('status') in ('queued','running','pausing')
                       for j in jobs)
        except Exception:
            return True

    def ensure_chat_model(self, settings=None):
        url,key,model=settings or self.chat or tuple(os.environ['RUBIK_CHAT_'+k] for k in ('URL','KEY','MODEL'))
        if not all((url, key, model)):
            raise ValueError('chat settings are required')
        with self.model_lock:
            settings = (url, key, model)
            chat = self.relay.entry(settings)
            route = chat['base_url']
            if route not in self.chat_models:
                self.chat_models[route] = self.api('/chat-models', chat)['id']
                if len(self.chat_models) > 128:
                    self.chat_models.pop(next(iter(self.chat_models)))
            model_id = self.chat_models[route]
            if not self.strict_source_chat_model:
                self.chat = settings
                self.chat_model_id = model_id
            return model_id

    def configure_chat(self, settings=None):
        model_id = self.ensure_chat_model(settings)
        if 'project' not in self.state and not self.state.get('sessions'):
            self.state['project'] = self.api('/projects', {'name':'Cowork'})['id']
            self.persist()
        return model_id

    def track_rebuild(self, job_id):
        url = '/jobs/'+job_id
        while not self.closing.is_set():
            job = self.api(url)
            with self.mutex:
                item = self.state.get('rebuild', {})
                before = item.get('pct',0) if item.get('id')==job_id else 0
                pct = max(before, min(99,int(job.get('progress') or 0)))
                if item.get('id')!=job_id or before!=pct:
                    self.state['rebuild'] = dict(id=job_id,pct=pct)
                    self.persist()
            status = job['status']
            if cancelling(job) or status=='cancelled':
                return False
            if status=='done':
                print('embedding_rebuild',job_id,'done',flush=True,file=sys.stderr)
                return True
            if status=='paused' or (status=='failed' and job.get('resumable')):
                self.api(url+'/resume',{})
            elif status=='failed':
                raise RuntimeError(START_ERROR)
            self.closing.wait(.4)
        raise InterruptedError

    def unfinished(self):
        return [j for j in self.api('/jobs?limit=-1')
                if j['kind'] in ('embedding_rebuild','source_build','public_knowledge') and
                (blocking(j) or (j['status']=='failed' and j.get('resumable')))]

    def _all_file_rows(self, *, rebound_only=False):
        """Return stable session/key/row triples for recovery bookkeeping."""
        rows = [] if rebound_only else [
            (None, key, row) for key, row in dict.get(self.state, 'files', {}).items()]
        for session_id, session in self.state.get('sessions', {}).items():
            if rebound_only and session_id not in self.rebound:
                continue
            rows.extend((session_id, key, row)
                        for key, row in session.get('files', {}).items())
        for scope_id, owner in self.state.get('scopes', {}).items():
            rows.extend((scope_id, key, row) for key, row in owner['files'].items()
                        if row.get('state') != 'paused')
        return rows

    def cancel_incompatible(self, jobs, *, keep=None):
        # Write intent first. After a crash the old job may already be
        # cancelled, or the replacement may already exist in the engine.
        while jobs:
            with self.mutex:
                for _, _, row in self._all_file_rows():
                    for job in jobs:
                        if job['kind']=='source_build' and row.get('engine_id')==job['target_id']:
                            row['replace_job'] = job['id']
                            break
                self.persist()
            for job in jobs:
                if not cancelling(job):
                    self.api('/jobs/'+job['id']+'/cancel', {})
            jobs = [j for j in self.unfinished() if j['id']!=keep]
            if jobs and self.closing.wait(.25):
                raise InterruptedError

    def replace_builds(self, *, only=None):
        with self.mutex:
            snapshot = self._all_file_rows(rebound_only=self.strict_source_chat_model)
        for session_id, key, row in snapshot:
            if only is not None and only != session_id:
                continue
            if not row.get('replace_job'):
                continue
            sid = row['engine_id']
            # Newest first, including jobs which finished during a restart.
            latest = next((j for j in self.api('/jobs?kind=source_build&limit=-1')
                           if j['target_id']==sid), None)
            # A restart before cancel can also make the original port usable
            # again. In that case the original job has already resumed.
            if not latest or latest['status'] in ('failed','cancelled'):
                job_id = self.submit_build('/sources/'+sid+'/rebuild', {})['job_id']
            else:
                job_id = latest['id']
            with self.mutex:
                current = (self.state.get('sessions', {}).get(session_id, {}).get('files', {}).get(key)
                           if session_id else self.state['files'].get(key))
                if current is not row and session_id:
                    current = self.state.get('scopes', {}).get(session_id, {}).get('files', {}).get(key)
                if current is not row:
                    continue
                row.update(job=job_id, ready=False, resumed=True, retries=0, starter_retries=0,
                           starter_done=False, suggested_questions=[])
                for k in ('replace_job','error','retry_at','starter','sent_at','awaiting_refresh','none_sent','none_since'):
                    row.pop(k, None)
                self.persist()

    def rebuilding(self, job_id=None):
        with self.mutex:
            self.state['rebuild'] = dict(id=job_id, pct=0)
            self.started.set()

    def activate(self, name, local, dimension, *, remaining=3):
        # Share one reactivation budget across resumed and newly created jobs.
        def retry():
            if remaining <= 0:
                raise RuntimeError(START_ERROR)
            return remaining - 1

        def models():
            return [m for m in self.api('/embeddings') if m['model']==name]

        entries = models()
        embed_key = getattr(self.relay, 'embed_token', None)
        jobs = self.unfinished()
        active = next((m for m in entries if m['is_active']), None)
        candidates = [m for m in entries if not m['is_active']]
        # bind_services has already moved inactive entries, including the
        # exact target of an interrupted activation. Preserve its checkpoint.
        pending = next((j for j in jobs if j['kind']=='embedding_rebuild' and
                        any(m['id']==j['target_id'] and m['base_url']==local for m in entries)), None)
        if pending:
            others = [j for j in jobs if j['id']!=pending['id']]
            if cancelling(pending) or (pending['status']=='failed' and any(map(blocking,others))):
                # A cancelled or blocked target must go through fresh activation.
                active = pending = None
            else:
                self.rebuilding(pending['id'])
                self.cancel_incompatible(others, keep=pending['id'])
                if self.track_rebuild(pending['id']) is False:
                    remaining = retry()
                    jobs = self.unfinished()
                    active = pending = None
        if not pending:
            if active and active['base_url']!=local:
                try:
                        patch = dict(base_url=local, verify_endpoint=True)
                        if embed_key:
                            patch['api_key'] = embed_key
                        self.api('/embeddings/'+active['id'], patch, 'PATCH')
                except httpx.HTTPStatusError as exc:
                    if (exc.response.status_code!=400 or
                            exc.response.json().get('error',{}).get('code')!='validation_error'):
                        raise
                    active = None
            if not active:
                rebuild = self.api('/embeddings/activation-preflight')['has_knowledge']
                if rebuild:
                    self.rebuilding()
                self.cancel_incompatible(jobs)
                if candidates:
                    target = candidates[0]
                    if target['base_url']!=local:
                        patch = dict(base_url=local)
                        if embed_key:
                            patch['api_key'] = embed_key
                        self.api('/embeddings/'+target['id'], patch, 'PATCH')
                else:
                    target = self.api('/embeddings',dict(name=name,model=name,base_url=local,
                                                         api_key=embed_key or 'local',dimension=dimension))
                result = self.api('/embeddings/'+target['id']+'/activate',dict(rebuild=rebuild))
                if result.get('job_id') and self.track_rebuild(result['job_id']) is False:
                    self.cancel_incompatible(self.unfinished())
                    return self.activate(name, local, dimension, remaining=retry())
            else:
                for job in jobs:
                    if (not self.strict_source_chat_model and job['status']=='paused'
                            and job['kind']=='source_build' and not cancelling(job)):
                        self.api('/jobs/'+job['id']+'/resume', {})
        for entry in models():
            if not entry['is_active']:
                try:
                    self.api('/embeddings/'+entry['id'], method='DELETE')
                except httpx.HTTPStatusError as exc:
                    if (exc.response.status_code!=409 or
                            exc.response.json().get('error',{}).get('code')!='job_dependency'):
                        raise
        self.replace_builds()

    def close(self):
        with self.mutex:
            if self.http is None:
                return
            self.closing.set()
            for child in self.children:
                if child.poll() is None:
                    child.terminate()
                child.wait()
            self.children.clear()
            self.role_children.clear()
            if self.relay:
                self.relay.close()
                self.relay = None
            self.http.close()
            self.http = None
            self.started.set()
            self.available.set()
            threads = (self.boot,self.worker,*self.importing)
        for thread in threads:
            if thread and thread is not threading.current_thread():
                thread.join(timeout=.3)
        self.collect_old(detached_only=True)

    def line(self, row):
        if row.get('state') == 'paused':
            return '学习已暂停，请配置对话模型后重新构建。'
        if self.failed or row.get('error'):
            return self.failed or row['error']
        if self.state.get('rebuild') and not self.available.is_set() and not row.get('converting'):
            return REBUILD.format(pct=self.state.get('rebuild',{}).get('pct',0))
        if row.get('ready'):
            questions = row.get('suggested_questions',[])
            return READY + ('\n可以试着问：\n'+'\n'.join(questions) if questions else '')
        pct = row['progress_pct']
        if row.get('converting'):
            return READING.format(pct=pct) if row.get('reading') else RECEIVED
        return (RESUMING if row.get('resumed') else LEARNING).format(pct=pct)

    def status(self, source):
        self.started.wait()
        with self.mutex:
            if self.failed:
                return self.failed
            try:
                return self.line(self.select(source)) if self.state['files'] else EMPTY
            except ValueError:
                return SOURCE_ERROR

    def add(self, path):
        self.started.wait()
        if self.failed:
            return self.failed
        self._ensure_project()
        try:
            file = Path(path).resolve(strict=True)
        except (OSError,ValueError):
            return FILE_ERROR
        key = os.path.normcase(str(file))
        with self.mutex:
            if self.failed or self.closing.is_set():
                return START_ERROR
            files = self.state['files']
            key = next((k for k, r in files.items() if r.get('path') and
                        os.path.normcase(r['path']) == key), key)
            old = files.get(key, {})
            if old and not old.get('ready') and not old.get('error'):
                return self.line(old)
            if old.get('db'):
                self.state['retired'].append(dict(db=old['db'], engine_id=old.get('engine_id'),
                                                  snapshot_path=old.get('snapshot_path'), key=key))
            row = dict(source=old.get('source'), name=file.name, path=str(file),
                       db=uuid4().hex+'.sqlite', progress_pct=0,
                       chat_model_id=self.active_chat_model_id(),
                       ready=False, starter_done=False, suggested_questions=[],
                       converting=True, retries=0, starter_retries=0)
            if self.strict_source_chat_model:
                row.update(source_id=old.get('source_id') or old.get('source') or 'src_'+uuid4().hex[:16],
                           created_at=time.time(), updated_at=time.time())
            files.pop(key, None)
            files[key] = row
            self.persist()
            self.schedule(file, row)
        return RECEIVED

    def schedule(self, file, row):
        context = contextvars.copy_context()
        thread = threading.Thread(target=context.run,
                                  args=(self.import_file, file, row), daemon=True)
        with self.mutex:
            self.importing.add(thread)
        thread.start()

    def import_file(self, file, row):
        def progress(current, total):
            if self.closing.is_set():
                raise InterruptedError
            pct = int(30*current/total)
            with self.mutex:
                if not row.get('reading') or pct > row['progress_pct']:
                    row.update(reading=True,progress_pct=max(row['progress_pct'],pct))
                    self.persist()
        converted=False
        try:
            from ingest import convert
            sqlite = self.root / row['db']
            start = time.perf_counter()
            with self.conversions:
                if self.closing.is_set():
                    return
                tables = convert(file, sqlite, progress)
            converted=True
            if row.get('cancelled'):
                self._purge_version(row, True)
                return
            schema, total = _inspect(sqlite)
            with self.mutex:
                row.update(tables=schema, row_count_total=total, updated_at=time.time())
                self.persist()
            seconds = time.perf_counter()-start
            print(f'import_s={seconds:.3f} tables={len(tables)}', file=sys.stderr)
            self.available.wait()
            if self.failed or self.closing.is_set():
                return
            if row.get('cancelled'):
                self._purge_version(row, True)
                return
            profile = row.get('profile_columns', True)
            chat_model_id = (row.get('chat_model_id') or self.active_chat_model_id()) if profile else None
            if profile and self.strict_source_chat_model and not chat_model_id:
                raise RuntimeError('source chat model is not rebound')
            build_options = {'allowlist':[],'profile_columns':profile,
                             'chat_model_id':chat_model_id}
            # Scope-owned descriptions are submitted as inline canonical
            # metadata.  The helper filters dropped columns against this exact
            # SQLite schema before the engine starts, so reconciliation never
            # invokes a model merely to rename stale columns.
            unmatched = []
            if row.get('owner_kind') and row.get('owner_id'):
                from scope_admin import _description_documents
                metadata, unmatched = _description_documents(
                    self.root, row['owner_kind'], row['owner_id'], row['source_id'], schema)
                if metadata['tables']:
                    build_options['metadata'] = metadata
                row['baked_descriptions'] = [
                    dict(table_name=t['relation'], column_name=column)
                    for t in metadata['tables']
                    for column in ([''] if t.get('description') else []) +
                                  [c['name'] for c in t['columns']]]
            # SQLite paths are immutable. Keep a logical ID across physical versions.
            job = self.submit_build('/sources', dict(project_id=row.get('project_id') or self.state['project'],
                kind='sqlite',name=row['name'],connection={'path':str(sqlite)},
                options=build_options))
            sid = job['source']['id']
            with self.mutex:
                cancelled = row.get('cancelled')
                if not cancelled:
                    row.update(state='learning', source=row.get('source') or sid, engine_id=sid, job=job['job_id'], total=len(tables),
                           chat_model_id=chat_model_id,
                           converting=False, progress_pct=max(row['progress_pct'],30),
                           import_seconds=seconds)
                    if unmatched:
                        from scope_admin import _record_unmatched
                        _record_unmatched(self.root, sid, unmatched)
                    self.persist()
            if cancelled:
                self._purge_version(dict(engine_id=sid, db=row['db'], snapshot_path=row.get('snapshot_path')), True)
        except Exception as exc:
            print('import failed',type(exc).__name__,file=sys.stderr)
            with self.mutex:
                if not self.closing.is_set():
                    row.update(converting=False,error=BUILD_ERROR if converted else FILE_ERROR,
                               error_code='build_error' if converted else 'file_error')
                    self.persist()
        finally:
            with self.mutex:
                self.importing.discard(threading.current_thread())

    def submit_build(self, path, body):
        while not self.closing.is_set():
            try:
                return self.api(path,body)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code!=409 or exc.response.json().get('error',{}).get('code')!='job_active':
                    raise
            while not self.closing.wait(1):
                jobs=self.api('/jobs?limit=-1')
                if not any(map(blocking,jobs)):
                    break
        raise InterruptedError

    def collect_old(self, *, detached_only=False):
        # Retry locked knowledge/SQLite artifacts recorded by a session purge.
        with self.mutex:
            retry_paths = list(self.state.get('delete_retries', []))
        for raw in retry_paths:
            path = (self.root / raw).resolve()
            if self.root.resolve() not in path.parents:
                continue
            try:
                if path.is_dir():
                    import shutil
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
            except OSError:
                continue
            with self.mutex:
                retries = self.state.setdefault('delete_retries', [])
                if raw in retries:
                    retries.remove(raw)
                self.persist()
        with self.mutex:
            pending=list(self.state['retired'])
        for old in pending:
            def defer(reason):
                if old.get('reason')!=reason:
                    print('retire deferred',reason,file=sys.stderr)
                    old['reason']=reason
            sid=old.get('engine_id')
            if detached_only and not old.get('detached'):
                continue
            if not detached_only and old.get('unlink_at',0)>time.time():
                continue
            with self.mutex:
                if 'key' not in old:
                    continue
                current=self.state['files'].get(old['key'],{})
                if (not old.get('session_deleted') and
                        (not current.get('ready') or self.pins.get(sid) or old['db']==current.get('db'))):
                    continue
            try:
                if sid and not old.get('detached'):
                    try:
                        info=self.api('/sources/'+sid)
                        if ((info.get('assist') or {}).get('generation') or {}).get('status') in ('running','queued'):
                            defer('generation')
                            continue
                        # The engine also guards active exports and retained auxiliary scopes.
                        self.api('/sources/'+sid,method='DELETE')
                    except httpx.HTTPStatusError as exc:
                        if exc.response.status_code!=404:
                            defer('engine '+str(exc.response.status_code))
                            continue
                # A Windows SQLite handle may outlive the source. Do not
                # delete the source twice, and try again after process exit.
                if not old.get('detached'):
                    with self.mutex:
                        old['detached']=True
                        self.persist()
                db=(self.root/old['db']).resolve()
                if db.parent==self.root and db.suffix=='.sqlite':
                    db.unlink(missing_ok=True)
                snapshot = _managed_snapshot_path(self.root, old)
                if snapshot is not None:
                    snapshot.unlink(missing_ok=True)
                with self.mutex:
                    active = self.state._active.get()
                    if active is not None and sid:
                        active.setdefault('past_sources', []).append(sid)
                    self.state['retired'].remove(old)
                    self.persist()
            except (OSError,httpx.HTTPError) as exc:
                old['unlink_at']=time.time()+5
                defer(type(exc).__name__)
                continue

    def select(self, source=None):
        rows = list(self.state['files'].values())
        if source is None and rows:
            return rows[-1]
        for field in ('source', 'name'):
            for row in reversed(rows):
                if row[field] == source:
                    return row
        raise ValueError(SOURCE_ERROR)

    def monitor(self):
        while not self.closing.wait(.75):
            self.collect_old()
            # Persistent global/project source jobs have no SessionState
            # overlay. Advance them independently so a ready source remains
            # queryable while a blue/green candidate is built.
            self.monitor_admin_scopes()
            with self.mutex:
                sessions = [] if self.strict_source_chat_model else [(None, list(self.state['files'].values()))]
                sessions.extend((sid, list(item.get('files', {}).values()))
                                for sid, item in self.state.get('sessions', {}).items() if sid in self.rebound)
            for session_id, rows in sessions:
                with self.mutex:
                    if session_id and (session_id in self.deleting_sessions or session_id not in self.rebound):
                        continue
                    try:
                        scope = self.session_scope(session_id) if session_id else nullcontext()
                    except (RuntimeError, ValueError):
                        continue
                with scope:
                    if session_id:
                        self.collect_old()
                    for row in rows:
                        if 'profile_columns' in row or row.get('cancelled') or row.get('converting') or row.get('error'):
                            continue
                        try:
                            if not row.get('ready'):
                                self.refresh(row)
                            elif not row.get('starter_done'):
                                with self.chat_gate:
                                    self.generation(row)
                        except (httpx.HTTPError,ValueError,KeyError) as exc:
                            print('monitor deferred',type(exc).__name__,file=sys.stderr)

    def generation(self, row):
        sid = row.get('engine_id') or row['source']
        info = self.api('/sources/'+sid)
        assist = info.get('assist') or {}
        current = assist.get('generation') or {}
        state = current.get('status','none')
        starter = assist.get('starter') or {}
        auto = starter.get('auto') or {}
        questions = auto.get('questions') or starter.get('questions') or []
        if auto.get('version') not in (None,info.get('active_version')):
            questions = []
        questions = [s.strip() for s in questions if isinstance(s,str) and s.strip()][:5]
        now = time.time()
        with self.mutex:
            if not any(existing is row for existing in self.state['files'].values()):
                return
            changed = row.get('starter')!=state or row['suggested_questions']!=questions
            row.update(starter=state, suggested_questions=questions)
            if changed:
                print('starter',sid,state,'questions',len(questions),file=sys.stderr,flush=True)
            n = row.get('starter_retries',0)
            if questions or state=='done':
                row.update(starter_done=True,retry_at=None)
                self.persist()
                return
            if state not in ('failed','none'):
                row.update(retry_at=None,awaiting_refresh=False,none_since=None)
                if changed:
                    self.persist()
                return
            if row.get('awaiting_refresh'):
                if now < row['sent_at']+STARTER_GRACE:
                    return
                row['awaiting_refresh'] = False
                changed = True
            if state=='failed' and n>=len(BACKOFF):
                row.update(starter_done=True,retry_at=None)
                self.persist()
                return
            if state=='none':
                if row.get('none_sent') or n>=len(BACKOFF):
                    row.update(starter_done=True,retry_at=None)
                    self.persist()
                    return
                if row.get('none_since') is None:
                    row['none_since']=now
                    row['retry_at']=now+STARTER_GRACE
                    changed=True
            elif not row.get('retry_at') or changed:
                row.update(none_since=None,retry_at=now+BACKOFF[n])
                changed=True
            if changed:
                self.persist()
            if now < (row.get('retry_at') or 0):
                return
        try:
            self.api('/sources/'+sid+'/assist/refresh',{})
        except httpx.HTTPError:
            with self.mutex:
                row['retry_at']=time.time()+BACKOFF[n]
                self.persist()
            return
        with self.mutex:
            row.update(starter_retries=n+1,sent_at=time.time(),awaiting_refresh=True,
                       retry_at=None,none_sent=row.get('none_sent',False) or state=='none')
            self.persist()
        print('bridge POST /sources/'+sid+'/assist/refresh',n+1,file=sys.stderr,flush=True)

    def refresh(self, row):
        if row.get('state') == 'paused' or row.get('cancelled'):
            return
        url = '/jobs/'+row['job']
        job = self.api(url+'?tail=0')
        status = job['status']
        pct = 30 + int(69*max(0,min(100,float(job.get('progress') or 0)))/100)
        update = dict(phase=job.get('phase'),progress_pct=max(row['progress_pct'],pct))
        if status=='done':
            if row.get('is_candidate'):
                # Blue/green candidates are deliberately not queryable until
                # canonical descriptions have caught up and the swap commits.
                update.update(ready=False, progress_pct=100,
                              state='rebuilding', build_stage='applying_descriptions',
                              updated_at=time.time(),
                              profiled=row.get('profile_columns', True),timings=job.get('stage_timings'))
            else:
                update.update(ready=True,progress_pct=100,state='ready',updated_at=time.time(),
                              profiled=row.get('profile_columns', True),timings=job.get('stage_timings'))
        elif status in ('failed','paused','cancelled'):
            n = row['retries'] + (status!='paused')
            if status=='paused' or (n<=3 and self.api(url+'/resume-state')['resumable']):
                if row.get('cancelled'):
                    return
                self.api(url+'/resume',{})
                update.update(resumed=True,retries=n)
            else:
                update.update(error=BUILD_ERROR, error_code='build_error')
        with self.mutex:
            if row.get('cancelled'):
                return
            if any(row.get(k)!=v for k,v in update.items()):
                row.update(update)
                self.persist()

    def wait(self, url, expected):
        from run_public import observer
        watch = observer.get()
        deadline = None
        while not self.closing.is_set():
            job = self.api(url)
            if watch:
                watch.observe(job)
            if job['status'] in expected:
                if url.startswith('/runs/') and '/exports/' not in url and job['status']=='done':
                    result = job.get('result')
                    pending = (result or {}).get('auxiliary_pending', job.get('auxiliary_pending'))
                    if pending and not (watch and watch.progressive):
                        deadline = deadline or time.monotonic() + 45
                        if time.monotonic() < deadline:
                            self.closing.wait(.2)
                            continue
                    if result is None:
                        self.closing.wait(.5)
                        continue
                return job
            if job['status'] in ('failed', 'cancelled', 'incomplete', 'paused'):
                raise RuntimeError(message(job.get('failure') or job.get('error') or job['status']))
            self.closing.wait(.15 if watch else .5)
        raise RuntimeError('Bridge stopped')

    def switch(self,settings):
        with self.chat_gate:
            if self.background(switch=True):
                return False
            model_id = self.configure_chat(settings)
            if model_id:
                with self.mutex:
                    rows = list(self.state['files'].values())
                for row in rows:
                    sid = row.get('engine_id') or row.get('source')
                    if not sid:
                        continue
                    try:
                        self.api('/sources/'+sid+'/options',
                                 {'chat_model_id':model_id}, 'PATCH')
                    except httpx.HTTPStatusError as exc:
                        if exc.response.status_code != 404:
                            raise
                    with self.mutex:
                        row['chat_model_id'] = model_id
                self.persist()
            return True

    def background(self,switch=False):
        """Check outside the event loop while admission of other settings is paused."""
        previews = sys.modules.get('knowledge_preview')
        if previews and previews._TASKS:
            return True
        if self.failed:
            return False
        if not self.available.is_set():
            return True
        with self.mutex:
            all_rows = list(self.state['files'].values())
            for item in self.state.get('sessions', {}).values():
                all_rows.extend(item.get('files', {}).values())
            for item in self.state.get('scopes', {}).values():
                all_rows.extend(item['files'].values())
            all_rows += [r['pending_rebuild'] for r in all_rows if r.get('pending_rebuild')]
            all_rows = [r for r in all_rows if r.get('state') != 'paused']
            if self.importing or self.document_imports or any(not row.get('error') and
                    (not row['ready'] or (not row['starter_done'] and not
                     (switch and row.get('starter') in ('failed','none') and row.get('retry_at')
                      and not row.get('awaiting_refresh'))))
                    for row in all_rows):
                return True
            runs=list(self.pending.items())
            sources=[r['engine_id'] for r in self.state['retired']
                     if r.get('engine_id') and not r.get('detached')]
            for _, _, item in self._owners():
                sources.extend(r['engine_id'] for r in item.get('retired', [])
                               if r.get('engine_id') and not r.get('detached'))
        pending=False
        for rid,deadline in runs:
            if deadline is None or time.monotonic()<deadline:
                try:
                    run=self.api('/runs/'+rid)
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code!=404:
                        raise
                else:
                    if run['status'] in ('queued','running'):
                        pending=True
                        continue
                    if (run.get('result') or {}).get('auxiliary_pending'):
                        if deadline is None:
                            self.pending[rid]=time.monotonic()+600
                        pending=True
                        continue
            self.pending.pop(rid,None)
        if pending:
            return True
        for sid in sources:
            try:
                assist=self.api('/sources/'+sid).get('assist') or {}
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code!=404:
                    raise
            else:
                if (assist.get('generation') or {}).get('status') in ('queued','running'):
                    return True
        return False


if __name__ == '__main__':
    multiprocessing.freeze_support()
    # PyInstaller adds pywin32_system32 to PATH during bootstrap.
    if len(sys.argv) > 1 and sys.argv[1] in ('launch-daemon', 'daemon', 'engine', 'embed'):
        _set_child_path(os.environ)
    if sys.argv[1:2] == ['--sqlite-smoke']:
        import psutil
        import embed
        import uvicorn
        import sqlglot
        import sqlite3
        query = sqlglot.parse_one('SELECT COUNT(*) FROM sqlite_master', read='sqlite')
        with sqlite3.connect(':memory:') as db:
            print('SQLite parse and execution', db.execute(query.sql(dialect='sqlite')).fetchone())
    elif sys.argv[1:2] == ['engine']:
        import uvicorn
        os.environ['RUBIK_PYTHON_WORKSPACE_ENABLED'] = '0'
        from rubik_engine.main import create_app
        app = create_app(console=False)
        if sys.argv[3:4] == ['--bind-services']:
            bind_services(app.state.services, **json.load(sys.stdin.buffer))
        uvicorn.run(app, host='127.0.0.1', port=int(sys.argv[2]), access_log=False)
    elif sys.argv[1:2] == ['embed']:
        from embed import serve
        serve(int(sys.argv[2]), *sys.argv[3:5])
    elif sys.argv[1:2] == ['number-provenance']:
        # Number provenance is launched by the engine as a child process.  In
        # a frozen build the executable has no Python ``-c`` entry point, so
        # the worker is exposed as a small explicit subcommand.  Keep the
        # argument parser and output contract in the engine module itself.
        from rubik_engine.runs.number_provenance_worker import main
        del sys.argv[1]  # argparse expects only the worker's options.
        main()
    else:
        from shared import main
        main()
