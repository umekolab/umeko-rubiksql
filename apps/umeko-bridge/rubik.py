"""Shared data bridge and process entry points."""
import sys
if sys.platform == 'win32' and not getattr(sys, 'frozen', False):
    import win_platform  # Frozen builds install this as a runtime hook.

import os
os.environ['PYTHON_DOTENV_DISABLED'] = '1'
import json
import logging
import multiprocessing
from pathlib import Path
import random
import re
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


def message(error):
    return error.get('message', str(error)) if isinstance(error, dict) else str(error)


def cancelling(job):
    return job['status']=='cancelling' or bool(job.get('cancelling'))


def blocking(job):
    return cancelling(job) or job['status'] in ('running','queued','pausing','paused')


def bind_services(services, chat, embedding):
    """Hold incompatible jobs until the bridge can verify or replace the endpoint."""
    models = services.models
    for item in models.list_chat():
        models.update_chat(item.id, chat)
    for item in models.list_embeddings():
        if item.is_active:
            if item.model != embedding['model'] or item.base_url != embedding['base_url']:
                for job in services.jobs.list(limit=-1):
                    if job['kind'] in ('source_build','embedding_rebuild') and job['status'] in ('queued','running'):
                        services.jobs.pause(job['id'])
        elif item.model == embedding['model'] and item.base_url != embedding['base_url']:
            models.update_embedding(item.id, dict(base_url=embedding['base_url']))


class Bridge:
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
        self.state = json.loads(self.path.read_text('utf8')) if self.path.exists() else {
            'secret': Fernet.generate_key().decode('ascii'), 'files': {}, 'runs': {}, 'ports': {}}
        if re.fullmatch(r'[A-Za-z0-9_-]{43}',self.state['secret']):
            self.state['secret']+='='
        self.relay=None
        self.chat_gate=threading.RLock()
        self.engine_version=None
        self.state.setdefault('retired',[])
        self.pins = {}
        logging.getLogger('httpx').setLevel(logging.WARNING)
        self.http = httpx.Client(trust_env=False, timeout=180)
        self.token = secrets.token_urlsafe(32)
        self.closing = threading.Event()
        self.importing = set()
        self.worker = self.boot = None
        self.state.pop('rebuild',None)
        for row in self.state['files'].values():
            row.setdefault('engine_id',row.get('source'))
            if row.get('error') and row['error'] not in (FILE_ERROR,BUILD_ERROR):
                row['error'] = BUILD_ERROR if row.get('job') else FILE_ERROR
            row.setdefault('ready',row.get('line')==READY)
            row.setdefault('starter_done',False)
            row.setdefault('suggested_questions',[])
            row.setdefault('progress_pct',100 if row['ready'] else (0 if row.get('converting') else 30))
            if not row['ready'] and row.get('job'):
                row['resumed'] = True
        self.collect_old(detached_only=True)
        self.persist()

    def persist(self):
        with self.mutex:
            save(self.path, self.state)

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
            self.chat = self.chat or tuple(os.environ['RUBIK_CHAT_'+k] for k in ('URL','KEY','MODEL'))
            validate_url(self.chat[0])
            self.relay = Relay(self.root)
            chat = self.relay.entry(self.chat)
            weights = weights_path().resolve()
            name = os.environ.get('RUBIK_EMBED_MODEL', 'bge-small-zh-v1.5')
            ports = self.state['ports']
            ep = choose_port(ports.get(name))
            hp = choose_port()
            while hp == ep:
                hp = choose_port()
            with ThreadPoolExecutor(max_workers=2) as pool:
                emb = pool.submit(self.launch, 'embed', [str(weights), name], '/models', ep)
                def bootstrap():
                    local, _, _ = emb.result()
                    return dict(chat=chat, embedding=dict(model=name, base_url=local))
                engine = pool.submit(self.launch, 'engine', ['--bind-services'], '/health', hp, bootstrap)
                local, info, ports[name] = emb.result()
                self.url, health, _ = engine.result()
                self.engine_version=health['version']
            self.persist()
            self.headers = {'Authorization':'Bearer '+self.token}
            self.configure_chat()
            for row in list(self.state['files'].values()):
                if row.get('converting'):
                    self.schedule(Path(row['path']), row)
            self.activate(name, local, info['data'][0]['dimensions'])
            with self.mutex:
                self.state.pop('rebuild', None)
                self.persist()
                self.available.set()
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

    def configure_chat(self, settings=None):
        url,key,model=settings or self.chat or tuple(os.environ['RUBIK_CHAT_'+k] for k in ('URL','KEY','MODEL'))
        chat=self.relay.entry((url,key,model))
        models=self.api('/chat-models')
        if not models:
            self.api('/chat-models',chat)
        elif settings is not None:
            for item in models:
                self.api('/chat-models/'+item['id'],chat,'PATCH')
        self.chat=(url,key,model)
        if 'project' not in self.state:
            self.state['project'] = self.api('/projects', {'name':'Cowork'})['id']
            self.persist()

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

    def cancel_incompatible(self, jobs, *, keep=None):
        # Write intent first. After a crash the old job may already be
        # cancelled, or the replacement may already exist in the engine.
        while jobs:
            with self.mutex:
                for row in self.state['files'].values():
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

    def replace_builds(self):
        for row in list(self.state['files'].values()):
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
                    self.api('/embeddings/'+active['id'], dict(base_url=local, verify_endpoint=True), 'PATCH')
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
                        self.api('/embeddings/'+target['id'], dict(base_url=local), 'PATCH')
                else:
                    target = self.api('/embeddings',dict(name=name,model=name,base_url=local,
                                                         api_key='local',dimension=dimension))
                result = self.api('/embeddings/'+target['id']+'/activate',dict(rebuild=rebuild))
                if result.get('job_id') and self.track_rebuild(result['job_id']) is False:
                    self.cancel_incompatible(self.unfinished())
                    return self.activate(name, local, dimension, remaining=retry())
            else:
                for job in jobs:
                    if job['status']=='paused' and job['kind']=='source_build' and not cancelling(job):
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

    def listing(self):
        self.started.wait()
        if self.failed:
            return self.failed
        with self.mutex:
            return [dict(name=r['name'],source=r['source'],line=self.line(r),
                         ready=bool(r['ready'] and self.available.is_set() and not self.failed),
                         suggested_questions=r['suggested_questions'])
                    for r in self.state['files'].values()]

    def add(self, path):
        self.started.wait()
        if self.failed:
            return self.failed
        try:
            file = Path(path).resolve(strict=True)
        except (OSError,ValueError):
            return FILE_ERROR
        key = os.path.normcase(str(file))
        with self.mutex:
            if self.failed or self.closing.is_set():
                return START_ERROR
            files = self.state['files']
            old = files.get(key, {})
            if old and not old.get('ready') and not old.get('error'):
                return self.line(old)
            if old.get('db'):
                self.state['retired'].append(dict(db=old['db'], engine_id=old.get('engine_id'), key=key))
            row = dict(source=old.get('source'), name=file.name, path=str(file),
                       db=uuid4().hex+'.sqlite', progress_pct=0,
                       ready=False, starter_done=False, suggested_questions=[],
                       converting=True, retries=0, starter_retries=0)
            files.pop(key, None)
            files[key] = row
            self.persist()
            self.schedule(file, row)
        return RECEIVED

    def schedule(self, file, row):
        thread = threading.Thread(target=self.import_file, args=(file, row), daemon=True)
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
            tables = convert(file, sqlite, progress)
            converted=True
            seconds = time.perf_counter()-start
            print(f'import_s={seconds:.3f} tables={len(tables)}', file=sys.stderr)
            self.available.wait()
            if self.failed or self.closing.is_set():
                return
            # SQLite paths are immutable. Keep a logical ID across physical versions.
            job = self.submit_build('/sources', dict(project_id=self.state['project'],
                kind='sqlite',name=file.name,connection={'path':str(sqlite)},
                options={'allowlist':[],'profile_columns':True}))
            sid = job['source']['id']
            with self.mutex:
                row.update(source=row.get('source') or sid, engine_id=sid, job=job['job_id'], total=len(tables),
                           converting=False, progress_pct=max(row['progress_pct'],30),
                           import_seconds=seconds)
                self.persist()
        except Exception as exc:
            print('import failed',type(exc).__name__,file=sys.stderr)
            with self.mutex:
                if not self.closing.is_set():
                    row.update(converting=False,error=BUILD_ERROR if converted else FILE_ERROR)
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
                current=self.state['files'].get(old['key'],{})
                if not current.get('ready') or self.pins.get(sid) or old['db']==current.get('db'):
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
                with self.mutex:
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
            with self.mutex:
                rows = list(self.state['files'].values())
            for row in rows:
                if row.get('converting') or row.get('error'):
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
        url = '/jobs/'+row['job']
        job = self.api(url+'?tail=0')
        status = job['status']
        pct = 30 + int(69*max(0,min(100,float(job.get('progress') or 0)))/100)
        update = dict(phase=job.get('phase'),progress_pct=max(row['progress_pct'],pct))
        if status=='done':
            update.update(ready=True,progress_pct=100,timings=job.get('stage_timings'))
        elif status in ('failed','paused','cancelled'):
            n = row['retries'] + (status!='paused')
            if status=='paused' or (n<=3 and self.api(url+'/resume-state')['resumable']):
                self.api(url+'/resume',{})
                update.update(resumed=True,retries=n)
            else:
                update.update(error=BUILD_ERROR)
        with self.mutex:
            if any(row.get(k)!=v for k,v in update.items()):
                row.update(update)
                self.persist()

    def wait(self, url, expected):
        while not self.closing.is_set():
            job = self.api(url)
            if job['status'] in expected:
                if url.startswith('/runs/') and '/exports/' not in url and job['status']=='done':
                    result = job.get('result')
                    if result is None:
                        self.closing.wait(.5)
                        continue
                return job
            if job['status'] in ('failed', 'cancelled', 'incomplete', 'paused'):
                raise RuntimeError(message(job.get('failure') or job.get('error') or job['status']))
            self.closing.wait(.5)
        raise RuntimeError('Bridge stopped')

    def ask(self, question, source, run_id, export_dir=None, call=None):
        self.started.wait()
        self.available.wait()
        if self.failed or self.closing.is_set():
            return dict(status=START_ERROR)
        with self.mutex:
            if run_id and run_id not in self.state['runs']:
                return dict(status=CLARIFY_ERROR)
            try:
                row=self.select(self.state['runs'][run_id] if run_id else source)
            except ValueError:
                return dict(status=CLARIFY_ERROR if run_id else SOURCE_ERROR)
            if not row.get('source') or not row['ready']:
                return dict(data=row['name'],status=self.line(row))
            sid=row.get('engine_id') or row['source']
            if run_id and self.state.get('run_sources',{}).get(run_id,sid)!=sid:
                return dict(status=CLARIFY_ERROR)
            self.pins[sid]=self.pins.get(sid,0)+1
        try:
            return self.run_question(question,row,run_id,export_dir,call)
        except Exception as exc:
            print('run failed',type(exc).__name__,file=sys.stderr)
            return dict(status=ASK_ERROR)
        finally:
            with self.mutex:
                self.pins[sid]-=1

    def run_question(self, question, row, run_id, export_dir=None, call=None):
        if call:
            call.update(self)
        sid=row.get('engine_id') or row['source']
        body = (dict(resume_run_id=run_id, answer={'text':question}) if run_id else
                dict(question=question, source_ids=[sid], project_id=self.state['project']))
        try:
            rid = self.api('/runs',body)['run_id']
        except httpx.HTTPStatusError as exc:
            if run_id and exc.response.status_code in (400,404,409,410):
                return dict(status=CLARIFY_ERROR)
            raise
        with self.mutex:
            self.state.setdefault('run_sources',{})[rid]=sid
            self.state['runs'][rid] = row['source']
            self.pending[rid]=time.monotonic()+600
            self.persist()
        root = '/runs/'+rid
        if call:
            call.update(self,run=root)
        run = self.wait(root, ('done','suspended'))
        output = dict(data=row['name'], source=row['source'], run_id=rid)
        if run['status'] == 'suspended':
            return dict(output, clarification=run['clarification'])
        result = run['result']
        frames = result.get('frames') or run['frames']
        main = next((f for f in frames if f['frame_id'] == result.get('main_frame_id')),
                    frames[-1] if frames else None)
        output.update(answer=result['answer_markdown'], sql=None, csv=None)
        if main:
            output['sql'] = main.get('sql')
            if call:
                call.update(self)
            task = self.api(root+'/frames/'+main['frame_id']+'/export', {})
            url = root+'/exports/'+task['export_id']
            if call:
                call.update(self,export=url)
            self.wait(url, ('success',))
            fallback=self.root/'exports'
            if export_dir:
                export_dir = checked_path('RUBIK_EXPORT_DIR', export_dir)
            for folder in ([export_dir,fallback] if export_dir else [fallback]):
                path=folder/(rid+'-'+uuid4().hex+'.csv')
                created=False
                try:
                    folder.mkdir(parents=True,exist_ok=True)
                    with path.open('xb') as out:
                        created=True
                        with self.http.stream('GET', self.url+url+'/download', headers=self.headers) as r:
                            r.raise_for_status()
                            for chunk in r.iter_bytes():
                                out.write(chunk)
                    output['csv']=str(path)
                    break
                except (OSError,ValueError):
                    if created:
                        path.unlink(missing_ok=True)
                    if folder==fallback:
                        raise
                except Exception:
                    if created:
                        path.unlink(missing_ok=True)
                    raise
        return output

    def switch(self,settings):
        with self.chat_gate:
            if self.background(switch=True):
                return False
            self.configure_chat(settings)
            return True

    def background(self,switch=False):
        """Check outside the event loop while admission of other settings is paused."""
        if self.failed:
            return False
        if not self.available.is_set():
            return True
        with self.mutex:
            if self.importing or any(not row.get('error') and
                    (not row['ready'] or (not row['starter_done'] and not
                     (switch and row.get('starter') in ('failed','none') and row.get('retry_at')
                      and not row.get('awaiting_refresh'))))
                    for row in self.state['files'].values()):
                return True
            runs=list(self.pending.items())
            sources=[r['engine_id'] for r in self.state['retired']
                     if r.get('engine_id') and not r.get('detached')]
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
        from rubik_engine.main import create_app
        app = create_app(console=False)
        if sys.argv[3:4] == ['--bind-services']:
            bind_services(app.state.services, **json.load(sys.stdin.buffer))
        uvicorn.run(app, host='127.0.0.1', port=int(sys.argv[2]), access_log=False)
    elif sys.argv[1:2] == ['embed']:
        from embed import serve
        serve(int(sys.argv[2]), *sys.argv[3:5])
    else:
        from shared import main
        main()
