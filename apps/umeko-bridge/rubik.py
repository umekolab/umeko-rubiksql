"""Entrypoint for stdio MCP and its two background processes."""
import os
os.environ['PYTHON_DOTENV_DISABLED'] = '1'
import json
import logging
import multiprocessing
from pathlib import Path
import random
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
from uuid import uuid4

import httpx
from cryptography.fernet import Fernet

RECEIVED = '已收到这份数据，马上开始学习。'
READY = '这份数据已经学好了，可以开始提问。'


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
    tmp = path.with_suffix('.new')
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def message(error):
    return error.get('message', str(error)) if isinstance(error, dict) else str(error)


class Bridge:
    def __init__(self):
        from filelock import FileLock
        self.root = Path(os.environ.get('RUBIK_HOME', str(Path.home()/'.umeko-rubik'))).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(self.root/'session.lock', thread_local=False)
        self.lock.acquire(timeout=0)
        self.path = self.root/'bridge.json'
        self.state = json.loads(self.path.read_text('utf8')) if self.path.exists() else {
            'secret': Fernet.generate_key().decode('ascii'), 'files': {}, 'runs': {}, 'ports': {}}
        # Restore the omitted Base64 padding in state created by the first preview.
        if re.fullmatch(r'[A-Za-z0-9_-]{43}', self.state['secret']):
            self.state['secret'] += '='
        self.children = []
        logging.getLogger('httpx').setLevel(logging.WARNING)
        self.http = httpx.Client(trust_env=False, timeout=180)
        self.token = secrets.token_urlsafe(32)
        self.closing = threading.Event()
        self.mutex = threading.RLock()
        self.importing = set()
        self.worker = None
        self.persist()

    def persist(self):
        save(self.path, self.state)

    def launch(self, role, args, check, preferred=None):
        port = choose_port(preferred)
        command = [sys.executable]
        if not getattr(sys, 'frozen', False):
            command.append(str(Path(__file__).resolve()))
        env = {k:v for k,v in os.environ.items() if not k.startswith('RUBIK_CHAT_')}
        if role == 'engine':
            env.update(RUBIK_API_TOKEN=self.token, RUBIK_SECRET_KEY=self.state['secret'],
                       RUBIK_DATA_DIR=str(self.root/'data'), RUBIK_PORT=str(port))
        started = time.perf_counter()
        proc = subprocess.Popen(command + [role, str(port), *args], env=env, cwd=self.root,
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.children.append(proc)
        url = f'http://127.0.0.1:{port}/v1'
        while time.perf_counter() - started < 180 and proc.poll() is None:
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
        resp = self.http.request(method or ('GET' if data is None else 'POST'), self.url+path,
                                 headers=self.headers, json=data)
        if not resp.is_success:
            raise RuntimeError(message(resp.json().get('error', resp.reason_phrase)))
        return resp.json() if resp.content else None

    def start(self):
        weights = Path(os.environ.get('RUBIK_WEIGHTS', str(Path(sys.executable).parent/'weights'))).resolve()
        name = os.environ.get('RUBIK_EMBED_MODEL', 'bge-small-zh-v1.5')
        ports = self.state['ports']
        local, info, ports[name] = self.launch('embed', [str(weights), name], '/models', ports.get(name))
        self.persist()
        self.url, _, _ = self.launch('engine', [], '/health')
        self.headers = {'Authorization':'Bearer '+self.token}
        chat = dict(name='Cowork', base_url=os.environ['RUBIK_CHAT_URL'],
                    api_key=os.environ['RUBIK_CHAT_KEY'], model=os.environ['RUBIK_CHAT_MODEL'])
        models = self.api('/chat-models')
        if models:
            self.api('/chat-models/'+models[0]['id'], chat, 'PATCH')
        else:
            self.api('/chat-models', chat)
        if 'project' not in self.state:
            self.state['project'] = self.api('/projects', {'name':'Cowork'})['id']
            self.persist()
        models = self.api('/embeddings')
        entry = next((m for m in models if m['model'] == name), None)
        if not entry:
            entry = self.api('/embeddings', dict(name=name, model=name, base_url=local,
                             api_key='local', dimension=info['data'][0]['dimensions']))
        elif entry['base_url'] != local:
            self.api('/embeddings/'+entry['id'], dict(base_url=local, verify_endpoint=True), 'PATCH')
        if not entry['is_active']:
            activated = self.api('/embeddings/'+entry['id']+'/activate', {'rebuild':True})
            if activated.get('job_id'):
                self.wait('/jobs/'+activated['job_id'], ('done',))
        for row in self.state['files'].values():
            if row.get('converting'):
                self.schedule(Path(row['path']), row)
        self.worker = threading.Thread(target=self.monitor, daemon=True)
        self.worker.start()

    def close(self):
        self.closing.set()
        if self.worker:
            self.worker.join(timeout=4)
        with self.mutex:
            threads = list(self.importing)
        for thread in threads:
            thread.join(timeout=.2)
        for child in reversed(self.children):
            if child.poll() is None:
                child.terminate()
            child.wait()
        self.http.close()
        self.lock.release()

    def add(self, path):
        file = Path(path).resolve(strict=True)
        key = os.path.normcase(str(file))
        with self.mutex:
            files = self.state['files']
            old = files.get(key, {})
            if old and not old.get('terminal'):
                return old['line']
            row = dict(source=old.get('source'), name=file.name, path=str(file),
                       db=old.get('db') or uuid4().hex+'.sqlite', line=RECEIVED,
                       converting=True, retries=0, done=0)
            files.pop(key, None)
            files[key] = row
            self.persist()
            self.schedule(file, row)
        return RECEIVED

    def schedule(self, file, row):
        thread = threading.Thread(target=self.import_file, args=(file, row), daemon=True)
        self.importing.add(thread)
        thread.start()

    def import_file(self, file, row):
        def progress(current, total):
            if self.closing.is_set():
                raise InterruptedError
            with self.mutex:
                row['line'] = f'正在学习这份数据：第 {current}/{total} 张表。'

        try:
            from ingest import convert
            sqlite = self.root / row['db']
            start = time.perf_counter()
            tables = convert(file, sqlite, progress)
            if self.closing.is_set():
                return
            seconds = time.perf_counter()-start
            print(f'import_s={seconds:.3f} tables={len(tables)}', file=sys.stderr)
            sid = row['source']
            # SQLite's empty scope selects all local tables.
            if sid:
                job = self.api(f'/sources/{sid}/rebuild',
                               dict(allowlist=[], reuse_database_readings=False))
            else:
                job = self.api('/sources', dict(project_id=self.state['project'], kind='sqlite',
                    name=file.name, connection={'path':str(sqlite)},
                    options={'allowlist':[], 'profile_columns':True}))
                sid = job['source']['id']
            with self.mutex:
                row.update(source=sid, job=job['job_id'], total=len(tables),
                           converting=False, import_seconds=seconds)
                self.persist()
        except Exception as error:
            with self.mutex:
                if not self.closing.is_set():
                    row.update(converting=False, terminal=True, line=str(error))
                    self.persist()
        finally:
            with self.mutex:
                self.importing.discard(threading.current_thread())

    def select(self, source=None):
        rows = list(self.state['files'].values())
        if source is None and rows:
            return rows[-1]
        for field in ('source', 'name'):
            for row in reversed(rows):
                if row[field] == source:
                    return row
        raise ValueError('找不到这份数据')

    def monitor(self):
        while not self.closing.wait(1):
            with self.mutex:
                rows = list(self.state['files'].values())
            for row in rows:
                if row.get('converting'):
                    continue
                try:
                    if row.get('terminal'):
                        continue
                    self.refresh(row)
                except httpx.TransportError:
                    continue
                except RuntimeError as e:
                    with self.mutex:
                        row.update(line=str(e), terminal=True)
                        self.persist()

    def generation(self, row):
        info = self.api('/sources/'+row['source'])
        state = ((info.get('assist') or {}).get('generation') or {}).get('status', 'none')
        with self.mutex:
            if state != row.get('starter'):
                row['starter'] = state
                if state not in ('queued','running'):
                    row.update(line=READY, terminal=True)
                self.persist()

    def refresh(self, row):
        url = '/jobs/'+row['job']
        job = self.api(url)
        status = job['status']
        delta = {}
        if status == 'done':
            with self.mutex:
                row['timings'] = job.get('stage_timings')
            self.generation(row)
            return
        elif status in ('failed', 'paused', 'cancelled'):
            n = row['retries'] + 1
            if n <= 3 and self.api(url+'/resume-state')['resumable']:
                self.api(url+'/resume', {})
                delta.update(line=f'学习中断了，正在自动重试（第 {n} 次）。', retries=n)
            else:
                delta.update(line=message(job.get('failure') or job.get('error') or job['message']),
                             terminal=True)
        elif status != 'queued':
            done = row['done']
            for event in job.get('events_tail', []):
                match = re.search(r'(\d+)/(\d+)\s*张表', event.get('message') or '')
                if match and int(match[2]) == row['total']:
                    done = int(match[1])
            prefix = '上次没学完，正在接着学' if row['retries'] else '正在学习这份数据'
            delta.update(done=done, line=f"{prefix}：第 {done}/{row['total']} 张表。")
        with self.mutex:
            if any(row.get(k) != v for k, v in delta.items()):
                row.update(delta)
                self.persist()

    def wait(self, url, expected):
        while not self.closing.is_set():
            job = self.api(url)
            if job['status'] in expected:
                if url.startswith('/runs/') and '/exports/' not in url and job['status']=='done':
                    result = job.get('result')
                    if result is None or result.get('auxiliary_pending'):
                        self.closing.wait(.5)
                        continue
                return job
            if job['status'] in ('failed', 'cancelled', 'incomplete', 'paused'):
                raise RuntimeError(message(job.get('failure') or job.get('error') or job['status']))
            self.closing.wait(.5)
        raise RuntimeError('Bridge stopped')

    def ask(self, question, source, run_id):
        with self.mutex:
            row = self.select(self.state['runs'][run_id] if run_id else source)
            if not row.get('source') or row['line'] != READY:
                return dict(data=row['name'], status=row['line'])
            body = (dict(resume_run_id=run_id, answer={'text':question}) if run_id else
                    dict(question=question, source_ids=[row['source']], project_id=self.state['project']))
            rid = self.api('/runs', body)['run_id']
            self.state['runs'][rid] = row['source']
            self.persist()
        root = '/runs/'+rid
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
            task = self.api(root+'/frames/'+main['frame_id']+'/export', {})
            url = root+'/exports/'+task['export_id']
            self.wait(url, ('success',))
            path = self.root/(rid+'.csv')
            with self.http.stream('GET', self.url+url+'/download', headers=self.headers) as r:
                r.raise_for_status()
                with path.open('wb') as out:
                    for chunk in r.iter_bytes():
                        out.write(chunk)
            output['csv'] = str(path)
        return output


def main():
    from mcp.server.mcpserver import MCPServer, Context
    from contextlib import asynccontextmanager
    import asyncio
    bridge = None
    @asynccontextmanager
    async def lifespan(server):
        nonlocal bridge
        bridge = Bridge()
        try:
            if 'RUBIK_CHAT_URL' in os.environ:
                await asyncio.to_thread(bridge.start)
            yield bridge
        finally:
            bridge.close()


    mcp = MCPServer('rubik', lifespan=lifespan)

    @mcp.tool()
    def add_data_file(path: str) -> str:
        """学习本地 Excel 或 CSV 文件，传入附件的绝对路径。"""
        return bridge.add(path)

    @mcp.tool()
    def data_status(source: str | None = None) -> str:
        """返回学习进度，默认最近添加的数据。"""
        b = bridge
        with b.mutex:
            return b.select(source)['line'] if b.state['files'] else RECEIVED

    @mcp.tool()
    def list_data() -> list[dict]:
        """列出可以引用的数据源、文件名和进度。"""
        b = bridge
        with b.mutex:
            return [{k:r[k] for k in ('name','source','line')} for r in b.state['files'].values()]

    @mcp.tool()
    async def ask(question: str, ctx: Context, source: str | None = None, run_id: str | None = None) -> dict:
        """提问，或用 run_id 回答澄清问题。返回所用文件、答案、SQL 和完整 CSV 路径。"""
        task = asyncio.create_task(asyncio.to_thread(bridge.ask, question, source, run_id))
        started = time.monotonic()
        while not task.done():
            finished, _ = await asyncio.wait({task}, timeout=15)
            if not finished:
                seconds = int(time.monotonic()-started)
                await ctx.report_progress(seconds, message=f'正在查询，已用 {seconds} 秒。')
        return await task

    mcp.run(transport='stdio')


if __name__ == '__main__':
    multiprocessing.freeze_support()
    if sys.argv[1:2] == ['--sqlite-smoke']:
        import sqlglot
        import sqlite3
        query = sqlglot.parse_one('SELECT COUNT(*) FROM sqlite_master', read='sqlite')
        with sqlite3.connect(':memory:') as db:
            print('SQLite parse and execution', db.execute(query.sql(dialect='sqlite')).fetchone())
    elif sys.argv[1:2] == ['engine']:
        import uvicorn
        from rubik_engine.main import create_app
        uvicorn.run(create_app(), host='127.0.0.1', port=int(sys.argv[2]), access_log=False)
    elif sys.argv[1:2] == ['embed']:
        from embed import serve
        serve(int(sys.argv[2]), *sys.argv[3:])
    else:
        main()
