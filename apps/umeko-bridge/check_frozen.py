"""Run with Python 3.11: check_frozen.py path/to/rubik.exe path/to/weights.

Uses only the local fixtures from test_bridge and test_shared.
"""
import asyncio
from contextlib import contextmanager, closing
import csv
import hashlib
import hmac
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading

import httpx
import psutil
import shutil
import stat

from test_bridge import Fake
from test_shared import HostJob, client
from rubik import HB_LAYOUT, choose_port, MAX_HOME_LENGTH, MAX_HB_HOME_LENGTH


@contextmanager
def chat():
    with ThreadingHTTPServer(('127.0.0.1',choose_port()),Fake) as server:
        server.total=110
        server.delay=.1
        server.inject=False
        for name in ('hold_starter','hold_question','release','wording'):
            setattr(server,name,threading.Event())
        server.release.set()
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            yield f'http://127.0.0.1:{server.server_port}/v1'
        finally:
            server.shutdown()


def environment(profile,temp,home,weights,export,url):
    env={k:os.environ[k] for k in ('SystemRoot','WINDIR','ComSpec','PATHEXT')}
    env.update(PATH=env['SystemRoot']+'\\System32;'+env['SystemRoot'],USERPROFILE=str(profile),
        APPDATA=str(profile/'AppData/Roaming'),LOCALAPPDATA=str(profile/'AppData/Local'),
        TEMP=str(temp),TMP=str(temp),RUBIK_HOME=str(home),RUBIK_WEIGHTS=str(weights),
        RUBIK_EXPORT_DIR=str(export),RUBIK_EMBED_MODEL='bge-base-zh-v1.5',
        RUBIK_CHAT_URL=url,RUBIK_CHAT_KEY='local',RUBIK_CHAT_MODEL='offline')
    for k in ('USERPROFILE','APPDATA','LOCALAPPDATA','TEMP'):
        Path(env[k]).mkdir(exist_ok=True,parents=True)
    return env


def health(home):
    info=json.loads((home/'service.json').read_text('utf8'))
    token=info.get('token') or os.environ.get('RUBIK_ADMIN_TOKEN')
    if not token:
        raise RuntimeError('service descriptor has no legacy token; set RUBIK_ADMIN_TOKEN for host-managed checks')
    with httpx.Client(trust_env=False,timeout=5) as cli:
        return cli.get('http://127.0.0.1:'+str(info['port'])+'/health',
                       headers={'Authorization':'Bearer '+token}).raise_for_status().json()


def embed_status(home):
    """Probe the authenticated relay endpoint used by the engine embedding model."""
    state=json.loads((home/'bridge.json').read_text('utf8'))
    token=hmac.new(state['secret'].encode('ascii'),b'rubik-relay-embed-v1',hashlib.sha256).hexdigest()
    with httpx.Client(trust_env=False,timeout=15) as cli:
        return cli.get('http://127.0.0.1:'+str(state['ports']['relay'])+'/embed/v1/models',
                       headers={'Authorization':'Bearer '+token}).raise_for_status().json()


def engine_status(home):
    info=json.loads((home/'service.json').read_text('utf8'))
    daemon=psutil.Process(info['pid'])
    engine=next(p for p in daemon.children(recursive=True) if 'engine' in p.cmdline())
    env=engine.environ()
    with httpx.Client(base_url='http://127.0.0.1:'+env['RUBIK_PORT'],trust_env=False,
                      headers={'Authorization':'Bearer '+env['RUBIK_API_TOKEN']}) as api:
        return {path:api.get(path).status_code for path in
                ('/console','/console/','/console/api/status','/console/api/config/meta','/v1/health')}


async def tool(c,name,**args):
    reply=await c[0].call_tool(name,args)
    if reply.is_error:
        raise RuntimeError(reply.content[0].text[:120])
    data=reply.structured_content
    if isinstance(data,dict):
        return data.get('result',data)
    text=reply.content[0].text
    return json.loads(text) if name=='ask' else text


async def learn(c,file,starters=False):
    await tool(c,'add_data_file',path=str(file))
    async with asyncio.timeout(450):
        while True:
            row=(await tool(c,'data_status',source=file.name))['file']
            if row and row['state']=='failed':
                raise RuntimeError(row['error_code'])
            if row and row['state']=='ready' and (not starters or row['starters']):
                return row
            await asyncio.sleep(.5)


def check_index(home):
    errors=[]
    versions=list((home/'data/knowledge').glob('*/v1'))
    if not versions:
        errors.append('missing knowledge')
    if any((home/'data/knowledge').rglob('index-recovery.json')):
        errors.append('index recovery file found')
    for version in versions:
        db=version/'chroma_db'
        with closing(sqlite3.connect((db/'chroma.sqlite3').as_uri()+'?mode=ro',uri=True)) as conn:
            segments=conn.execute("SELECT id FROM segments WHERE scope='VECTOR'").fetchall()
        populated=[db/s for s, in segments if (db/s/'index_metadata.pickle').is_file()]
        if not populated:
            errors.append('no persisted vector segment')
        for folder in populated:
            for name in ('header.bin','data_level0.bin'):
                path=folder/name
                if not path.is_file() or not path.stat().st_size:
                    errors.append('missing or empty '+name)
        print('populated segments',len(populated),'problems',errors)
    return errors


@contextmanager
def host_job(home):
    job=HostJob()
    group=[]
    try:
        yield job
    finally:
        try:
            descriptor=home/'service.json'
            if descriptor.exists():
                daemon=psutil.Process(json.loads(descriptor.read_text('utf8'))['pid'])
                group.append(daemon)
                group.extend(daemon.children(recursive=True))
        except (psutil.Error,OSError,ValueError,KeyError):
            # A missing or half-written descriptor must not mask a test failure.
            pass
        finally:
            job.close()
            _,alive=psutil.wait_procs(group,timeout=15)
            if alive:
                raise RuntimeError(f'live after close: {[p.pid for p in alive]}')


def remove_tree(root):
    def retry(action,path,error):
        if not isinstance(error[1],PermissionError):
            raise error[1]
        os.chmod(path,stat.S_IWRITE|stat.S_IREAD)
        action(path)
    shutil.rmtree(root,onerror=retry)


def check_homes(home,hb_root):
    info=json.loads((home/'service.json').read_text('utf8'))
    profile=hb_root.resolve()/HB_LAYOUT
    if Path(info['hb_root'])!=hb_root.resolve() or Path(info['hb_home'])!=profile:
        raise RuntimeError('wrong HeavenBase descriptor')
    if not (profile/'.heavenbase/system.db').is_file():
        raise RuntimeError('missing HeavenBase store')


async def run(exe,weights,root):
    await exercise(exe,weights,root,root/'中文 数据')
    await exercise(exe,weights,root,root/'中文 会话',root/'共享 数据')


async def exercise(exe,weights,root,home,hb_root=None):
    path=root/'orders.csv'
    path.write_text('name,amount\na,42\nb,68\n','utf8')
    with chat() as url,host_job(home) as job:
        env=environment(root/'u',root/'t',home,weights,root/'e',url)
        if hb_root is not None:
            env['RUBIK_HB_HOME']=str(hb_root)
        async with client(job,env,exe,frozen=True) as c:
            await learn(c,path)
            report=health(home)
            embed=embed_status(home)
            check_homes(home,hb_root or home/'h')
            status=engine_status(home)
            if status!={'/console':404,'/console/':404,'/console/api/status':404,'/console/api/config/meta':404,'/v1/health':200}:
                raise RuntimeError(status)
            print('code_page',report.get('code_page'),'max_home_length',report.get('max_home_length'))
            if not embed.get('data'):
                raise RuntimeError('authenticated embed relay returned no models')
            answer=await tool(c,'ask',question='订单的金额总共是多少？')
            errors=check_index(home)
            if not isinstance(answer,dict) or not answer.get('csv') or '110' not in answer.get('answer',''):
                errors.append('incorrect or absent answer')
            else:
                with open(answer['csv'],encoding='utf-8-sig',newline='') as src:
                    rows=list(csv.reader(src))
                if len(rows)!=2 or float(rows[1][0])!=110:
                    errors.append('incorrect CSV')
            if report.get('code_page')!=65001:
                errors.append('unexpected code page')
            if report.get('max_home_length')!=MAX_HOME_LENGTH or report.get('max_hb_home_length')!=MAX_HB_HOME_LENGTH:
                errors.append('incorrect home budgets')
            if (root/'u/.heavenbase').exists():
                errors.append('wrong HeavenBase profile')
            if errors:
                raise RuntimeError(errors)
            print('answer and CSV total 110, clean index')


if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit(__doc__)
    root=Path(tempfile.mkdtemp())
    try:
        asyncio.run(run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),root))
    finally:
        remove_tree(root)
