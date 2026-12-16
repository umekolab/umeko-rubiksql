"""Offline release checks. Never use a provider credential or a live model."""
import asyncio
import csv
import gzip
import http.client
import json
import os
from pathlib import Path
import secrets
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import unittest
from contextlib import closing, asynccontextmanager
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from unittest.mock import patch
from urllib.parse import urlsplit

import httpx
import jsonschema
import openpyxl
import psutil
from cryptography.fernet import Fernet
from mcp import types
import shared
import contract
import rubik
import relay
import test_shared
from test_shared import client,HostJob
from ingest import convert


class Checks(unittest.TestCase):
    def test_bypass(self):
        env={'no_proxy':'alpha,localhost','NO_PROXY':'Beta,ALPHA'}
        self.assertEqual(relay.bypass(env,True),{'NO_PROXY':'alpha,localhost,Beta,127.0.0.1,::1'})
        self.assertEqual(relay.bypass(env,False)['no_proxy'],relay.bypass(env,True)['NO_PROXY'])

    def test_replace(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'service.json'
            original=Path.replace
            calls=[]
            def flaky(p,dest):
                calls.append(p)
                if len(calls)==1:
                    raise PermissionError
                return original(p,dest)
            with patch.object(Path,'replace',flaky):
                rubik.save(path,{'ok':True})
                rubik.save(path,{'ok':False})
            self.assertEqual(len(set(calls)),2)
            self.assertFalse(json.loads(path.read_text())['ok'])

    def test_port_and_version(self):
        with relay.bind() as occupied, relay.bind(occupied.getsockname()[1]) as free:
            self.assertNotEqual(occupied.getsockname(),free.getsockname())
        newer=dict(shared.identity(),version='0.2.0')
        self.assertTrue(shared.compatible(newer,shared.identity()))
        for field in ('model','weights'):
            self.assertFalse(shared.compatible(newer,dict(shared.identity(),**{field:'other'})))
        ranks=[shared.rank(dict(version=v)) for v in ('0.1.0-rc1','0.1.0','0.2.0-rc1')]
        self.assertLess(ranks[0],ranks[1])
        self.assertLess(ranks[1],ranks[2])
        self.assertFalse(shared.compatible(shared.identity(),newer))
        latest=dict(shared.identity(),service_mtime=time.time_ns()+1000000000)
        self.assertTrue(shared.compatible(latest,shared.identity()))
        self.assertFalse(shared.compatible(shared.identity(),latest))
        self.assertFalse(shared.compatible(shared.identity(),dict(shared.identity(),model='other')))

    def test_missing_chat(self):
        with patch.dict(os.environ,{'RUBIK_CHAT_URL':''}),patch.object(shared,'discover') as discover:
            result=asyncio.run(shared.proxy(None,'data_status',{}))
            self.assertTrue(result.is_error)
            self.assertIsNone(result.structured_content)
            discover.assert_not_called()

    def test_discovery_deadlines_and_export_header(self):
        import base64
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        async def check(failure,folder):
            now=[10]
            deadlines=[]
            exports=[]
            def discover(until):
                deadlines.append(until)
                if failure=='timeout':
                    raise TimeoutError
                return dict(port=30001,token='local')
            @asynccontextmanager
            async def transport(url,http_client):
                exports.append(base64.b64decode(http_client.headers['X-Rubik-Export-Dir']).decode())
                yield None,None
            async def call(*args,**kwargs):
                if len(deadlines)==1:
                    now[0]+=200
                    if failure=='disconnect':
                        raise httpx.ReadError('offline')
                    return contract.result(rubik.START_ERROR)
                return contract.result(rubik.READY)
            @asynccontextmanager
            async def session(*args):
                yield SimpleNamespace(initialize=AsyncMock(),call_tool=call)
            ctx=SimpleNamespace(request_context=SimpleNamespace(request_id=1))
            with patch.dict(os.environ,RUBIK_CHAT_URL='http://localhost',RUBIK_CHAT_MODEL='offline',
                            RUBIK_CHAT_KEY='local',RUBIK_EXPORT_DIR=folder), \
                 patch.object(shared,'time',SimpleNamespace(monotonic=lambda:now[0])), \
                 patch.object(shared,'discover',discover),patch('mcp.ClientSession',session), \
                 patch('mcp.client.streamable_http.streamable_http_client',transport):
                result=await shared.proxy(ctx,'ask',{})
            self.assertEqual(result.is_error,failure=='timeout')
            self.assertEqual(deadlines,[70] if failure=='timeout' else [70,270])
            if exports:
                self.assertEqual(exports,[os.path.abspath('导出') if folder.strip() else '']*2)
        for mode,folder in [('timeout',''),('disconnect',' 导出 '),('reply',''),('reply','  ')]:
            with self.subTest(mode=mode,folder=folder):
                asyncio.run(check(mode,folder))

    def test_idle_inflight(self):
        async def check():
            from types import SimpleNamespace
            service=shared.Service()
            service.idle=.05
            gate=asyncio.Event()
            async def app(*_):
                await gate.wait()
            server=SimpleNamespace(should_exit=False)
            receive=asyncio.Queue()
            work=asyncio.create_task(service.handle_http(app,SimpleNamespace(headers={}),{},receive.get,None))
            watch=asyncio.create_task(service.idle_watch(server))
            await asyncio.sleep(.4)
            self.assertFalse(server.should_exit)
            gate.set()
            await work
            await asyncio.wait_for(watch,2)
        asyncio.run(check())

    def test_retry_wait(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,RUBIK_HOME=d),closing(rubik.Bridge()) as b:
            b.available.set()
            b.state['files']['x']=dict(ready=True,starter_done=False,starter='failed',retry_at=time.time()+900)
            self.assertTrue(b.background())
            self.assertFalse(b.background(switch=True))
            b.state['files']['x']['starter']='none'
            self.assertFalse(b.background(switch=True))
            b.state['files']['x'].update(awaiting_refresh=True,retry_at=None)
            self.assertTrue(b.background(switch=True))
            b.state['files']['x']['starter']='running'
            self.assertTrue(b.background(switch=True))

    def test_relay_headers(self):
        import tempfile
        hits=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*a):
                pass
            def do_POST(self):
                hits.append(self.path)
                body=gzip.compress(b'{"ok":true}')
                self.send_response(429)
                self.send_header('Content-Type','application/json')
                self.send_header('Connection','close, X-Hop')
                self.send_header('X-Hop','remove')
                self.send_header('Content-Encoding','gzip')
                self.send_header('Content-Length',str(len(body)))
                for h in ('Retry-After','Retry-After-Ms','X-Ms-Retry-After-Ms'):
                    self.send_header(h,'5')
                self.end_headers()
                self.wfile.write(body)
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,relay.bypass(os.environ)), \
             ThreadingHTTPServer(('127.0.0.1',rubik.choose_port()),Handler) as server, \
             closing(relay.Relay(Path(d))) as gateway,httpx.Client(trust_env=False) as cli:
            threading.Thread(target=server.serve_forever,daemon=True).start()
            try:
                url=f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
                entry=gateway.entry((url,'first','model'))
                self.assertNotEqual(entry['base_url'],gateway.entry((url,'second','model'))['base_url'])
                endpoint=entry['base_url']+'/chat/completions'
                for h in ({},{'Authorization':'Bearer wrong'}):
                    self.assertEqual(cli.post(endpoint,headers=h).status_code,401)
                self.assertEqual(hits,[])
                r=cli.post(endpoint,headers={'Authorization':'Bearer '+entry['api_key']})
                self.assertEqual((r.status_code,r.json(),hits),(429,{'ok':True},['/v1/chat/completions']))
                for h in ('Retry-After','Retry-After-Ms','X-Ms-Retry-After-Ms'):
                    self.assertEqual(r.headers[h],'5')
                self.assertEqual(r.headers['content-type'],'application/json')
                self.assertFalse({'content-encoding','content-length','x-hop'} & set(r.headers))
                with self.assertRaises(ValueError):
                    gateway.entry(('http://','bad','model'))
                with patch.object(relay,'completion',side_effect=ValueError):
                    r=cli.post(endpoint,headers={'Authorization':'Bearer '+entry['api_key']})
                    self.assertEqual(r.status_code,502)
            finally:
                server.shutdown()


def matching(home):
    for proc in psutil.process_iter(['cmdline'],ad_value=None):
        if any(str(home).lower() in arg.lower() for arg in proc.info['cmdline'] or []):
            yield proc


def dbrows(home,query,*params):
    with closing(sqlite3.connect((home/'data'/'engine.db').as_uri()+'?mode=ro',uri=True)) as db:
        return db.execute(query,params).fetchall()


async def until(fn,timeout=30):
    async with asyncio.timeout(timeout):
        while not (value:=fn()):
            await asyncio.sleep(.04)
        return value


@unittest.skipUnless(os.name=='nt' and os.environ.get('RUBIK_WEIGHTS'),'Windows integration')
class Integration(test_shared.SharedTests):
    test_shared=test_before_engine=None

    def setUp(self):
        super().setUp()
        self.job=HostJob()
        self.addCleanup(self.stop)
        self.addCleanup(self.job.close)
        self.homes=[self.home]

    def stop(self):
        for home in self.homes:
            _,alive=psutil.wait_procs(list(matching(home)),timeout=6)
            self.assertFalse(alive)
            print('all processes matching home after close',len(alive))

    def state(self):
        return json.loads((self.home/'bridge.json').read_text('utf8'))

    def info(self):
        return json.loads(self.path.read_text('utf8'))

    def start(self,env):
        return client(self.job,dict(env,RUBIK_IDLE_SECONDS='80'))

    def endpoint(self,path,verb='GET',headers=None):
        info=self.info()
        with httpx.Client(trust_env=False) as cli:
            return cli.request(verb,shared.address(info)+path,headers=shared.headers(info) if headers is None else headers)

    async def status(self,c,source=None):
        if not hasattr(self,'schema'):
            self.schema=next(t.output_schema for t in (await c[0].list_tools()).tools if t.name=='data_status')
            dest=os.environ.get('SCHEMA_FILE')
            if dest:
                Path(dest).write_text(json.dumps(self.schema,ensure_ascii=False,indent=2),'utf8')
        res=await c[0].call_tool('data_status',dict(source=source))
        self.assertFalse(res.is_error)
        data=res.structured_content
        jsonschema.validate(data,self.schema)
        line=res.content[0].text.splitlines()[0]
        f=data['file']
        if not f:
            self.assertEqual(line,rubik.SOURCE_ERROR if source else rubik.EMPTY)
            self.assertEqual(data['error_code'],'source_not_found' if source else None)
        else:
            expected={'ready':rubik.READY,'received':rubik.RECEIVED,'reading':rubik.READING,
                      'learning':rubik.LEARNING,'resuming':rubik.RESUMING,'rebuilding':rubik.REBUILD,
                      'failed':rubik.FILE_ERROR if f['error_code']=='file_error' else rubik.BUILD_ERROR}
            self.assertEqual(line,expected[f['state']].format(pct=f['progress']))
        return data

    async def learn(self,c,path,target='ready'):
        self.assertEqual(await self.call(c,'add_data_file',path=str(path)),rubik.RECEIVED)
        states=[]
        async with asyncio.timeout(360):
            while True:
                f=(await self.status(c))['file']
                if f['state'] not in states:
                    states.append(f['state'])
                    print('state',f['state'],f['progress'],f['error_code'],flush=True)
                if f['state'] in ('failed','ready'):
                    self.assertEqual(f['state'],target)
                    return f
                await asyncio.sleep(.25)

    async def settled(self):
        await until(lambda: not dbrows(self.home,"SELECT 1 FROM runs WHERE status='running' UNION SELECT 1 FROM run_events WHERE type='done' AND json_extract(payload_json,'$.auxiliary_pending')=1"),45)

    def test_sessions(self):
        asyncio.run(self.sessions())

    def test_bad_url_then_long_retry(self):
        asyncio.run(self.long_retry())

    async def long_retry(self):
        fake=self.fake()
        env=self.env(fake,'one')
        for bad in ('http://','example.invalid/v1'):
            async with self.start(dict(env,RUBIK_CHAT_URL=bad)) as c:
                start=time.monotonic()
                result=await c[0].call_tool('data_status',{})
                elapsed=time.monotonic()-start
                self.assertTrue(result.is_error)
                self.assertEqual(result.content[0].text,rubik.START_ERROR)
                self.assertLess(elapsed,5)
                self.assertFalse(self.path.exists())
                self.assertFalse(any('engine' in p.cmdline() or 'embed' in p.cmdline()
                                     for p in matching(self.home)))
                print('bad URL rejected seconds',round(elapsed,3))
        async with self.start(env) as c:
            await self.learn(c,self.file)
            await self.ready(c)
            original=fake.record
            held=threading.Event()
            release=threading.Event()
            def delay(req,auth):
                original(req,auth)
                if not held.is_set() and 'case-one' in json.dumps(req['messages']):
                    held.set()
                    release.wait(100)
            fake.record=delay
            worker=next(p for p in matching(self.home) if 'engine' in p.cmdline())
            start=time.monotonic()
            pending=asyncio.create_task(self.ask(c,'one'))
            try:
                self.assertTrue(await asyncio.to_thread(held.wait,15))
                await asyncio.sleep(62)
                self.assertFalse(pending.done())
                subprocess.run(['taskkill','/pid',str(worker.pid),'/T','/F'],check=True,
                               stdout=-3,creationflags=subprocess.CREATE_NO_WINDOW)
                elapsed=time.monotonic()-start
            finally:
                release.set()
            await pending
            replacement=next(p for p in matching(self.home) if 'engine' in p.cmdline())
            self.assertNotEqual(worker.pid,replacement.pid)
            print('long ask kill and success seconds',round(elapsed,3),round(time.monotonic()-start,3))

    async def sessions(self):
        fake=self.fake()
        fake.delay=.15
        env=self.env(fake,'one')
        env['RUBIK_EXPORT_DIR']=str(self.root/'导出')
        second=dict(env,RUBIK_EXPORT_DIR=str(self.root/'another'))
        async with self.start(env) as a,self.start(second) as b:
            self.assertIsNone((await self.status(a))['file'])
            await self.status(a,'missing')
            self.assertEqual(self.endpoint('/health',headers={}).status_code,401)
            self.assertEqual(self.endpoint('/health',headers={'Authorization':'Bearer wrong'}).status_code,401)
            bad=self.root/'unreadable.xlsx'
            bad.write_text('bad')
            self.assertEqual((await self.learn(a,bad,'failed'))['error_code'],'file_error')
            await self.learn(a,self.file)
            await until(lambda: any(f['starter_done'] and f['ready'] for f in self.state()['files'].values()),120)
            initial=self.state()
            sid=initial['files'][os.path.normcase(str(self.file))]['engine_id']
            for c,directory in ((a,'导出'),(b,'another')):
                self.assertEqual(Path((await self.ask(c,'one'))['csv']).parent,self.root/directory)
            await self.settled()
            await self.eof(a)
            start=len(fake.calls)
            async with self.start(self.env(fake,'two')) as changed:
                self.assertEqual(Path((await self.ask(changed,'two'))['csv']).parent,self.home/'exports')
                await self.settled()
                self.assertTrue(all(m=='two' and valid for m,valid,*_ in fake.calls[start:]))
                n=len(fake.calls)
                await self.ask(b,'one')
                await self.settled()
                self.assertTrue(all(m=='one' and valid for m,valid,*_ in fake.calls[n:]))
                self.assertEqual(initial['files'],self.state()['files'])
                print('model switch no rebuild, different exports ok')
            deny=self.root/'deny'
            deny.mkdir()
            def acl(*args):
                subprocess.run(['icacls',str(deny),*args],stdout=-3,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
            who=os.environ['USERNAME']
            acl('/deny',who+':(W)')
            try:
                for invalid in (self.file,deny):
                    async with self.start(dict(env,RUBIK_EXPORT_DIR=str(invalid))) as c:
                        self.assertEqual(Path((await self.ask(c,'one'))['csv']).parent,self.home/'exports')
                print('file / denied ACL fallbacks ok')
            finally:
                acl('/remove:d',who)
            await self.settled()
            await self.interruptions(b,fake,env)
            await self.settled()
            old=self.info()['pid']
            self.endpoint('/retire','POST')
            await self.status(b)
            self.assertNotEqual(old,self.info()['pid'])
            print('retirement window recovered')
            for role in ('engine','embed'):
                worker=next(p for p in matching(self.home) if role in p.cmdline())
                subprocess.run(['taskkill','/pid',str(worker.pid),'/T','/F'],check=True,stdout=-3,creationflags=subprocess.CREATE_NO_WINDOW)
                self.assertEqual((await self.status(b,self.file.name))['file']['source_id'],sid)
                print(role,'recovered')
            before=self.state()
            self.job.close()
            await self.gone(list(matching(self.home)))
        key=before['secret']
        before['secret']=key.rstrip('=')
        (self.home/'bridge.json').write_text(json.dumps(before),'utf8')
        old=secrets.token_urlsafe()
        with closing(sqlite3.connect(self.home/'data'/'engine.db')) as db:
            db.execute('UPDATE chat_models SET api_key_enc=?',(Fernet(key).encrypt(old.encode()).decode(),))
            db.commit()
        self.job=HostJob()
        self.addCleanup(self.job.close)
        async with self.start(env) as c:
            await self.ask(c,'one')
            self.assertTrue(self.state()['secret']==key)
            rows=dbrows(self.home,'SELECT api_key_enc,base_url FROM chat_models')
            self.assertTrue(rows and all(Fernet(key).decrypt(enc.encode()).decode() not in [old,*self.keys.values()]
                                      and '/relay/' in url for enc,url in rows))
            self.assertTrue(all(not any(k in arg for k in self.keys.values()) for p in matching(self.home) for arg in p.cmdline()))
            self.job.close()
            await self.gone(list(matching(self.home)))
            self.assertTrue(all(not any(k.encode() in f.read_bytes() for k in self.keys.values())
                                for f in self.home.rglob('*') if f.is_file()))
            print('unpadded restart and historical entry replacement ok')

    async def interruptions(self,b,fake,env):
        def running():
            rows=dbrows(self.home,"SELECT id FROM runs WHERE status='running'")
            return rows[0][0] if rows else None
        for mode in ('stop','eof','kill'):
            await self.settled()
            fake.release.clear()
            fake.hold_question.clear()
            async with self.start(env) as c:
                task=asyncio.create_task(self.call(c,'ask',question='case-one 订单金额合计？'))
                try:
                    self.assertTrue(await asyncio.to_thread(fake.hold_question.wait,20))
                    rid=running()
                    self.assertTrue(rid)
                    if mode=='stop':
                        async with self.start(self.env(fake,'two')) as queued:
                            waiting=asyncio.create_task(self.call(queued,'ask',question='case-two 排队测试'))
                            await asyncio.sleep(1)
                            start=time.monotonic()
                            await self.status(b)
                            await self.call(b,'list_data')
                            self.assertLess(time.monotonic()-start,4)
                            await self.kill(queued)
                            await asyncio.gather(waiting,return_exceptions=True)
                        count=len(fake.calls)
                        start=time.monotonic()
                        await c[0].send_notification(types.CancelledNotification(
                            params=types.CancelledNotificationParams(request_id=c[1].last_id)))
                        await until(lambda: dbrows(self.home,"SELECT 1 FROM runs WHERE id=? AND status='cancelled'",rid),15)
                        print('cancel to cancelled ms',round((time.monotonic()-start)*1000))
                    elif mode=='eof':
                        await self.eof(c)
                    else:
                        await self.kill(c)
                finally:
                    fake.release.set()
                    task.cancel()
                    await asyncio.gather(task,return_exceptions=True)
                if mode=='stop':
                    await asyncio.sleep(1)
                    self.assertEqual(count,len(fake.calls))
                    await self.ask(c,'one')
                else:
                    await until(lambda: dbrows(self.home,"SELECT 1 FROM runs WHERE id=? AND status='done'",rid))
                    print(mode,'accepted ask done')
                self.assertFalse(dbrows(self.home,"SELECT 1 FROM runs WHERE question LIKE '%排队测试%'"))

    def test_proxy(self):
        asyncio.run(self.proxies())

    async def proxies(self):
        fake=self.fake()
        fake.delay=.1
        hits=[]
        class Proxy(BaseHTTPRequestHandler):
            def log_message(self,*_):
                pass
            def do_POST(self):
                url=urlsplit(self.path)
                hits.append((url.hostname,url.path))
                if url.hostname!='chat-only.invalid':
                    self.send_error(403)
                    return
                data=self.rfile.read(int(self.headers['content-length']))
                with closing(http.client.HTTPConnection('127.0.0.1',fake.server_port)) as conn:
                    conn.request('POST',url.path,data,{'Authorization':self.headers['Authorization']})
                    res=conn.getresponse()
                    self.send_response(res.status)
                    self.send_header('Content-Type',res.getheader('Content-Type'))
                    self.end_headers()
                    self.wfile.write(res.read())
        stub=ThreadingHTTPServer(('127.0.0.1',rubik.choose_port()),Proxy)
        self.addCleanup(stub.server_close)
        self.addCleanup(stub.shutdown)
        threading.Thread(target=stub.serve_forever,daemon=True).start()
        for case in ('closed','socks','stub'):
            self.home=self.root/case
            self.homes.append(self.home)
            self.path=self.home/'service.json'
            env=self.env(fake,'one')
            port=stub.server_port if case=='stub' else rubik.choose_port()
            for name in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','NO_PROXY'):
                protocol='socks5' if name=='ALL_PROXY' and case=='socks' else 'http'
                value='intranet.local,localhost' if name=='NO_PROXY' else f'{protocol}://127.0.0.1:{port}'
                env[name]=env[name.lower()]=value
            if case=='stub':
                env['RUBIK_CHAT_URL']='http://chat-only.invalid/v1/chat/completions'
            fake.calls.clear()
            async with self.start(env) as c:
                await self.learn(c,self.file)
                await self.ready(c)
                await self.ask(c,'one')
                await self.settled()
                for role in ('engine','embed'):
                    process=next(p for p in matching(self.home) if role in p.cmdline())
                    value=process.environ()['NO_PROXY']
                    print(case,role,value)
                    self.assertEqual(value,'intranet.local,localhost,127.0.0.1,::1')
                if case=='stub':
                    self.assertEqual(len(hits),len(fake.calls))
                    self.assertEqual(set(hits),{('chat-only.invalid','/v1/chat/completions')})
                    print('stub hits',len(hits))
                else:
                    self.assertFalse(hits)
            self.job.close()
            await self.gone(list(matching(self.home)))
            self.job=HostJob()
            self.addCleanup(self.job.close)

    def test_failed_build(self):
        asyncio.run(self.failed_build())

    async def failed_build(self):
        # Description generation deliberately degrades on a chat 401.
        # Use a faulting embedding endpoint after a real verified ONNX probe.
        fake=self.fake()
        env=self.env(fake,'one')
        faults=[]
        class Fault(BaseHTTPRequestHandler):
            def log_message(self,*a):
                pass
            def do_POST(self):
                body=self.rfile.read(int(self.headers['Content-Length']))
                if self.server.armed:
                    faults.append(1)
                    self.send_error(401)
                    return
                with httpx.Client(trust_env=False) as cli:
                    response=cli.post(upstream+'/embeddings',content=body,headers={'Content-Type':'application/json'})
                self.send_response(response.status_code)
                self.send_header('Content-Type','application/json')
                self.end_headers()
                self.wfile.write(response.content)
        async with self.start(env) as c:
            await self.status(c)
            engine=next(p for p in matching(self.home) if 'engine' in p.cmdline()).environ()
            with httpx.Client(base_url='http://127.0.0.1:'+engine['RUBIK_PORT']+'/v1/',
                              headers={'Authorization':'Bearer '+engine['RUBIK_API_TOKEN']},
                              trust_env=False,timeout=30) as api:
                async with asyncio.timeout(30):
                    while not (entries:=[x for x in api.get('embeddings').raise_for_status().json() if x['is_active']]):
                        await asyncio.sleep(.2)
                entry=entries[0]
                upstream=entry['base_url']
                with ThreadingHTTPServer(('127.0.0.1',rubik.choose_port()),Fault) as server:
                    server.armed=False
                    threading.Thread(target=server.serve_forever,daemon=True).start()
                    try:
                        candidate=api.post('embeddings',json=dict(name='check',model=entry['model'],
                            dimension=entry['dimension'],base_url=f'http://127.0.0.1:{server.server_port}/v1',
                            api_key='local')).raise_for_status().json()
                        api.post('embeddings/test',json=dict(id=candidate['id'])).raise_for_status()
                        api.post('embeddings/'+candidate['id']+'/activate',json=dict(rebuild=True)).raise_for_status()
                        server.armed=True
                        row=await self.learn(c,self.file,'failed')
                        self.assertTrue(faults)
                        self.assertEqual(row['error_code'],'build_error')
                        job=next(iter(self.state()['files'].values()))['job']
                        self.assertEqual(api.get('jobs/'+job).raise_for_status().json()['status'],'failed')
                        print('MCP failed build confirmed')
                    finally:
                        server.shutdown()

    def test_exit_and_multiple_homes(self):
        async def check():
            fake=self.fake()
            env=self.env(fake,'one')
            second=self.root/'second'
            self.homes.append(second)
            env['RUBIK_IDLE_SECONDS']='80'
            older=self.root/'older'
            older.mkdir()
            for name in ('rubik.py','shared.py','relay.py','contract.py','ingest.py','embed.py'):
                shutil.copyfile(Path(__file__).with_name(name),older/name)
                os.utime(older/name,(1000000000,1000000000))
            async with client(self.job,env,older/'rubik.py') as a,self.start(dict(env,RUBIK_HOME=str(second))) as b:
                await asyncio.gather(self.status(a),self.status(b))
                other=json.loads((second/'service.json').read_text('utf8'))
                self.assertNotEqual(self.info()['pid'],other['pid'])
                self.assertNotEqual(self.info()['port'],other['port'])
                info=self.info()
                async with self.start(env) as newer:
                    await self.status(newer)
                    latest=self.info()
                    self.assertNotEqual(latest['pid'],info['pid'])
                    await self.status(a)
                    self.assertEqual(self.info()['pid'],latest['pid'])
                    self.assertEqual(sum('engine' in p.cmdline() for p in matching(self.home)),1)
                    print('newer took over; older used same daemon')
                info=self.info()
                # Dispatch exactly in the retiring window.
                self.endpoint('/retire','POST')
                await self.status(a)
                self.assertNotEqual(self.info()['pid'],info['pid'])
                self.assertIsNone((await self.status(b))['file'])
        asyncio.run(check())


@unittest.skipUnless(os.name=='nt' and os.environ.get('FAKE_CHAT') and os.environ.get('RUBIK_WEIGHTS'),'scripted fixtures')
class Scripted(Integration):
    test_bad_url_then_long_retry=None
    test_proxy=test_sessions=test_failed_build=test_exit_and_multiple_homes=None

    def test_workbooks(self):
        asyncio.run(self.exercise_books())

    async def exercise_books(self):
        from test_shared import HostJob
        folder=Path(os.environ['FAKE_CHAT'])
        data=Path(os.environ['TEST_DATA'])
        book=openpyxl.Workbook()
        ws=book.active
        ws.title='销售 明细'
        ws.append(['2020年销量','单价(元)','[备注]','a-b','a.b','a/b','order','select','group',
                   '销售 明细','销售-明细',None,'长'*200,'长'*199+'乙'])
        ws.append(list(range(1,15)))
        for name in ('销售-明细','order'):
            ws=book.create_sheet(name)
            ws.append(['select','group'])
            ws.append([15,16])
        file=self.root/'tricky.xlsx'
        book.save(file)
        path=self.root/'names.sqlite'
        tables=convert(file,path)
        self.assertEqual(tables,['销售_明细','销售_明细_2','_order'])
        with closing(sqlite3.connect(path)) as db:
            cols=[r[1] for r in db.execute('PRAGMA table_info(销售_明细)')]
            self.assertEqual(cols,['_2020年销量','单价_元','备注','a_b','a_b_2','a_b_3','_order','_select','_group',
                                   '销售_明细','销售_明细_2','列12','长'*64,'长'*62+'_2'])
            sql='SELECT '+'+'.join('t.'+x for x in cols)+'+u._select+v._group AS 合计 FROM 销售_明细 t CROSS JOIN 销售_明细_2 u CROSS JOIN _order v'
            self.assertEqual(db.execute(sql).fetchone()[0],136)
        custom=self.root/'custom.json'
        custom.write_text(json.dumps(dict(workbook=file.name,entries=[dict(id='S01',question='这些值相加是多少？',
            sql=sql,answer='合计为 {value}。',row_count=1,order='multiset',gold='gold.csv')])),encoding='utf8')
        port=rubik.choose_port()
        server=subprocess.Popen([sys.executable,str(folder/'fake_chat.py'),'--port',str(port),'--scenario',
            str(folder/'history.json'),'--scenario',str(folder/'realty.json'),'--scenario',str(custom)],
            cwd=self.root,creationflags=subprocess.CREATE_NO_WINDOW,stdout=-3)
        try:
            env=dict(os.environ,RUBIK_CHAT_KEY=secrets.token_urlsafe(),RUBIK_CHAT_URL=f'http://127.0.0.1:{port}/v1',
                     RUBIK_CHAT_MODEL='fake',RUBIK_HOME=str(self.home),RUBIK_EMBED_MODEL='bge-base-zh-v1.5')
            async with self.start(env) as c:
                pending=asyncio.create_task(self.status(c))
                await until(self.path.exists)
                versions=self.endpoint('/health').json()['versions']
                self.assertIsNone(versions['engine'])
                self.assertIsNone(versions['schema'])
                await pending
                for book_path,question,count in ((file,'[S01] 这些值相加是多少？',1),(data/'history.xlsx','[H01] 这批通报里一共有多少条记录？',1),
                    (data/'realty.xlsx','[R09] 列出臺中市所有交易的编号、交易年月日、总价元，按编号升序。',14164)):
                    current=await self.learn(c,book_path)
                    status=await self.status(c)
                    version=status['versions']
                    self.assertEqual(version,self.endpoint('/health').json()['versions'])
                    self.assertEqual(version['schema'],36)
                    self.assertEqual(version['engine'],'0.1.0')
                    self.assertEqual(version['embed_model'],env['RUBIK_EMBED_MODEL'])
                    print('versions',version)
                    if book_path==file:
                        await self.ready(c)
                        starters=(await self.status(c))['file']['starters']
                        self.assertTrue(starters)
                        print('tricky starters',json.dumps(starters,ensure_ascii=False))
                    result=await self.call(c,'ask',question=question)
                    self.assertTrue(result.get('csv'))
                    with open(result['csv'],encoding='utf-8-sig',newline='') as out:
                        items=list(csv.reader(out))[1:]
                    self.assertEqual(len(items),count)
                    if book_path==file:
                        self.assertEqual(items[0],['136'])
                    if count>1000:
                        print('export windows',dbrows(self.home,'SELECT created_at,updated_at,status FROM result_exports WHERE run_id=?',result['run_id']))
                        again=asyncio.create_task(self.call(c,'ask',question=question))
                        async with asyncio.timeout(100):
                            while not again.done():
                                exporting=dbrows(self.home,"SELECT export_id FROM result_exports WHERE status IN ('queued','running')")
                                if exporting:
                                    eid=exporting[0][0]
                                    await c[0].send_notification(types.CancelledNotification(
                                        params=types.CancelledNotificationParams(request_id=c[1].last_id)))
                                    state=await until(lambda: dbrows(self.home,"SELECT status FROM result_exports WHERE export_id=? AND status NOT IN ('running','queued')",eid))
                                    print('export stop outcome',state[0][0])
                                    self.assertIn(state[0][0],('cancelled','success'))
                                    break
                                await asyncio.sleep(.015)
                            else:
                                print('export completed before Stop')
                        again.cancel()
                        await asyncio.gather(again,return_exceptions=True)
                    print('scripted',book_path.name,count)
        finally:
            server.terminate()
            server.wait()
