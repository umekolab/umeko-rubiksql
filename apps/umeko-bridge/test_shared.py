"""Offline shared service acceptance. Uses real stdio pipes and MCP ClientSession."""
import asyncio
from contextlib import asynccontextmanager, AsyncExitStack
import ctypes
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import mcp
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from rubik import BUSY, WAITING, EMPTY, READY, RECEIVED, choose_port
from test_bridge import Fake
from shared import Service, _read_admin_token, descriptor


class SharedProtocolTests(unittest.TestCase):
    def test_shared_descriptor_does_not_require_token(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            value={'port':30123,'pid':1,'started':2.0,'shared':True}
            (root/'service.json').write_text(json.dumps(value),encoding='utf8')
            self.assertEqual(descriptor(root),value)
            value['shared']=False
            (root/'service.json').write_text(json.dumps(value),encoding='utf8')
            self.assertIsNone(descriptor(root))

    def test_admin_line_accepts_eof_without_newline(self):
        import io
        old=sys.stdin
        try:
            token=secrets.token_urlsafe()
            sys.stdin=io.TextIOWrapper(io.BytesIO(json.dumps(dict(admin_token=token)).encode()))
            self.assertEqual(_read_admin_token(),token)
        finally:
            sys.stdin=old

    def test_host_idle_defaults_disabled(self):
        with patch.dict(os.environ,{},clear=False):
            os.environ.pop('RUBIK_IDLE_SECONDS',None)
            service=Service(host_managed=True,admin_token=secrets.token_urlsafe())
            self.assertEqual(service.idle,0)


class HostJob:
    """One non-breakaway Windows job shared by both simulated host children."""
    def __init__(self):
        from ctypes import wintypes as w
        k=ctypes.WinDLL('kernel32',use_last_error=True)
        self.k=k
        k.CreateJobObjectW.restype=w.HANDLE
        k.OpenProcess.restype=w.HANDLE
        k.CloseHandle.argtypes=[w.HANDLE]
        k.AssignProcessToJobObject.argtypes=[w.HANDLE,w.HANDLE]
        k.SetInformationJobObject.argtypes=[w.HANDLE,w.INT,w.LPVOID,w.DWORD]
        self.handle=k.CreateJobObjectW(None,None)
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION on Windows x64.
        limits=ctypes.create_string_buffer(144)
        w.DWORD.from_buffer(limits,16).value=0x2000
        if not k.SetInformationJobObject(self.handle,9,limits,len(limits)):
            raise ctypes.WinError(ctypes.get_last_error())

    def assign(self,pid):
        h=self.k.OpenProcess(0x101,False,pid)
        try:
            if not self.k.AssignProcessToJobObject(self.handle,h):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            self.k.CloseHandle(h)

    def close(self):
        if self.handle:
            self.k.CloseHandle(self.handle)
            self.handle=None


@asynccontextmanager
async def client(job,env,entry=None,*,frozen=False,stderr=None):
    # Own the pipes so the host (not an SDK per-process job) controls /T
    # and JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE. Use the official MCP codec.
    import anyio
    from mcp import ClientSession
    from mcp.client.stdio import _parse_line
    command=[str(entry)] if frozen else [sys.executable,str(entry or Path(__file__).with_name('rubik.py')),env['RUBIK_HOME']]
    proc=await asyncio.create_subprocess_exec(*command,env=env,stdin=-1,stdout=-1,stderr=stderr,
        creationflags=subprocess.CREATE_NO_WINDOW)
    if job:
        job.assign(proc.pid)
    sender,reader=anyio.create_memory_object_stream(32)
    writer,receiver=anyio.create_memory_object_stream(32)

    async def read():
        async with sender:
            while line:=await proc.stdout.readline():
                await sender.send(_parse_line(line.decode()))

    async def write():
        async with receiver:
            async for msg in receiver:
                raw=msg.message.model_dump_json(by_alias=True,exclude_unset=True)
                packet=json.loads(raw)
                if packet.get('method')=='tools/call':
                    proc.last_id=packet['id']
                proc.stdin.write((raw+'\n').encode())
                await proc.stdin.drain()

    tasks=[asyncio.create_task(f()) for f in (read,write)]
    try:
        async with ClientSession(reader,writer) as session:
            await session.initialize()
            assert len((await session.list_tools()).tools)==4
            yield session,proc
    finally:
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(),2)
        except TimeoutError:
            proc.kill()
            await proc.wait()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)


@unittest.skipUnless(os.name=='nt' and os.environ.get('RUBIK_WEIGHTS'),'Windows with RUBIK_WEIGHTS')
class SharedTests(unittest.TestCase):
    def setUp(self):
        env=patch.dict(os.environ,{'PYTHON_DOTENV_DISABLED':'1'})
        env.start()
        self.addCleanup(env.stop)
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.home=self.root/'store'
        self.path=self.home/'service.json'
        self.file=self.root/'orders.csv'
        self.file.write_text('name,amount\na,42\nb,68\n',encoding='utf8')
        self.keys={m:secrets.token_urlsafe() for m in ('one','two','new')}

    def fake(self):
        fake=ThreadingHTTPServer(('127.0.0.1',choose_port()),Fake)
        self.addCleanup(fake.server_close)
        self.addCleanup(fake.shutdown)
        fake.total=110
        fake.delay=1
        fake.inject=False
        fake.calls=[]
        for k in ('hold_starter','hold_question','release','wording'):
            setattr(fake,k,threading.Event())
        fake.release.set()
        def record(req,auth):
            model=req['model']
            valid=auth=='Bearer '+self.keys.get(model,'missing')
            text=json.dumps(req['messages'],ensure_ascii=False)
            marker=next((v for v in self.keys if 'case-'+v in text),None)
            wording='You revise the wording' in req['messages'][0]['content']
            fake.calls.append((model,valid,marker,wording,time.monotonic()))
        fake.record=record
        threading.Thread(target=fake.serve_forever,daemon=True).start()
        return fake

    def env(self,fake,model):
        return dict(os.environ,RUBIK_HOME=str(self.home),RUBIK_IDLE_SECONDS='3',
                    RUBIK_CHAT_URL=f'http://127.0.0.1:{fake.server_port}/v1',
                    RUBIK_CHAT_KEY=self.keys[model],RUBIK_CHAT_MODEL=model,
                    RUBIK_EMBED_MODEL='bge-base-zh-v1.5')

    async def call(self,c,name,notes=None,**args):
        async def progress(value,total=None,message=None):
            if notes is not None:
                notes.append(message)
        result=await c[0].call_tool(name,args,progress_callback=progress,read_timeout_seconds=110)
        self.assertFalse(result.is_error)
        if name in ('ask','list_data'):
            value=result.structured_content
            if isinstance(value,dict):
                return value.get('result',value)
            return json.loads(result.content[0].text)
        return result.content[0].text

    async def ask(self,c,model,notes=None):
        got=await self.call(c,'ask',notes,question='case-'+model+' 订单的金额总共是多少？')
        self.assertIn('answer',got)
        self.assertTrue(Path(got['csv']).stat().st_size>0)
        self.assertIn('110',got['answer'])
        return got

    async def ready(self,c):
        async with asyncio.timeout(100):
            while True:
                rows=await self.call(c,'list_data')
                if rows and rows[0]['ready'] and rows[0]['suggested_questions']:
                    return
                await asyncio.sleep(.4)

    def processes(self):
        import psutil
        info=json.loads(self.path.read_text('utf8'))
        daemon=psutil.Process(info['pid'])
        children=daemon.children(recursive=True)
        for role in ('engine','embed'):
            self.assertEqual(sum(role in p.cmdline() for p in children),1)
        print('worker tree',[(p.name(),p.ppid()) for p in children])
        return [daemon,*children]

    async def gone(self,group,timeout=15):
        import psutil
        _,alive=await asyncio.to_thread(psutil.wait_procs,group,timeout)
        self.assertFalse(alive)
        print('survivors',len(alive))

    async def kill(self,c):
        result=await asyncio.create_subprocess_exec('taskkill','/pid',str(c[1].pid),'/T','/F',
             stdout=-3,stderr=-3,creationflags=subprocess.CREATE_NO_WINDOW)
        self.assertEqual(await result.wait(),0)
        await c[1].wait()

    async def eof(self,c):
        start=time.monotonic()
        c[1].stdin.close()
        await asyncio.wait_for(c[1].wait(),2)
        elapsed=time.monotonic()-start
        print('stdin EOF ms',round(elapsed*1000))
        self.assertLess(elapsed,.5)

    def test_before_engine(self):
        from rubik import Bridge
        os.environ['RUBIK_HOME']=str(self.home)
        b=Bridge()
        old=b.root/'old.sqlite'
        old.touch()
        b.state['files']['key']=dict(db='live.sqlite',ready=True)
        b.state['retired'].append(dict(db=old.name,detached=True,key='key'))
        b.persist()
        # Simulate a process that did not get to call Bridge.close().
        b.http.close()
        restarted=Bridge()
        try:
            self.assertFalse(old.exists())
            self.assertFalse(restarted.children)
        finally:
            restarted.close()

    def test_shared(self):
        asyncio.run(self.exercise())

    async def exercise(self):
        fake=self.fake()
        job=HostJob()
        self.addCleanup(job.close)
        async with AsyncExitStack() as stack:
            async def open_client(model,server=fake):
                return await stack.enter_async_context(client(job,self.env(server,model)))
            a=await open_client('one')
            b=await open_client('one')
            self.assertFalse(self.home.exists())
            notes=[]
            received,_=await asyncio.gather(
                self.call(a,'add_data_file',notes,path=str(self.file)),self.call(b,'data_status'))
            self.assertEqual(received,RECEIVED)
            self.assertIn(BUSY,notes)
            await self.ready(a)
            await self.ask(a,'one',notes)
            self.assertNotIn(WAITING,notes)
            await self.ask(b,'one')
            group=self.processes()
            print('concurrent cold start one daemon, engine, embed',*[p.pid for p in group])
            # An empty store has no data to query. Exercise cold ask as the
            # first tool on that same store immediately after idle shutdown.
            await self.gone(group)
            notes=[]
            await self.ask(a,'one',notes)
            self.assertIn(BUSY,notes)
            self.assertNotIn(WAITING,notes)
            await self.ask(b,'one')
            group=self.processes()
            print('cold ask, progress and idle peer ok',len(notes))
            other=await open_client('two')
            # Cross a model barrier so no preceding auxiliary traffic can be
            # counted as a request belonging to the concurrent pair.
            await self.call(other,'data_status')
            fake.hold_question.clear()
            fake.release.clear()
            start=len(fake.calls)
            first=asyncio.create_task(self.ask(a,'one'))
            try:
                self.assertTrue(await asyncio.to_thread(fake.hold_question.wait,12))
                second=asyncio.create_task(self.ask(other,'two'))
                await asyncio.sleep(.4)
            finally:
                fake.release.set()
            await asyncio.gather(first,second)
            calls=fake.calls[start:]
            split=next(i for i,x in enumerate(calls) if x[0]=='two')
            for expected,part in [('one',calls[:split]),('two',calls[split:])]:
                self.assertTrue(part and all(m==expected and valid and marker in (None,expected)
                                             for m,valid,marker,_,_ in part))
                self.assertTrue(any(x[2]==expected for x in part))
                self.assertTrue(any(x[3] for x in part))
            self.assertGreaterEqual(calls[split][4]-next(x[4] for x in calls if x[3]),fake.delay)
            print('serialized chat requests including wording',split,len(calls)-split)
            await self.kill(a)
            await self.eof(other)
            fake.delay=5
            fake.wording.clear()
            early = await self.call(b, 'ask', question='case-one 订单金额', delivery='progressive')
            self.assertTrue(early['auxiliary_pending'])
            self.assertTrue(await asyncio.to_thread(fake.wording.wait,3))
            await asyncio.sleep(3.5)
            self.assertTrue(all(p.is_running() for p in group))
            print('survived tree kill and idle deadline during wording')
            await self.gone(group)
            self.assertEqual((await self.call(b,'data_status')).splitlines()[0],READY)
            await self.ask(b,'one')  # wake the on-demand embedding worker
            group=self.processes()
            print('connected client restarted service')
            job.close()
            await self.gone(group)
            self.assertTrue(self.path.exists())
        previous=len(fake.calls)
        fresh=self.fake()
        job=HostJob()
        self.addCleanup(job.close)
        state=self.home/'bridge.json'
        old=self.home/next(iter(json.loads(state.read_text('utf8'))['files'].values()))['db']
        with old.open('rb') as handle:
            self.addCleanup(handle.close)
            await self.restart(job,fresh,fake,previous,state)
        self.assertTrue(old.exists())
        # Without a simulated host job, a second official client still works
        # after the launching stdio process is killed.
        env=self.env(fresh,'new')
        async with client(None,env) as a:
            self.assertEqual((await self.call(a,'data_status')).splitlines()[0],READY)
            await self.ask(a,'new')
            self.assertFalse(old.exists())
            print('post-kill retired file removed')
            group=self.processes()
            params=mcp.StdioServerParameters(command=sys.executable,
                args=[str(Path(__file__).with_name('rubik.py'))],env=env)
            async with mcp.stdio_client(params) as (read,write):
                async with mcp.ClientSession(read,write) as b:
                    await b.initialize()
                    await self.ask(a,'new')
                    await self.kill(a)
                    await self.ask((b,None),'new')
                    self.assertTrue(group[0].is_running())
                    print('official stdio peer survived /T')
                    await self.gone(group)

    async def restart(self,job,fresh,fake,previous,state):
        async with client(job,self.env(fresh,'new')) as c:
            self.assertEqual(await self.call(c,'add_data_file',path=str(self.file)),RECEIVED)
            await self.ready(c)
            await self.ask(c,'new')
            async with asyncio.timeout(20):
                while not any(r.get('detached') for r in json.loads(state.read_text('utf8'))['retired']):
                    await asyncio.sleep(.2)
            self.assertTrue(fresh.hold_starter.is_set() and fresh.hold_question.is_set())
            self.assertTrue(all(x[0]=='new' and x[1] for x in fresh.calls))
            self.assertEqual(len(fake.calls),previous)
            print('stale descriptor recovered, new endpoint and key, old calls 0')
            group=self.processes()
            await self.eof(c)
            job.close()
            await self.gone(group)
