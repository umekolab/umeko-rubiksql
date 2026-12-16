"""One loopback Streamable HTTP service per data directory, with stdio adapters."""
import asyncio
import base64
from collections import deque
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
import time

import httpx
from relay import bind,bypass,validate_url
from typing import Annotated
from filelock import FileLock

from rubik import Bridge, BUSY, WAITING, START_ERROR, choose_port, save
from rubik import MAX_HOME_LENGTH, MAX_HB_HOME_LENGTH, code_page, checked_path, resolve_homes, weights_path

inflight=set()
cancelled=set()
CHAT = ('URL','KEY','MODEL')


def executable():
    if getattr(sys,'frozen',False):
        return Path(sys.executable).resolve()
    return Path(__file__).with_name('rubik.py').resolve()


def identity(homes=None):
    homes=homes or resolve_homes()
    exe=executable()
    from contract import VERSION
    return dict(version=VERSION,hb_root=str(homes.hb_root),hb_home=str(homes.profile),
                executable=str(exe),mtime=exe.stat().st_mtime_ns,
                interpreter=sys.executable,
                service_mtime=None if getattr(sys,'frozen',False) else Path(__file__).stat().st_mtime_ns,
                weights=str(weights_path().resolve()),
                model=os.environ.get('RUBIK_EMBED_MODEL','bge-small-zh-v1.5'))


def launch(role,homes):
    cmd=[sys.executable]
    if not getattr(sys,'frozen',False):
        cmd.append(str(executable()))
    env={k:v for k,v in os.environ.items() if not k.startswith('RUBIK_CHAT_')}
    homes.apply(env)
    env=bypass(env)
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    if role=='daemon' and os.name=='nt':
        flags |= 0x00000008 | subprocess.CREATE_NEW_PROCESS_GROUP  # DETACHED_PROCESS
    proc=subprocess.Popen(cmd+[role,str(homes.root)],env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL,close_fds=True,creationflags=flags,
                          start_new_session=os.name!='nt' and role=='daemon')
    if role=='launch-daemon' and proc.wait(timeout=15):
        raise RuntimeError


def descriptor(root):
    try:
        info=json.loads((root/'service.json').read_text('utf8'))
        if not (30000<=info['port']<40000 and info['pid']>0 and info['token']):
            return None
        return info
    except (OSError,ValueError,KeyError,TypeError):
        return None


def address(info):
    return 'http://127.0.0.1:'+str(info['port'])


def headers(info):
    return {'Authorization':'Bearer '+info['token']}


def health(client,info):
    if not info:
        return False
    try:
        r=client.get(address(info)+'/health',headers=headers(info),timeout=httpx.Timeout(2,connect=.25))
        data=r.json()
        return r.is_success and data['pid']==info['pid'] and data['started']==info['started'] and data
    except (httpx.HTTPError,ValueError,KeyError,TypeError):
        return False


def rank(info):
    match=re.fullmatch(r'(\d+)\.(\d+)\.(\d+)(-[a-z0-9-]+)?',info.get('version') or '')
    version=tuple(map(int,match.groups()[:3])) if match else (0,0,0)
    return version,bool(match and not match[4]),max(info.get('mtime') or 0,info.get('service_mtime') or 0)


def compatible(info,expected):
    def same_path(key):
        value=info.get(key)
        return isinstance(value,str) and bool(value) and os.path.normcase(value)==os.path.normcase(expected[key])

    if info.get('model')!=expected['model'] or not same_path('weights') or not same_path('hb_root'):
        return False
    # A newer service owns the layout decision for the same host root.
    if rank(info)>rank(expected):
        return True
    return rank(info)==rank(expected) and all(same_path(k) for k in ('hb_home','executable','interpreter'))


def discover(until,homes):
    root=homes.root
    root.mkdir(parents=True,exist_ok=True)
    expected=identity(homes)
    with httpx.Client(timeout=2,trust_env=False) as client:
        while time.monotonic()<until:
            info=descriptor(root)
            live=health(client,info)
            if live:
                if not live.get('exiting'):
                    if compatible(info,expected):
                        return info
                    try:
                        client.post(address(info)+'/retire',headers=headers(info))
                    except httpx.HTTPError:
                        pass
                time.sleep(.15)
                continue
            with FileLock(root/'start.lock',timeout=max(0,until-time.monotonic())):
                if health(client,descriptor(root)):
                    continue
                launch('launch-daemon',homes)
                while time.monotonic()<until:
                    if health(client,descriptor(root)):
                        break
                    time.sleep(.1)
        raise TimeoutError

def error(name):
    from contract import result
    return result(START_ERROR)


async def notice(ctx,seconds,message):
    try:
        await ctx.report_progress(seconds,message=message)
    except Exception:
        # A disconnected caller must not release the model while its task runs.
        pass


def tools(dispatch):
    from contract import Status,CallToolResult
    from mcp.server.mcpserver import MCPServer, Context
    mcp=MCPServer('rubik',log_level='WARNING')

    @mcp.tool()
    async def add_data_file(path: str, ctx: Context) -> str:
        """学习本地 Excel 或 CSV 文件，传入附件的绝对路径。"""
        return await dispatch(ctx,'add_data_file',dict(path=path))

    @mcp.tool()
    async def data_status(ctx: Context, source: str | None = None) -> Annotated[CallToolResult,Status]:
        """返回学习进度，默认最近添加的数据。"""
        return await dispatch(ctx,'data_status',dict(source=source))

    @mcp.tool()
    async def list_data(ctx: Context) -> list[dict] | str:
        """列出可以引用的数据源、文件名和进度。"""
        return await dispatch(ctx,'list_data',{})

    @mcp.tool()
    async def ask(question: str, ctx: Context, source: str | None = None, run_id: str | None = None) -> dict:
        """提问，或用 run_id 回答澄清问题。返回所用文件、答案、SQL 和完整 CSV 路径。"""
        return await dispatch(ctx,'ask',dict(question=question,source=source,run_id=run_id))
    return mcp


async def proxy(ctx,name,args):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    import anyio
    import httpx2

    async def progress(value,total=None,message=None):
        await notice(ctx,value,message)

    if not all(os.environ.get('RUBIK_CHAT_'+key) for key in CHAT):
        return error(name)
    try:
        validate_url(os.environ['RUBIK_CHAT_URL'])
    except (ValueError,httpx.InvalidURL):
        return error(name)
    homes=resolve_homes()
    if homes is None:
        return error(name)
    folder=os.environ.get('RUBIK_EXPORT_DIR','').strip() if name=='ask' else ''
    if folder:
        folder=str(checked_path('RUBIK_EXPORT_DIR',folder) or '')
    call_id=secrets.token_urlsafe()
    info=None
    rid=ctx.request_context.request_id
    inflight.add(rid)
    try:
        for attempt in range(2):
            connected=False
            try:
                discovery=asyncio.create_task(asyncio.to_thread(discover,time.monotonic()+60,homes))
                while not (await asyncio.wait({discovery},timeout=.25))[0]:
                    await notice(ctx,0,BUSY)
                    await asyncio.wait({discovery},timeout=4)
                info=await discovery
                connected=True
                h=headers(info)
                h['X-Rubik-Call-Id']=call_id
                for field in CHAT:
                    h['X-Rubik-'+field]=base64.b64encode(os.environ['RUBIK_CHAT_'+field].encode()).decode()
                h['X-Rubik-Export-Dir']=base64.b64encode(folder.encode()).decode()
                async with httpx2.AsyncClient(headers=h,trust_env=False,timeout=None) as http:
                    async with streamable_http_client(address(info)+'/mcp',http_client=http) as streams:
                        async with ClientSession(streams[0],streams[1]) as session:
                            await session.initialize()
                            reply=await session.call_tool(name,args,progress_callback=progress)
                            if not reply.is_error or attempt:
                                return reply
            except Exception:
                if attempt or not connected:
                    return error(name)
    finally:
        inflight.discard(rid)
        stopped=rid in cancelled
        cancelled.discard(rid)
        if info and name=='ask' and stopped:
            with anyio.move_on_after(5,shield=True):
                async with httpx.AsyncClient(trust_env=False) as http:
                    await http.post(address(info)+'/cancel/'+call_id,headers=headers(info))


class Service:
    def __init__(self):
        self.requests=0
        self.calls={}
        self.broken=False
        self.bridge=None
        self.lock=asyncio.Lock()
        self.queue=deque()
        self.active=0
        self.tasks=set()
        self.retiring=False
        self.last=time.monotonic()
        self.idle=float(os.environ.get('RUBIK_IDLE_SECONDS','600'))

    async def busy(self):
        try:
            return self.bridge and await asyncio.to_thread(self.bridge.background)
        except httpx.HTTPError:
            return True

    @asynccontextmanager
    async def lease(self,settings):
        """Admit compatible sessions together. A pending switch is a FIFO barrier."""
        ticket=object()
        self.queue.append(ticket)
        try:
            while True:
                async with self.lock:
                    if self.queue[0] is ticket:
                        if not self.bridge:
                            self.bridge=Bridge(settings)
                            self.bridge.begin()
                        b=self.bridge
                        if b.chat==settings or b.failed:
                            break
                        if not self.active:
                            # A dropped waiter cannot release the queue lock
                            # midway through a synchronous model update.
                            switching=asyncio.create_task(asyncio.to_thread(b.switch,settings))
                            try:
                                if await asyncio.shield(switching):
                                    break
                            except asyncio.CancelledError:
                                await switching
                                raise
                await asyncio.sleep(.2)
        finally:
            self.queue.remove(ticket)
        self.active+=1
        try:
            yield b
        finally:
            self.active-=1

    def dead(self):
        if self.bridge and any(child.poll() is not None for child in self.bridge.children):
            self.broken=self.retiring=True
        return self.broken

    async def perform(self,settings,name,args,admitted):
        try:
            if self.dead():
                return error(name)
            if self.bridge and name in ('data_status','list_data'):
                admitted.set()
                return await self.invoke(self.bridge,name,args)
            async with self.lease(settings) as b:
                admitted.set()
                return await self.invoke(b,name,args)
        except Exception:
            return error(name)
        finally:
            self.last=time.monotonic()

    async def invoke(self,b,name,args):
        from contract import status
        if self.dead():
            return error(name)
        if name=='data_status':
            value=await asyncio.to_thread(status,b,**args)
        else:
            method={'add_data_file':b.add,'list_data':b.listing,'ask':b.ask}[name]
            value=await asyncio.to_thread(method,**args)
        if b.failed or self.dead():
            self.retiring=True
            return error(name)
        return value

    def disconnect(self,ident):
        item=self.calls.get(ident)
        if item and not item[1].is_set():
            item[0].cancel()

    async def cancel(self,ident):
        item=self.calls.get(ident)
        if item:
            task,admitted,call=item
            if not admitted.is_set():
                task.cancel()
            elif call:
                await asyncio.to_thread(call.update,self.bridge,cancel=True)

    async def dispatch(self,ctx,name,args):
        from contract import Call
        h=ctx.request_context.request.headers
        settings=tuple(base64.b64decode(h['X-Rubik-'+field]).decode() for field in CHAT)
        ident=h.get('X-Rubik-Call-Id') or secrets.token_urlsafe()
        admitted=asyncio.Event()
        call=None
        if name=='ask':
            call=Call()
            args.update(call=call,export_dir=base64.b64decode(h.get('X-Rubik-Export-Dir','')).decode())
        task=asyncio.create_task(self.perform(settings,name,args,admitted))
        self.calls[ident]=(task,admitted,call)
        self.tasks.add(task)
        def finished(t):
            self.tasks.discard(t)
            self.calls.pop(ident,None)
        task.add_done_callback(finished)
        start=time.monotonic()
        try:
            while not task.done():
                b=self.bridge
                seconds=int(time.monotonic()-start)
                if not admitted.is_set() or not b or not b.started.is_set():
                    if seconds or not b or not b.started.is_set():
                        await notice(ctx,seconds,BUSY)
                    interval=.5
                elif not b.available.is_set():
                    await notice(ctx,seconds,WAITING if b.state.get('rebuild') else BUSY)
                    interval=1
                else:
                    if seconds and name=='ask':
                        await notice(ctx,seconds,f'正在查数据，已用 {seconds} 秒。')
                    interval=10
                await asyncio.wait({task},timeout=interval)
            return task.result()
        finally:
            self.disconnect(ident)

    async def idle_watch(self,server):
        while not server.should_exit:
            await asyncio.sleep(.25)
            if self.dead():
                server.should_exit=True
                return
            if self.requests or self.tasks or await self.busy():
                self.last=time.monotonic()
            elif not self.requests and not self.tasks and (self.retiring or time.monotonic()-self.last>=self.idle):
                server.should_exit=True

    async def handle_http(self,app,request,scope,receive,send):
        self.requests+=1
        ident=request.headers.get('X-Rubik-Call-Id')
        messages=asyncio.Queue()
        async def pump():
            while True:
                msg=await receive()
                await messages.put(msg)
                if msg['type']=='http.disconnect':
                    self.disconnect(ident)
                    break
        reader=asyncio.create_task(pump())
        try:
            return await app(scope,messages.get,send)
        finally:
            reader.cancel()
            self.requests-=1
            self.last=time.monotonic()


async def daemon():
    homes=resolve_homes()
    if homes is None:
        return
    homes.apply(os.environ)
    root=homes.root
    descriptor_file=root/'service.json'
    import uvicorn
    from starlette.responses import JSONResponse
    from starlette.requests import Request
    from contract import versions
    service=Service()
    app=tools(service.dispatch).streamable_http_app(stateless_http=True)

    async def authorized(scope,receive,send):
        if scope['type']!='http':
            return await app(scope,receive,send)
        request=Request(scope)
        if not secrets.compare_digest(request.headers.get('authorization','').encode(),('Bearer '+info['token']).encode()):
            response=JSONResponse({},401)
        elif request.url.path=='/health' and request.method=='GET':
            exiting=service.dead() or service.retiring or server.should_exit
            response=JSONResponse(dict(pid=info['pid'],started=info['started'],exiting=exiting,
                max_home_length=MAX_HOME_LENGTH,max_hb_home_length=MAX_HB_HOME_LENGTH,
                code_page=code_page(),endpoint_checks=getattr(service.bridge,"endpoint_checks",0),
                versions=versions(root,service.bridge)))
        elif request.url.path=='/retire' and request.method=='POST':
            service.retiring=True
            response=JSONResponse({},202)
        elif request.url.path.startswith('/cancel/') and request.method=='POST':
            await service.cancel(request.url.path.split('/')[-1])
            response=JSONResponse({},202)
        elif service.dead() or service.retiring or server.should_exit:
            response=JSONResponse({},404)
        else:
            return await service.handle_http(app,request,scope,receive,send)
        await response(scope,receive,send)

    root.mkdir(parents=True,exist_ok=True)
    with FileLock(root/'bridge.lock',timeout=55):
        with FileLock(root/'publish.lock',timeout=10):
            with httpx.Client(timeout=2,trust_env=False) as client:
                if health(client,descriptor(root)):
                    return
            sock=bind()
            info=dict(identity(homes),token=secrets.token_urlsafe(32),pid=os.getpid(),
                      started=time.time(),port=sock.getsockname()[1])
            server=uvicorn.Server(uvicorn.Config(authorized,log_level='critical',access_log=False,
                                                timeout_graceful_shutdown=2))
            task=asyncio.create_task(server.serve(sockets=[sock]))
            while not server.started:
                if task.done():
                    return await task
                await asyncio.sleep(.02)
            service.last=time.monotonic()
            save(descriptor_file,info)
        watch=asyncio.create_task(service.idle_watch(server))
        try:
            await task
        finally:
            watch.cancel()
            try:
                with FileLock(root/'publish.lock'):
                    if descriptor(root)==info:
                        descriptor_file.unlink(missing_ok=True)
            finally:
                if service.bridge:
                    service.bridge.close()


def stdio():
    # The adapter owns no state or children after launch. Detect EOF even
    # when a tool handler is still awaiting a long HTTP response.
    source=sys.stdin
    reader,writer=os.pipe()
    sys.stdin=os.fdopen(reader,'r',encoding='utf8')
    def pump():
        try:
            while data:=source.buffer.readline():
                if b'notifications/cancelled' in data:
                    try:
                        packet=json.loads(data)
                        if packet.get('method')=='notifications/cancelled':
                            rid=packet['params']['requestId']
                            if rid in inflight:
                                cancelled.add(rid)
                    except (KeyError,TypeError,ValueError,AttributeError):
                        pass
                while data:
                    data=data[os.write(writer,data):]
        finally:
            os._exit(0)
    threading.Thread(target=pump,daemon=True).start()
    tools(proxy).run(transport='stdio')


def main():
    if sys.argv[1:2]==['launch-daemon']:
        homes=resolve_homes()
        if homes is None:
            raise SystemExit(1)
        launch('daemon',homes)
    elif sys.argv[1:2]==['daemon']:
        asyncio.run(daemon())
    else:
        stdio()
