"""In-memory credential routes for the engine's chat completion transport."""
import asyncio
import hmac
import hashlib
import ipaddress
import os
import random
import secrets
import socket
import threading
import time
import urllib.request

import httpx
import uvicorn
from starlette.requests import Request
from starlette.responses import Response


def bypass(env, windows=os.name=='nt'):
    result=dict(env)
    hosts={}
    for name in list(result):
        if name.lower()=='no_proxy':
            for host in result.pop(name).split(','):
                if host.strip():
                    hosts.setdefault(host.strip().lower(),host.strip())
    for host in ('127.0.0.1','localhost','::1'):
        hosts[host]=host
    result['NO_PROXY']=','.join(hosts.values())
    if not windows:
        result['no_proxy']=result['NO_PROXY']
    return result


def bind(preferred=None):
    for port in ([preferred] if preferred else [])+random.sample(range(30000,40000),64):
        sock=socket.socket()
        try:
            if os.name=='nt':
                sock.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
            sock.bind(('127.0.0.1',port))
            sock.listen()
            return sock
        except OSError:
            sock.close()
    raise OSError


def validate_url(url):
    parsed=httpx.URL(url.strip())
    if parsed.scheme not in ('http','https') or not parsed.host:
        raise ValueError('Invalid chat URL')


def upstream_proxy(url):
    target=httpx.URL(url)
    host=target.host
    try:
        local=ipaddress.ip_address(host).is_loopback
    except ValueError:
        local=host.rstrip('.')=='localhost'
    if local:
        # proxy=None still lets HTTPX read environment proxies. Include
        # other loopback literals (e.g. 127.0.0.2) in its direct list.
        hosts=os.environ.get('NO_PROXY','').split(',')
        if host not in hosts:
            os.environ['NO_PROXY']=','.join([*hosts,host])
            if os.name!='nt':
                os.environ['no_proxy']=os.environ['NO_PROXY']
        return None
    if os.name!='nt' or any(v and k.lower() in ('http_proxy','https_proxy','all_proxy')
                            for k,v in os.environ.items()):
        return None
    # NO_PROXY alone suppresses urllib's normal Windows registry fallback.
    if urllib.request.proxy_bypass_environment(target.netloc.decode('ascii')) or urllib.request.proxy_bypass_registry(host):
        return None
    proxy=urllib.request.getproxies_registry().get(target.scheme,'')
    return proxy if proxy.lower().startswith(('http://','https://')) else None


def completion(url):
    # ChatTransport._payloads has no separate URL builder.
    from rubik_engine.llm.models import _check_url
    base=_check_url(url).rstrip('/')
    return base if base.endswith('/chat/completions') else base+'/chat/completions'


def end_headers(headers):
    drop={'connection','keep-alive','proxy-authenticate','proxy-authorization','proxy-connection',
          'te','trailer','transfer-encoding','upgrade','content-length','content-encoding'}
    drop.update(h.strip().lower() for h in headers.get('connection','').split(','))
    return [(k.lower(),v) for k,v in headers.raw if k.decode('ascii').lower() not in drop]


class Relay:
    """Loopback gateway for chat credentials and the on-demand embed worker.

    Chat credentials are intentionally ephemeral.  The embedding credential is
    derived from the bridge secret so an engine restart on the same home can
    keep using the configured endpoint without touching the workspace cache.
    """
    def __init__(self,root, *, preferred=None, secret=None, embed_idle_seconds=None):
        from rubik_engine.hb.tls import configure_tls
        from rubik_engine.settings import Settings
        for k,v in bypass(os.environ).items():
            if k.lower()=='no_proxy':
                os.environ[k]=v
        cfg=Settings(api_token=secrets.token_urlsafe(),secret_key=secrets.token_urlsafe(),data_dir=root/'data')
        configure_tls(ca_file=cfg.tls_ca_file,insecure=cfg.tls_insecure,data_dir=cfg.data_dir)
        self.token=secrets.token_urlsafe()
        if secret is None:
            try:
                import json
                secret=json.loads((root/'bridge.json').read_text('utf8')).get('secret')
            except (OSError, ValueError, TypeError):
                secret=None
        if not isinstance(secret,str) or not secret:
            # This is used only by the legacy standalone relay tests.  The
            # bridge always supplies/persists its Fernet secret.
            secret=secrets.token_urlsafe(32)
        self.embed_token=hmac.new(secret.encode('ascii'),b'rubik-relay-embed-v1',hashlib.sha256).hexdigest()
        self.routes={}
        # Ephemeral conversion routes keep their own in-flight task set.  A
        # cancelled preview must never affect a regular ask that shares the
        # same upstream model.
        self._route_tasks={}
        self.embed_proc=None
        self.embed_port=None
        self.embed_name=None
        self._embed_ready=False
        self.embed_launcher=None
        self.embed_lock=asyncio.Lock()
        # The HTTP app is asynchronous while the idle reaper is deliberately
        # independent of request traffic.  This lock protects the tiny shared
        # state machine across those two execution domains.
        self._state_lock=threading.RLock()
        self.embed_inflight=0
        self.last_embed_at=0.0
        self.embed_busy_checker=None
        self._stop_reaper=threading.Event()
        self._reaper_thread=threading.Thread(target=self._reaper_loop,daemon=True)
        self.embed_idle_seconds=float(embed_idle_seconds if embed_idle_seconds is not None
                                      else os.environ.get('RUBIK_EMBED_IDLE_SECONDS','180'))
        self._reaper_thread.start()
        sock=bind(preferred)
        self.port=sock.getsockname()[1]
        self.server=uvicorn.Server(uvicorn.Config(self,access_log=False,log_level='critical',lifespan='off',
                                                  timeout_graceful_shutdown=1))
        self.thread=threading.Thread(target=self.server.run,kwargs={'sockets':[sock]},daemon=True)
        self.thread.start()
        deadline=time.monotonic()+10
        while not self.server.started:
            if not self.thread.is_alive() or time.monotonic()>=deadline:
                self.server.should_exit=True
                sock.close()
                self._stop_reaper.set()
                self._reaper_thread.join(2)
                raise RuntimeError('Relay startup failed')
            self.thread.join(.01)

    def query_activity(self, change):
        # A query may finish without requesting vectors. Keep the worker
        # available for the whole query and start its idle timer at completion.
        with self._state_lock:
            self.embed_inflight += change
            self.last_embed_at = time.monotonic()
            return self.embed_proc

    def set_embed_busy_checker(self, checker):
        """Install a cheap callback returning whether engine work is active."""
        self.embed_busy_checker=checker

    def _reaper_loop(self):
        while not self._stop_reaper.wait(.5):
            self._reap_sync()

    def _reap_sync(self):
        if self.embed_idle_seconds <= 0:
            return
        victim=None
        with self._state_lock:
            proc=self.embed_proc
            if proc is None or self.embed_inflight:
                return
            if time.monotonic()-self.last_embed_at < self.embed_idle_seconds:
                return
        # Engine I/O must never hold the lock used by the ASGI event loop.
        if self.embed_busy_checker is not None:
            try:
                if self.embed_busy_checker():
                    return
            except Exception:
                return
        with self._state_lock:
            if (proc is not self.embed_proc or self.embed_inflight or
                    time.monotonic()-self.last_embed_at < self.embed_idle_seconds):
                return
            if proc.poll() is None:
                victim=proc
                self.embed_proc=None
                self._embed_ready=False
        if victim is not None:
            try:
                victim.terminate()
                victim.wait(timeout=10)
            except Exception:
                pass

    def embed_endpoint(self, name=None):
        """Return the authenticated engine-facing embedding base URL."""
        name=name or self.embed_name or os.environ.get('RUBIK_EMBED_MODEL','bge-small-zh-v1.5')
        return f'http://127.0.0.1:{self.port}/embed/v1'

    def set_embed_launcher(self, launcher, *, name=None):
        """Register a synchronous launcher used on the first embed request.

        ``launcher`` may return a process, ``(process, port)``, or the legacy
        ``(url, info, port)`` tuple.  Keeping this small adapter here allows
        Bridge versions from v0.1 to migrate without persisting credentials.
        """
        self.embed_launcher=launcher
        if name:
            self.embed_name=name

    def attach_embed(self, proc, *, port=None, name=None):
        with self._state_lock:
            self.embed_proc=proc
            self.embed_port=port or self.embed_port
            self.embed_name=name or self.embed_name
            self._embed_ready=proc is not None or self.embed_port is not None
            self.last_embed_at=time.monotonic()

    async def _wake_embed(self):
        async with self.embed_lock:
            with self._state_lock:
                proc=self.embed_proc
                if proc is not None and proc.poll() is None:
                    return
                if proc is None and self._embed_ready and self.embed_port:
                    return
            if self.embed_launcher is None:
                raise RuntimeError('embed worker is not configured')
            value=await asyncio.to_thread(self.embed_launcher)
            proc=None
            port=None
            if isinstance(value,tuple):
                if len(value)==2:
                    proc,port=value
                elif len(value)>=3:
                    # Bridge.launch returns (url, metadata, port).  In this
                    # mode the launcher may also attach the process itself.
                    port=value[-1]
            else:
                proc=value
            with self._state_lock:
                if proc is not None:
                    self.embed_proc=proc
                if port:
                    self.embed_port=port
                self._embed_ready=True
                self.last_embed_at=time.monotonic()

    async def _reap_embed(self):
        await asyncio.to_thread(self._reap_sync)

    async def _forward_embed(self, req, receive, send):
        started=False
        with self._state_lock:
            self.embed_inflight += 1
            self.last_embed_at=time.monotonic()
        try:
            await self._wake_embed()
            body=await req.body()
            base=f'http://127.0.0.1:{self.embed_port}' if self.embed_port else None
            if not base:
                raise RuntimeError('embed worker port unavailable')
            target=base+'/v1'+req.url.path.removeprefix('/embed/v1')
            async with httpx.AsyncClient(timeout=None,trust_env=False) as client:
                async with client.stream(req.method,target,headers={'Content-Type':'application/json'},content=body) as resp:
                    await send(dict(type='http.response.start',status=resp.status_code,headers=end_headers(resp.headers)))
                    started=True
                    async for chunk in resp.aiter_bytes():
                        await send(dict(type='http.response.body',body=chunk,more_body=True))
                    await send(dict(type='http.response.body',body=b''))
        except Exception:
            if not started:
                await Response(status_code=502)(req.scope,receive,send)
        finally:
            with self._state_lock:
                self.embed_inflight=max(0,self.embed_inflight-1)
                self.last_embed_at=time.monotonic()


    def close(self):
        self._stop_reaper.set()
        if self._reaper_thread is not threading.current_thread():
            self._reaper_thread.join(2)
        self.server.should_exit=True
        self.thread.join(3)

    def entry(self,settings):
        validate_url(settings[0])
        with self._state_lock:
            for path,stored in self.routes.items():
                if path not in self._route_tasks and settings==stored:
                    break
            else:
                path='/relay/'+secrets.token_urlsafe(24)+'/v1/chat/completions'
                self.routes[path]=settings
                # A shared daemon can serve many historical conversations.
                # Keep credential routes bounded and evict oldest entries.
                while len(self.routes) - len(self._route_tasks) > 128:
                    self.routes.pop(next(p for p in self.routes if p not in self._route_tasks))
        return dict(name='Cowork',model=settings[2],api_key=self.token,
                    base_url=f'http://127.0.0.1:{self.port}'+path.removesuffix('/chat/completions'))

    def ephemeral_entry(self, settings):
        """Create an unshared route for one conversion preview.

        The route is intentionally never de-duplicated with :meth:`entry`.
        Callers must invoke :meth:`revoke` when the job finishes or is
        cancelled.  ``settings`` has the same ``(url, key, model)`` shape as
        ``entry``.
        """
        validate_url(settings[0])
        with self._state_lock:
            path='/relay/'+secrets.token_urlsafe(24)+'/v1/chat/completions'
            self.routes[path]=tuple(settings)
            self._route_tasks.setdefault(path,set())
        return dict(name='Cowork',model=settings[2],api_key=self.token,
                    base_url=f'http://127.0.0.1:{self.port}'+path.removesuffix('/chat/completions'),
                    route=path)

    def revoke(self, path):
        """Revoke one route and cancel only its active forward requests."""
        with self._state_lock:
            self.routes.pop(path, None)
            tasks=list(self._route_tasks.pop(path, set()))
        for task in tasks:
            try:
                loop=task.get_loop()
                if loop.is_running():
                    loop.call_soon_threadsafe(task.cancel)
                else:
                    task.cancel()
            except Exception:
                pass

    async def __call__(self,scope,receive,send):
        req=Request(scope,receive)
        auth=req.headers.get('authorization','')
        is_embed=req.url.path.startswith('/embed/v1')
        expected=self.embed_token if is_embed else self.token
        if not secrets.compare_digest(auth.encode(),('Bearer '+expected).encode()):
            return await Response(status_code=401)(scope,receive,send)
        if is_embed:
            if req.method not in ('GET','POST') or req.url.path not in ('/embed/v1/embeddings','/embed/v1/models'):
                return await Response(status_code=404)(scope,receive,send)
            return await self._forward_embed(req,receive,send)
        with self._state_lock:
            route=self.routes.get(req.url.path)
        if not route or req.method!='POST':
            return await Response(status_code=404)(scope,receive,send)
        body=await req.body()
        url,key,_=route
        async def forward():
            started=False
            try:
                headers={'Content-Type':'application/json','Accept':'text/event-stream, application/json',
                         'Authorization':'Bearer '+key}
                endpoint=completion(url)
                async with httpx.AsyncClient(timeout=None,follow_redirects=True,trust_env=True,
                                             proxy=upstream_proxy(endpoint)) as client:
                    async with client.stream('POST',endpoint,headers=headers,content=body) as resp:
                        await send(dict(type='http.response.start',status=resp.status_code,headers=end_headers(resp.headers)))
                        started=True
                        async for chunk in resp.aiter_bytes():
                            await send(dict(type='http.response.body',body=chunk,more_body=True))
                        await send(dict(type='http.response.body',body=b''))
            except Exception:
                if not started:
                    await Response(status_code=502)(scope,receive,send)
        async def disconnected():
            while (await receive())['type']!='http.disconnect':
                pass
        # A revoke may have raced the body read. Admit and register together.
        with self._state_lock:
            admitted = req.url.path in self.routes
            if admitted:
                tasks=[asyncio.create_task(f()) for f in (forward,disconnected)]
                if req.url.path in self._route_tasks:
                    self._route_tasks[req.url.path].add(tasks[0])
        if not admitted:
            return await Response(status_code=404)(scope,receive,send)
        try:
            await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
            with self._state_lock:
                owned=self._route_tasks.get(req.url.path)
                if owned is not None:
                    owned.discard(tasks[0])
                    if not owned and req.url.path not in self.routes:
                        self._route_tasks.pop(req.url.path,None)
