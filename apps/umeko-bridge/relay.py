"""In-memory credential routes for the engine's chat completion transport."""
import asyncio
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
    def __init__(self,root):
        from rubik_engine.hb.tls import configure_tls
        from rubik_engine.settings import Settings
        for k,v in bypass(os.environ).items():
            if k.lower()=='no_proxy':
                os.environ[k]=v
        cfg=Settings(api_token=secrets.token_urlsafe(),secret_key=secrets.token_urlsafe(),data_dir=root/'data')
        configure_tls(ca_file=cfg.tls_ca_file,insecure=cfg.tls_insecure,data_dir=cfg.data_dir)
        self.token=secrets.token_urlsafe()
        self.routes={}
        sock=bind()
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
                raise RuntimeError('Relay startup failed')
            self.thread.join(.01)

    def close(self):
        self.server.should_exit=True
        self.thread.join(3)

    def entry(self,settings):
        validate_url(settings[0])
        for path,stored in self.routes.items():
            if settings==stored:
                break
        else:
            path='/relay/'+secrets.token_urlsafe(24)+'/v1/chat/completions'
            self.routes[path]=settings
        return dict(name='Cowork',model=settings[2],api_key=self.token,
                    base_url=f'http://127.0.0.1:{self.port}'+path.removesuffix('/chat/completions'))

    async def __call__(self,scope,receive,send):
        req=Request(scope,receive)
        if not secrets.compare_digest(req.headers.get('authorization','').encode(),('Bearer '+self.token).encode()):
            return await Response(status_code=401)(scope,receive,send)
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
        tasks=[asyncio.create_task(f()) for f in (forward,disconnected)]
        try:
            await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
