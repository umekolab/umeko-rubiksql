"""Loopback-only relay tests. Each TLS policy gets a fresh Python process."""
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import logging
import os
from pathlib import Path
import select
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib import request

import httpx
import relay
from rubik import choose_port


class Fake(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        self.server.paths.append(self.path)
        self.send_response(200)
        self.send_header('Content-Length','2')
        self.end_headers()
        self.wfile.write(b'{}')

    def do_CONNECT(self):
        self.server.paths.append(self.path)
        with socket.create_connection(('127.0.0.1',self.server.target),timeout=5) as upstream:
            self.send_response(200)
            self.end_headers()
            while True:
                ready,_,_=select.select([self.connection,upstream],[],[],5)
                if not ready:
                    return
                for src in ready:
                    data=src.recv(65536)
                    if not data:
                        return
                    (upstream if src is self.connection else self.connection).sendall(data)


@contextmanager
def listener(tls=None):
    class Server(ThreadingHTTPServer):
        def get_request(self):
            sock,addr=super().get_request()
            if tls:
                try:
                    sock=tls.wrap_socket(sock,server_side=True)
                except ssl.SSLError as exc:
                    self.tls_error=exc.reason
                    raise
            return sock,addr
    with Server(('127.0.0.1',choose_port()),Fake) as server:
        server.paths=[]
        server.tls_error=None
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            yield server
        finally:
            server.shutdown()


def post(gateway,url):
    entry=gateway.entry((url,'local','offline'))
    with httpx.Client(timeout=8,trust_env=False) as client:
        return client.post(entry['base_url']+'/chat/completions',json={},
                           headers={'Authorization':'Bearer '+entry['api_key']}).status_code


def clean_env():
    return {k:v for k,v in os.environ.items() if not k.lower().endswith('_proxy')
            and k.upper() not in ('RUBIK_TLS_INSECURE','RUBIK_TLS_CA_FILE','SSL_CERT_FILE','REQUESTS_CA_BUNDLE')}


def certificate(root):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes,serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    key=rsa.generate_private_key(public_exponent=65537,key_size=2048)
    now=datetime.now(timezone.utc)
    name=x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME,'chat.invalid')])
    sans=[x509.DNSName('chat.invalid'),x509.IPAddress(ipaddress.ip_address('127.0.0.1'))]
    cert=(x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
          .serial_number(x509.random_serial_number()).not_valid_before(now-timedelta(minutes=5))
          .not_valid_after(now+timedelta(days=1))
          .add_extension(x509.BasicConstraints(ca=True,path_length=None),critical=True)
          .add_extension(x509.SubjectAlternativeName(sans),critical=False).sign(key,hashes.SHA256()))
    pem=serialization.Encoding.PEM
    ca=root/'fixture.pem'
    ca.write_bytes(cert.public_bytes(pem))
    private=root/'fixture.key'
    private.write_bytes(key.private_bytes(pem,serialization.PrivateFormat.PKCS8,serialization.NoEncryption()))
    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(ca,private)
    return ctx,ca


def tls_case(mode):
    class Verification(logging.Handler):
        failed=False
        def emit(self,record):
            if 'CERTIFICATE_VERIFY_FAILED' in record.getMessage():
                self.failed=True
    verification=Verification()
    logger=logging.getLogger('httpcore.connection')
    logger.addHandler(verification)
    logger.setLevel(logging.DEBUG)
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        ctx,ca=certificate(root)
        if mode in ('strict','ca'):
            os.environ['RUBIK_TLS_INSECURE']='false'
        if mode=='ca':
            os.environ['RUBIK_TLS_CA_FILE']=str(ca)
        with listener(ctx) as origin,listener() as proxy:
            proxy.target=origin.server_port
            registry={'https':f'http://127.0.0.1:{proxy.server_port}'}
            with patch.object(request,'getproxies_registry',return_value=registry,create=True), \
                 patch.object(request,'proxy_bypass_registry',return_value=False,create=True), \
                 closing(relay.Relay(root)) as gateway:
                host='chat.invalid' if mode=='registry' else '127.0.0.1'
                status=post(gateway,f'https://{host}:{origin.server_port}/v1')
                assert status==(502 if mode=='strict' else 200),status
                assert bool(origin.tls_error)==(mode=='strict'),origin.tls_error
                assert proxy.paths==([f'chat.invalid:{origin.server_port}'] if mode=='registry' else [])
                assert origin.paths==([] if mode=='strict' else ['/v1/chat/completions'])
                assert verification.failed==(mode=='strict')
                print('TLS',mode,status,'CONNECT',len(proxy.paths),'handshake',
                      'CERTIFICATE_VERIFY_FAILED' if verification.failed else 'ok')


class RelayTests(unittest.TestCase):
    def test_stable_embed_auth_and_idle_reap(self):
        """The engine-facing embed credential survives relay re-instantiation."""
        class Embed(BaseHTTPRequestHandler):
            def log_message(self,*args):
                pass
            def do_GET(self):
                body=b'{"data":[{"id":"bge","dimensions":2}]}'
                self.send_response(200); self.send_header('Content-Length',str(len(body)))
                self.end_headers(); self.wfile.write(body)
            def do_POST(self):
                self.rfile.read(int(self.headers.get('Content-Length','0')))
                body=b'{"data":[]}'
                self.send_response(200); self.send_header('Content-Length',str(len(body)))
                self.end_headers(); self.wfile.write(body)
        class Proc:
            def __init__(self): self.dead=False; self.terminated=False
            def poll(self): return 1 if self.dead else None
            def terminate(self): self.terminated=True; self.dead=True
            def wait(self,timeout=None): return 0
        with tempfile.TemporaryDirectory() as folder:
            embed=ThreadingHTTPServer(('127.0.0.1',choose_port()),Embed)
            threading.Thread(target=embed.serve_forever,daemon=True).start()
            try:
                root=Path(folder); secret='A'*44
                with closing(relay.Relay(root,secret=secret,embed_idle_seconds=.1)) as gateway:
                    first=gateway.embed_token
                    proc=Proc(); gateway.attach_embed(proc,port=embed.server_port,name='bge')
                    with httpx.Client(trust_env=False,timeout=5) as cli:
                        response=cli.get('http://127.0.0.1:%d/embed/v1/models'%gateway.port,
                                         headers={'Authorization':'Bearer '+first})
                        self.assertEqual(response.status_code,200)
                        self.assertEqual(cli.get('http://127.0.0.1:%d/embed/v1/models'%gateway.port,
                                         headers={'Authorization':'Bearer wrong'}).status_code,401)
                    time.sleep(.7)
                    self.assertTrue(proc.terminated)
                with closing(relay.Relay(root,secret=secret)) as again:
                    self.assertEqual(first,again.embed_token)
            finally:
                embed.shutdown(); embed.server_close()

    def test_startup_failure(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,clean_env(),clear=True):
            with closing(relay.bind()) as sock,patch.object(relay,'bind',return_value=sock), \
                    patch.object(relay.uvicorn.Server,'run',return_value=None):
                with self.assertRaises(RuntimeError):
                    relay.Relay(Path(d))
                self.assertEqual(sock.fileno(),-1)

    @unittest.skipUnless(os.name=='nt','Windows proxy lookup')
    def test_registry(self):
        def override(host):
            return host.endswith('.corp.local') or '.' not in host
        env=dict(clean_env(),NO_PROXY='private.invalid')
        with patch.dict(os.environ,env,clear=True),tempfile.TemporaryDirectory() as folder, \
             listener() as proxy,listener() as origin,listener() as other, \
             patch.object(request,'proxy_bypass_registry',side_effect=override) as bypass, \
             patch.object(request,'getproxies_registry') as registry, \
             closing(relay.Relay(Path(folder))) as gateway:
            registry.return_value={'http':f'http://127.0.0.1:{proxy.server_port}'}
            self.assertEqual(post(gateway,'http://chat.invalid/v1'),200)
            self.assertEqual(proxy.paths,['http://chat.invalid/v1/chat/completions'])
            registry.reset_mock()
            bypass.reset_mock()
            for host in ('private.invalid','db.corp.local','intranet','127.0.0.2','localhost','[::1]'):
                self.assertIsNone(relay.upstream_proxy('http://'+host))
            self.assertEqual([x.args[0] for x in bypass.call_args_list],['db.corp.local','intranet'])
            registry.assert_not_called()
            self.assertEqual(post(gateway,f'http://127.0.0.1:{origin.server_port}'),200)
            self.assertEqual(origin.paths,['/chat/completions'])
            # Test names exist only inside this fixture.
            resolve=socket.getaddrinfo
            def fixture_lookup(host,*args,**kwargs):
                name=host.decode('ascii') if isinstance(host,bytes) else host
                if name in ('private.invalid','db.corp.local','intranet','chat.invalid'):
                    host='127.0.0.1'
                return resolve(host,*args,**kwargs)
            with patch.object(socket,'getaddrinfo',side_effect=fixture_lookup):
                for host in ('private.invalid','db.corp.local','intranet'):
                    self.assertEqual(post(gateway,f'http://{host}:{origin.server_port}'),200,host)
                registry.return_value={'http':f'socks4://127.0.0.1:{proxy.server_port}'}
                self.assertEqual(post(gateway,f'http://chat.invalid:{origin.server_port}'),200)
            self.assertEqual(origin.paths,['/chat/completions']*5)
            self.assertEqual(len(proxy.paths),1)
            registry.reset_mock()
            os.environ['http_proxy']=f'http://127.0.0.1:{other.server_port}'
            self.assertEqual(post(gateway,'http://chat.invalid/v1'),200)
            self.assertEqual(other.paths,['http://chat.invalid/v1/chat/completions'])
            registry.assert_not_called()

    def test_tls_subprocesses(self):
        for mode in ('default','strict','ca','registry'):
            if mode=='registry' and os.name!='nt':
                continue
            with self.subTest(mode=mode):
                run=subprocess.run([sys.executable,str(Path(__file__).resolve()),mode],stdout=subprocess.PIPE,text=True,
                    env=clean_env(),check=True,timeout=30,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                self.assertIn('TLS '+mode,run.stdout)
                print(run.stdout.strip())


if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1] in ('default','strict','ca','registry'):
        tls_case(sys.argv[1])
    else:
        unittest.main()
