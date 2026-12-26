"""One loopback Streamable HTTP service per data directory, with stdio adapters."""
import asyncio
import base64
from collections import deque
from contextlib import asynccontextmanager, nullcontext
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
from typing import Annotated, Literal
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
    env=bypass(homes.child_env())
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    if role=='daemon' and os.name=='nt':
        flags |= subprocess.CREATE_NEW_PROCESS_GROUP
    proc=subprocess.Popen(cmd+[role,str(homes.root)],env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL,close_fds=True,creationflags=flags,
                          start_new_session=os.name!='nt' and role=='daemon')
    if role=='launch-daemon' and proc.wait(timeout=15):
        raise RuntimeError


def descriptor(root):
    try:
        info=json.loads((root/'service.json').read_text('utf8'))
        if not (30000<=info['port']<40000 and info['pid']>0):
            return None
        # Host-managed daemons deliberately keep their administrator and
        # session credentials out of the descriptor.  Legacy descriptors
        # retain the token requirement for backwards compatibility.
        if not info.get('shared') and not info.get('token'):
            return None
        return info
    except (OSError,ValueError,KeyError,TypeError):
        return None


def address(info):
    return 'http://127.0.0.1:'+str(info['port'])


def headers(info, token=None):
    token = token or info.get('token') or os.environ.get('RUBIK_SESSION_TOKEN')
    return {'Authorization':'Bearer '+token} if token else {}


def health(client,info,token=None):
    if not info:
        return False
    try:
        r=client.get(address(info)+'/health',headers=headers(info,token),timeout=httpx.Timeout(2,connect=.25))
        if r.status_code == 401:
            # A reachable shared daemon with a revoked token is different
            # from a daemon that is still booting.  Let callers fail fast.
            return {'_unauthorized': True}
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


def discover(until,homes,*,allow_launch=True,token=None):
    root=homes.root
    root.mkdir(parents=True,exist_ok=True)
    expected=identity(homes)
    unauthorized_since=None
    with httpx.Client(timeout=2,trust_env=False) as client:
        while time.monotonic()<until:
            info=descriptor(root)
            shared_mode=not allow_launch
            if shared_mode and info and not info.get('shared'):
                time.sleep(.15)
                continue
            live=health(client,info,token)
            if isinstance(live,dict) and live.get('_unauthorized'):
                unauthorized_since=unauthorized_since or time.monotonic()
                if time.monotonic()-unauthorized_since < 2.5:
                    time.sleep(.1)
                    continue
                raise PermissionError('session token rejected')
            unauthorized_since=None
            if live:
                if not live.get('exiting'):
                    if shared_mode or compatible(info,expected):
                        return info
                    if not shared_mode:
                        try:
                            client.post(address(info)+'/retire',headers=headers(info))
                        except httpx.HTTPError:
                            pass
                time.sleep(.15)
                continue
            if not allow_launch:
                time.sleep(.15)
                continue
            with FileLock(root/'start.lock',timeout=max(0,until-time.monotonic())):
                if health(client,descriptor(root),token):
                    continue
                launch('launch-daemon',homes)
                while time.monotonic()<until:
                    if health(client,descriptor(root),token):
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
    async def data_status(ctx: Context, source: str | None = None, scope: Literal['session','project','global'] | None = None) -> Annotated[CallToolResult,Status]:
        """返回学习进度，默认最近添加的数据。"""
        return await dispatch(ctx,'data_status',dict(source=source,scope=scope))

    @mcp.tool()
    async def list_data(ctx: Context) -> list[dict] | str:
        """列出可以引用的数据源、文件名和进度。"""
        return await dispatch(ctx,'list_data',{})

    @mcp.tool()
    async def ask(question: str, ctx: Context, source: str | None = None, run_id: str | None = None,
                  scope: Literal['session','project','global'] | None = None,
                  sources: list[str] | None = None, selection: Literal['all_ready'] | None = None,
                  choice: str | None = None, request_id: str | None = None,
                  delivery: Literal['blocking', 'progressive'] | None = None) -> dict:
        """提问，或用 run_id 回答澄清问题。返回所用文件、答案、SQL 和完整 CSV 路径。"""
        args = dict(question=question, source=source, run_id=run_id, scope=scope)
        for key, value in (('choice', choice), ('request_id', request_id), ('delivery', delivery)):
            if value is not None:
                args[key] = value
        if sources is not None:
            args['sources'] = sources
        if selection is not None:
            args['selection'] = selection
        return await dispatch(ctx, 'ask', args)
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
                shared_mode = os.environ.get('RUBIK_SHARED_MODE') == '1' and bool(os.environ.get('RUBIK_SESSION_TOKEN'))
                # Shared mode never starts a daemon from a stdio adapter. The
                # host owns its lifetime and may still be writing service.json.
                if shared_mode:
                    discovery=asyncio.create_task(asyncio.to_thread(
                        discover,time.monotonic()+60,homes,
                        allow_launch=False,
                        token=os.environ.get('RUBIK_SESSION_TOKEN')))
                else:
                    # Preserve the legacy two-argument discovery hook used
                    # by standalone callers and older acceptance fixtures.
                    discovery=asyncio.create_task(asyncio.to_thread(
                        discover,time.monotonic()+60,homes))
                while not (await asyncio.wait({discovery},timeout=.25))[0]:
                    await notice(ctx,0,BUSY)
                    await asyncio.wait({discovery},timeout=4)
                info=await discovery
                connected=True
                h=headers(info, os.environ.get('RUBIK_SESSION_TOKEN') if shared_mode else None)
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


MISSING = object()


def validate_owner(kind, owner):
    if not isinstance(owner, str) or not re.fullmatch(r'(?:global|[0-9a-f]{12,32})', owner):
        raise ValueError('invalid owner')
    if (kind == 'global') != (owner == 'global'):
        raise ValueError('invalid kind')


def admin_chat(headers, body):
    fields = ['X-Rubik-' + key for key in CHAT]
    if any(field in headers for field in fields):
        settings = tuple(base64.b64decode(headers.get(field, ''), validate=True).decode()
                         for field in fields)
    elif body.get('chat') is not None:
        if not isinstance(body['chat'], dict):
            raise ValueError('invalid chat')
        settings = tuple(body['chat'].get(key.lower()) for key in CHAT)
    else:
        return None
    if not all(isinstance(value, str) and value.strip() for value in settings):
        raise ValueError('incomplete chat settings')
    validate_url(settings[0])
    return settings


def admin_engine_error(response):
    """Retain structured engine errors without forwarding raw non-JSON bodies."""
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and body.get('error'):
        if isinstance(body['error'], dict) and body['error'].get('code') and 'error_code' not in body:
            body = {**body, 'error_code': body['error']['code']}
        return body
    return {'error': 'engine_error'}


class Service:
    def __init__(self, *, host_managed=False, admin_token=None):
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
        self.host_managed=host_managed
        self.admin_token=admin_token
        self.registration_lock=threading.RLock()
        self.session_tokens={}
        self.session_exports={}
        self.call_sessions={}
        self.model_ids={}
        self.blocked_sessions=set()
        default_idle='0' if host_managed else '600'
        self.idle=float(os.environ.get('RUBIK_IDLE_SECONDS',default_idle))

    def ensure_bridge(self):
        """Create the bridge for admin and pending-delete work before chat arrives."""
        with self.registration_lock:
            if self.bridge is None:
                self.bridge=Bridge(None)
                if not self.bridge.failed:
                    self.bridge.begin()
            return self.bridge

    def ready_bridge(self, kind, owner):
        from doc_admin import _ready
        bridge = self.ensure_bridge()
        _ready(bridge, kind, owner)
        return bridge

    def session_for_token(self, token):
        if not self.host_managed or not token:
            return None
        sid=self.session_tokens.get(token)
        return None if sid in self.blocked_sessions else sid

    def register_session(self, session_id, token=None, export_dir=MISSING, read_scopes=MISSING):
        validate_owner('session', session_id)
        if read_scopes is not MISSING:
            if not isinstance(read_scopes, list):
                raise ValueError('invalid read_scopes')
            unique = {}
            for item in read_scopes:
                if not isinstance(item, dict) or item.get('kind') not in ('global', 'project'):
                    raise ValueError('invalid scope')
                validate_owner(item['kind'], item.get('id'))
                unique[item['id']] = dict(id=item['id'], kind=item['kind'])
            if len(unique) > 8:
                raise ValueError('too many scopes')
            read_scopes = list(unique.values())
        if export_dir is not MISSING and export_dir not in ('', None):
            if not isinstance(export_dir, str) or not os.path.isabs(export_dir):
                raise ValueError('export_dir must be absolute')
            path = checked_path('RUBIK_EXPORT_DIR', export_dir)
            if not path:
                raise ValueError('invalid export_dir')
            export_dir = str(path)
        with self.registration_lock:
            if token is None:
                token = next((t for t, sid in self.session_tokens.items() if sid == session_id), None)
            if not isinstance(token, str) or len(token) < 16:
                raise ValueError('invalid token')
            if self.admin_token and secrets.compare_digest(token.encode(), self.admin_token.encode()):
                raise ValueError('reserved token')
            if self.session_tokens.get(token, session_id) != session_id:
                raise ValueError('token already registered')
            bridge = self.ensure_bridge()
            if bridge.failed:
                raise RuntimeError('bridge unavailable')
            with bridge.mutex:
                if session_id in bridge.deleting_sessions or session_id in self.blocked_sessions:
                    raise ValueError('deleting session')
                item = bridge.register_session(session_id)
                if read_scopes is not MISSING:
                    item['read_scopes'] = read_scopes
                item.setdefault('read_scopes', [])
                if export_dir is not MISSING:
                    item['export_dir'] = export_dir or None
                bridge.persist()
                if item.get('export_dir'):
                    self.session_exports[session_id] = item['export_dir']
                else:
                    self.session_exports.pop(session_id, None)
                self.revoke_session_token(session_id)
                self.session_tokens[token] = session_id
                return dict(session_id=session_id, project_id=item.get('project_id'),
                            read_scopes=item['read_scopes'])

    def admin_request(self, root, request, body):
        from scope_admin import AdminError
        try:
            # Serialize canonical rule mutations with the final rebuild swap.
            bridge = self.bridge
            if (bridge and request.method != 'GET' and
                    re.fullmatch(r'/admin/(sessions|scopes)/[^/]+/(?:rules|examples|synonyms)(?:/[^/]+)?', request.url.path)):
                with bridge.mutex:
                    return self._admin_request(root, request, body)
            return self._admin_request(root, request, body)
        except (ValueError, TypeError, httpx.InvalidURL) as exc:
            if re.search(r'/(descriptions|knowledge|rebuild)(/|$)', request.url.path):
                raise AdminError(400, dict(error='invalid_request', error_code='invalid_request')) from exc
            raise

    def _admin_request(self, root, request, body):
        from scope_admin import read_sources, AdminError, EXTENSIONS
        path = request.url.path
        method = request.method
        params = request.query_params
        if path == '/admin/sessions' and method == 'POST':
            return self.register_session(body.get('session_id'), body.get('token'),
                                         body.get('export_dir', MISSING),
                                         body.get('read_scopes', MISSING)), 200

        run = re.fullmatch(r'/admin/sessions/([^/]+)/runs/([a-zA-Z0-9_-]+)'
                           r'(?:/(events|cancel|resume|diagnosis|number-provenance|frames/([a-zA-Z0-9_-]+)(/export)?))?', path)
        if run:
            from run_public import route
            sid = run[1]
            validate_owner('session', sid)
            return route(self.ready_bridge('session', sid), *run.groups(), request, body)

        overlay = re.fullmatch(r'/admin/(sessions|scopes)/([^/]+)/(synonyms|examples|knowledge/library)(?:/([^/]+))?', path)
        if overlay:
            import knowledge_store as store
            group, owner, resource, item = overlay.groups()
            kind = 'session' if group == 'sessions' else ('global' if owner == 'global' else 'project')
            validate_owner(kind, owner)
            if resource == 'knowledge/library':
                if method == 'GET' and not item:
                    return store.library(root, kind, owner), 200
                raise ValueError('invalid library operation')
            singular = resource[:-1]
            args = root, kind, owner
            if method == 'GET':
                items = getattr(store, 'list_' + resource)(*args, source_id=params.get('source_id'))
                if not item:
                    return {'scope_id': owner, 'kind': kind, resource: items}, 200
                result = next((v for v in items if v['id'] == item), None)
            elif method == 'POST' and not item:
                return getattr(store, 'create_' + singular)(*args, body), 201
            elif method in ('PUT', 'PATCH', 'DELETE') and item:
                try:
                    if method == 'DELETE':
                        revision = body.get('revision', params.get('revision'))
                        if 'revision' in body or 'revision' in params:
                            if type(revision) not in (str, int):
                                raise ValueError('invalid revision')
                            revision = int(revision)
                        deleted = getattr(store, 'delete_' + singular)(*args, item, revision)
                        result = {'deleted_' + singular + '_id': item} if deleted else None
                    else:
                        result = getattr(store, 'update_' + singular)(*args, item, body)
                except store.RevisionConflict as exc:
                    raise AdminError(409, {'error': 'knowledge_conflict', 'error_code': 'knowledge_conflict'}) from exc
            else:
                raise ValueError('invalid knowledge operation')
            if result is None:
                raise AdminError(404, {'error': singular + '_not_found'})
            return result, 200

        knowledge = re.fullmatch(
            r'/admin/(sessions|scopes)/([^/]+)/knowledge/(convert-preview|previews/([^/]+)(/commit)?)', path)
        if knowledge:
            import knowledge_preview as preview
            import preview_commit
            group, owner, operation, pid, commit = knowledge.groups()
            kind = 'session' if group == 'sessions' else ('global' if owner == 'global' else 'project')
            validate_owner(kind, owner)
            if method == 'POST' and operation == 'convert-preview':
                try:
                    chat = admin_chat(request.headers, body)
                except (ValueError, httpx.InvalidURL) as exc:
                    raise AdminError(400, dict(error='model_required', error_code='model_required')) from exc
                bridge = self.ready_bridge(kind, owner)
                result = preview.start_preview(root, bridge, body.get('kind'), kind, owner, body, chat=chat)
                return result, 202 if result['status'] in ('queued', 'running') else 200
            if method == 'POST' and commit:
                prior = preview_commit.replay(root, kind, owner, pid, body.get('commit_id'))
                if prior is not None:
                    return prior, 200
                return preview_commit.commit(root, self.ready_bridge(kind, owner), kind, owner, pid, body), 200
            if pid and not commit and method in ('GET', 'DELETE'):
                record = preview.get_preview(pid)
                if (record['owner_kind'], record['owner_id']) != (kind, owner):
                    raise AdminError(404, dict(error='preview_not_found', error_code='preview_not_found'))
                return (record if method == 'GET' else preview.cancel_preview(pid)), 200
            raise AdminError(400, dict(error='invalid_operation', error_code='invalid_operation'))

        desc = re.fullmatch(r'/admin/(sessions|scopes)/([^/]+)/descriptions(?:/([^/]+))?', path)
        if desc:
            group, owner, item_id = desc.groups()
            kind = 'session' if group == 'sessions' else ('global' if owner == 'global' else 'project')
            validate_owner(kind, owner)
            if method == 'GET' and item_id is None:
                from knowledge_store import list_descriptions
                items = list_descriptions(root, kind, owner, params.get('source_id'))
                return dict(scope_id=owner, kind=kind, descriptions=items), 200
            from description_admin import put, remove
            if method == 'PUT' and item_id is None:
                return put(self.ready_bridge(kind, owner), kind, owner, body), 200
            if method == 'DELETE' and item_id:
                return remove(self.ready_bridge(kind, owner), kind, owner, item_id), 200
            raise AdminError(400, dict(error='invalid_operation', error_code='invalid_operation'))

        # Canonical rules and document metadata are owned by the bridge.  GET
        # paths deliberately avoid ensure_bridge so they remain cold-readable.
        special = re.fullmatch(r'/admin/(sessions|scopes)/([^/]+)/(documents|rules|library)(?:/([^/]+))?', path)
        if special:
            group, owner, resource, item_id = special.groups()
            kind = 'session' if group == 'sessions' else ('global' if owner == 'global' else 'project')
            validate_owner(kind, owner)
            from knowledge_store import list_rules, create_rule, update_rule, delete_rule, library
            if resource == 'documents':
                from doc_admin import list_for, add, replace, remove
                if method == 'GET' and item_id is None:
                    return {'scope_id': owner, 'kind': kind, 'documents': list_for(root, kind, owner)}, 200
                bridge = self.ensure_bridge() if method != 'GET' else self.bridge
                if method == 'POST' and item_id is None:
                    return add(root, bridge, kind, owner, body), 202
                if method == 'PUT' and item_id:
                    try:
                        return replace(root, bridge, kind, owner, item_id, body), 202
                    except KeyError:
                        raise AdminError(404, {'error': 'document_not_found'})
                if method == 'DELETE' and item_id:
                    try:
                        return remove(root, bridge, kind, owner, item_id), 200
                    except KeyError:
                        raise AdminError(404, {'error': 'document_not_found'})
                raise ValueError('invalid document operation')
            if resource == 'rules':
                if method == 'GET' and item_id is None:
                    return {'scope_id': owner, 'kind': kind, 'rules': list_rules(root, kind, owner)}, 200
                if method == 'POST' and item_id is None:
                    return create_rule(root, kind, owner, body), 201
                if method == 'PUT' and item_id:
                    result = update_rule(root, kind, owner, item_id, body)
                    if result is None:
                        raise AdminError(404, {'error': 'rule_not_found'})
                    return result, 200
                if method == 'DELETE' and item_id:
                    if not delete_rule(root, kind, owner, item_id):
                        raise AdminError(404, {'error': 'rule_not_found'})
                    return {'deleted_rule_id': item_id}, 200
                raise ValueError('invalid rule operation')
            if method == 'GET' and item_id is None:
                return library(root, kind, owner), 200
            raise ValueError('invalid library operation')

        match = re.fullmatch(r'/admin/(sessions|scopes)/([^/]+)/(history|sources)(?:/([^/]+)(?:/(schema|rebuild))?)?', path)
        if not match:
            raise ValueError('invalid route')
        group, owner, resource, source, operation = match.groups()
        kind = 'session' if group == 'sessions' else ('global' if owner == 'global' else 'project')
        validate_owner(kind, owner)
        if resource == 'history':
            if kind != 'session' or method != 'GET' or source:
                raise ValueError('invalid history route')
            limit, offset = params.get('limit', '50'), params.get('offset', '0')
            if not re.fullmatch('[0-9]+', limit) or not re.fullmatch('[0-9]+', offset):
                raise ValueError('invalid pagination')
            limit, offset = int(limit), int(offset)
            if not 1 <= limit <= 500:
                raise ValueError('invalid limit')
            file = root/'history'/(owner+'.jsonl')
            lock = self.bridge._session_lock(owner) if self.bridge else nullcontext()
            with lock:
                try:
                    lines = file.read_bytes().splitlines()
                except FileNotFoundError:
                    lines = []
            records = []
            for line in reversed(lines):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line.decode('utf8'))
                except (ValueError, RecursionError):
                    continue
                if isinstance(record, dict):
                    records.append(record)
            return dict(session_id=owner, total=len(records),
                        items=records[offset:offset+limit]), 200

        if method == 'GET' and (not source or operation == 'schema'):
            bridge = self.bridge
            if bridge:
                with bridge.mutex:
                    return read_sources(root, bridge.state, kind, owner, source), 200
            file = root/'bridge.json'
            state = json.loads(file.read_text('utf8')) if file.exists() else {}
            return read_sources(root, state, kind, owner, source), 200

        # Optional JSON nulls have omission semantics on source routes only.
        body = {key: value for key, value in body.items() if value is not None}
        if body.get('kind', kind) != kind:
            raise ValueError('invalid kind')
        force = params.get('force', 'false')
        if force not in ('true', 'false'):
            raise ValueError('invalid force')
        settings = None
        if method == 'POST' and (not source or operation == 'rebuild'):
            action = operation or 'add'
            settings = admin_chat(request.headers, body)
            if 'name' in body and (not isinstance(body['name'], str) or not body['name'].strip()):
                raise ValueError('invalid name')
            if not source or 'path' in body:
                if not isinstance(body.get('path'), str):
                    raise ValueError('invalid path')
                file = Path(body['path'])
                if file.suffix.lower() not in EXTENSIONS or not file.is_file():
                    raise ValueError('invalid file')
            body = {k: body[k] for k in ('name', 'path') if k in body}
        elif method == 'DELETE' and source and operation in (None, 'rebuild'):
            action = 'cancel_rebuild' if operation else 'delete'
        else:
            raise ValueError('invalid operation')
        bridge = self.ensure_bridge()
        if kind == 'session' and owner not in bridge.state['sessions']:
            raise AdminError(404, {'error': 'unknown_session'})
        if not bridge.started.wait(180) or bridge.failed:
            raise RuntimeError('engine unavailable')
        model = bridge.ensure_chat_model(settings) if settings else None
        result = bridge.admin_source(kind, owner, source, action, body, model, force == 'true')
        return result, 200 if action in ('delete', 'cancel_rebuild') else 202

    def revoke_session_token(self, session_id):
        for token,sid in list(self.session_tokens.items()):
            if sid==session_id:
                self.session_tokens.pop(token,None)

    def purge_session(self, session_id):
        self.revoke_session_token(session_id)
        bridge=self.ensure_bridge()
        if bridge is None:
            return dict(deleted_sources=[],purged_runs=0,purged_jobs=0,
                        purged_diagnoses=0,removed_files=[],deferred_deletes=[])
        if not bridge.started.wait(180):
            raise RuntimeError('bridge startup timeout')
        purge=getattr(bridge,'delete_session',None)
        if purge is None:
            raise RuntimeError('shared session purge unavailable')
        result=purge(session_id)
        self.session_exports.pop(session_id,None)
        return result

    async def busy(self):
        try:
            return self.bridge and await asyncio.to_thread(self.bridge.background)
        except httpx.HTTPError:
            return True

    @asynccontextmanager
    async def lease(self,settings,session_id=None):
        """Admit a call and bind its model route.

        Legacy standalone mode retains its serial model switch semantics for
        compatibility.  Host-managed mode keeps one relay route per model and
        therefore admits different sessions concurrently.
        """
        if self.host_managed:
            async with self.lock:
                if not self.bridge:
                    self.bridge=Bridge(None)
                    self.bridge.begin()
                b=self.bridge
            if not b.started.is_set():
                await asyncio.to_thread(b.started.wait,180)
            if b.failed:
                raise RuntimeError('bridge startup failed')
            def bind_session():
                scope=b.session_scope(session_id) if session_id else nullcontext()
                with scope:
                    ensure=getattr(b,'ensure_chat_model',None)
                    model_id=ensure(settings) if ensure else None
                    if session_id:
                        b.owner_project('session', session_id)
                    return model_id
            model_id=await asyncio.to_thread(bind_session)
            self.model_ids[settings]=model_id
            if session_id and model_id and hasattr(b,'rebind_session_chat'):
                await asyncio.to_thread(b.rebind_session_chat,session_id,model_id)
            self.active+=1
            try:
                yield b
            finally:
                self.active-=1
            return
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
        engine = (getattr(self.bridge,'role_children',{}) or {}).get('engine') if self.bridge else None
        if engine is not None and engine.poll() is not None:
            self.broken=self.retiring=True
        return self.broken

    async def perform(self,settings,name,args,admitted,session_id=None):
        try:
            if self.dead():
                return error(name)
            if self.bridge and name in ('data_status','list_data') and not self.host_managed:
                admitted.set()
                return await self.invoke(self.bridge,name,args,session_id,self.model_ids.get(settings))
            async with self.lease(settings,session_id) as b:
                admitted.set()
                # lease() establishes the per-session route before the worker
                # starts. Resolve its id after admission to avoid a stale
                # pre-lease lookup during the first call.
                return await self.invoke(b,name,args,session_id,self.model_ids.get(settings))
        except Exception:
            return error(name)
        finally:
            self.last=time.monotonic()

    async def invoke(self,b,name,args,session_id=None,model_id=None):
        from contract import status
        if self.dead():
            return error(name)
        if session_id:
            context=b.session_scope(session_id)
        else:
            context=nullcontext()
        model_context=getattr(b,'chat_model_scope',None)
        model_bind=model_context(model_id) if model_context and model_id else nullcontext()
        with context, model_bind:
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
        auth=h.get('authorization','')
        token=auth[7:] if auth.lower().startswith('bearer ') else ''
        session_id=self.session_for_token(token)
        if self.host_managed and (not session_id or session_id in self.blocked_sessions):
            return error(name)
        settings=tuple(base64.b64decode(h['X-Rubik-'+field]).decode() for field in CHAT)
        ident=h.get('X-Rubik-Call-Id') or secrets.token_urlsafe()
        admitted=asyncio.Event()
        call=None
        if name=='ask':
            call=Call()
            call.stages=deque()
            try:
                requested=base64.b64decode(h.get('X-Rubik-Export-Dir','')).decode()
            except (ValueError,UnicodeError):
                requested=''
            fallback=Path(resolve_homes().root)/'exports'/session_id if session_id else Path(resolve_homes().root)/'exports'
            allowed=self.session_exports.get(session_id) if session_id else None
            args.update(call=call,export_dir=(allowed or str(fallback)) if session_id else requested)
        if ident in self.calls:
            return error(name)
        task=asyncio.create_task(self.perform(settings,name,args,admitted,session_id))
        self.calls[ident]=(task,admitted,call)
        self.call_sessions[ident]=session_id
        self.tasks.add(task)
        def finished(t):
            self.tasks.discard(t)
            self.calls.pop(ident,None)
            self.call_sessions.pop(ident,None)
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
                    while call and call.stages:
                        await notice(ctx,seconds,call.stages.popleft())
                    interval=.2 if call else 10
                await asyncio.wait({task},timeout=interval)
            while call and call.stages:
                await notice(ctx,int(time.monotonic()-start),call.stages.popleft())
            return task.result()
        finally:
            self.disconnect(ident)

    async def idle_watch(self,server):
        while not server.should_exit:
            await asyncio.sleep(.25)
            if self.dead() or (self.host_managed and self.retiring):
                server.should_exit=True
                return
            if self.requests or self.tasks or await self.busy():
                self.last=time.monotonic()
            elif not self.requests and not self.tasks and (self.retiring or (self.idle>0 and time.monotonic()-self.last>=self.idle)):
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


def _read_admin_token():
    """Read exactly one bounded JSON line and close stdin immediately."""
    try:
        raw=sys.stdin.buffer.readline(8193)
        sys.stdin.close()
        # ``communicate`` commonly closes the pipe without a final newline.
        # readline() still gives us the complete bounded payload in that case.
        if not raw or len(raw)>8192:
            return None
        value=json.loads(raw.decode('utf8'))
        token=value.get('admin_token') if isinstance(value,dict) else None
        return token if isinstance(token,str) and len(token)>=16 else None
    except (OSError,UnicodeError,ValueError,AttributeError):
        try:
            sys.stdin.close()
        except OSError:
            pass
        return None


async def daemon(host_managed=False):
    admin_token=_read_admin_token() if host_managed else None
    if host_managed and not admin_token:
        raise SystemExit(2)
    if host_managed:
        os.environ['RUBIK_SHARED_MODE']='1'
        os.environ['RUBIK_STRICT_SOURCE_CHAT_MODEL']='1'
        os.environ['RUBIK_DISABLE_ASSIST_BACKFILL']='1'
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
    service=Service(host_managed=host_managed,admin_token=admin_token)
    app=tools(service.dispatch).streamable_http_app(stateless_http=True)

    async def authorized(scope,receive,send):
        if scope['type']!='http':
            return await app(scope,receive,send)
        request=Request(scope,receive)
        raw_auth=request.headers.get('authorization','')
        presented=raw_auth[7:] if raw_auth.lower().startswith('bearer ') else ''
        admin=bool(host_managed and admin_token and
                   secrets.compare_digest(presented.encode(),admin_token.encode()))
        session_id=service.session_for_token(presented) if host_managed else None
        legacy=bool(not host_managed and info.get('token') and
                    secrets.compare_digest(presented.encode(),info['token'].encode()))
        authenticated=admin or bool(session_id) or legacy
        if not authenticated:
            response=JSONResponse({},401)
        elif request.url.path=='/health' and request.method=='GET':
            exiting=service.dead() or service.retiring or server.should_exit
            if request.query_params.get('live') == '1':
                response=JSONResponse(dict(pid=info['pid'], started=info['started'],
                                           exiting=exiting, shared=host_managed))
                return await response(scope, receive, send)
            from contract import CAPABILITIES, DOCUMENT_FORMATS, PROTOCOL_VERSION, VERSION
            bridge=service.bridge
            engine_health={}
            if bridge and getattr(bridge,'url',None):
                try:
                    engine_health=await asyncio.to_thread(bridge.api,'/health') or {}
                except Exception:
                    engine_health={}
            response=JSONResponse(dict(pid=info['pid'],started=info['started'],exiting=exiting,
                shared=host_managed,
                capabilities=CAPABILITIES, document_formats=DOCUMENT_FORMATS,
                protocol_version=PROTOCOL_VERSION, bridge_version=VERSION,
                max_home_length=MAX_HOME_LENGTH,max_hb_home_length=MAX_HB_HOME_LENGTH,
                code_page=code_page(),endpoint_checks=getattr(service.bridge,"endpoint_checks",0),
                embed_running=bool(getattr(getattr(bridge,'relay',None),'embed_proc',None)
                                   and getattr(bridge.relay.embed_proc,'poll',lambda: 1)() is None),
                open_workspaces=int(engine_health.get('open_workspaces',0) or 0),
                versions=await asyncio.to_thread(versions,root,service.bridge)))
        elif request.url.path=='/retire' and request.method=='POST':
            if host_managed and not admin:
                response=JSONResponse({},403)
            else:
                service.retiring=True
                response=JSONResponse({},200 if host_managed else 202)
        elif request.url.path.startswith('/admin/') and not admin:
            response=JSONResponse({},403)
        elif (request.method=='DELETE' and
              re.fullmatch(r'/admin/sessions/[^/]+(?:/token)?', request.url.path)):
            if not host_managed or not admin:
                response=JSONResponse({},403 if authenticated else 401)
            else:
                suffix=request.url.path[len('/admin/sessions/'):]
                if suffix.endswith('/token'):
                    sid=suffix[:-6]
                    if not re.fullmatch(r'[0-9a-f]{12,32}',sid):
                        response=JSONResponse({},400)
                        await response(scope,receive,send)
                        return
                    service.revoke_session_token(sid)
                    response=JSONResponse({},200)
                else:
                    if not re.fullmatch(r'[0-9a-f]{12,32}',suffix):
                        response=JSONResponse({},400)
                        await response(scope,receive,send)
                        return
                    try:
                        result=await asyncio.to_thread(service.purge_session,suffix)
                        response=JSONResponse(result,200)
                    except Exception as exc:
                        print('session purge failed', type(exc).__name__,
                              getattr(getattr(exc, 'response', None), 'status_code', None),
                              file=sys.stderr, flush=True)
                        response=JSONResponse({},500)
        elif request.url.path.startswith('/admin/'):
            from scope_admin import AdminError
            try:
                raw = await request.body() if request.method in ('POST', 'PUT', 'PATCH', 'DELETE') else b''
                body = json.loads(raw) if raw else {}
                if not isinstance(body, dict):
                    raise ValueError('invalid body')
                payload, status = await asyncio.to_thread(service.admin_request, root, request, body)
                from starlette.responses import StreamingResponse
                response = payload if isinstance(payload, StreamingResponse) else JSONResponse(payload, status)
            except AdminError as exc:
                response = JSONResponse(exc.payload, exc.status)
            except (ValueError, TypeError, httpx.InvalidURL):
                response = JSONResponse({}, 400)
            except httpx.HTTPStatusError as exc:
                response = JSONResponse(admin_engine_error(exc.response), exc.response.status_code)
            except Exception as exc:
                print('admin operation failed', type(exc).__name__, file=sys.stderr, flush=True)
                response = JSONResponse({}, 503)
        elif request.url.path.startswith('/cancel/') and request.method=='POST':
            ident=request.url.path.split('/')[-1]
            owner=service.call_sessions.get(ident) if hasattr(service,'call_sessions') else None
            if host_managed and (not session_id or owner != session_id):
                response=JSONResponse({},403)
            else:
                await service.cancel(ident)
                response=JSONResponse({},200 if host_managed else 202)
        elif host_managed and admin and request.url.path.startswith('/mcp'):
            response=JSONResponse({},403)
        elif service.dead() or service.retiring or server.should_exit:
            response=JSONResponse({},404)
        else:
            return await service.handle_http(app,request,scope,receive,send)
        await response(scope,receive,send)

    root.mkdir(parents=True,exist_ok=True)
    if host_managed:
        try:
            queued=json.loads((root/'pending-deletes.json').read_text('utf8'))
            service.blocked_sessions.update(
                sid for sid in queued if isinstance(sid,str) and re.fullmatch(r'[0-9a-f]{12,32}',sid))
        except (OSError,ValueError,TypeError):
            pass
    with FileLock(root/'bridge.lock',timeout=55):
        with FileLock(root/'publish.lock',timeout=10):
            with httpx.Client(timeout=2,trust_env=False) as client:
                if health(client,descriptor(root),admin_token):
                    return
            sock=bind()
            info=dict(identity(homes),pid=os.getpid(),started=time.time(),
                      port=sock.getsockname()[1],shared=host_managed)
            if not host_managed:
                info['token']=secrets.token_urlsafe(32)
            server=uvicorn.Server(uvicorn.Config(authorized,log_level='critical',access_log=False,
                                                timeout_graceful_shutdown=2))
            task=asyncio.create_task(server.serve(sockets=[sock]))
            while not server.started:
                if task.done():
                    return await task
                await asyncio.sleep(.02)
            service.last=time.monotonic()
            save(descriptor_file,info)
            if host_managed:
                # Umeko writes this queue while the daemon is stopped.  Start
                # the bridge before admitting calls so a deletion cannot be
                # bypassed by a newly connected session.
                pending_file=root/'pending-deletes.json'
                try:
                    pending=json.loads(pending_file.read_text('utf8')) if pending_file.exists() else []
                    pending=[sid for sid in pending if isinstance(sid,str) and re.fullmatch(r'[0-9a-f]{12,32}',sid)]
                except (OSError,ValueError):
                    pending=[]
                for sid in list(pending):
                    try:
                        await asyncio.to_thread(service.purge_session,sid)
                    except Exception:
                        continue
                    pending.remove(sid)
                    save(pending_file,pending)
                    service.blocked_sessions.discard(sid)
                if pending:
                    save(pending_file,pending)
                else:
                    pending_file.unlink(missing_ok=True)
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
        args=sys.argv[2:]
        host_managed=bool(args and args[0]=='--host-managed')
        if host_managed:
            if len(args)>1:
                os.environ['RUBIK_HOME']=args[1]
        elif args:
            # Preserve the legacy explicit-home invocation used by the
            # desktop launcher and frozen tests.
            os.environ.setdefault('RUBIK_HOME',args[0])
        asyncio.run(daemon(host_managed))
    else:
        stdio()
