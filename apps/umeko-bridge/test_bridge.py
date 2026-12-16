"""Offline contracts plus a real engine/ONNX build with a loopback scripted chat server."""
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import importlib.util
import sqlite3
from contextlib import closing
import httpx
import csv
import openpyxl
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from ingest import convert
from rubik import Bridge, START_ERROR, READY, RECEIVED, REBUILD, RESUMING, choose_port, EMPTY, SOURCE_ERROR, CLARIFY_ERROR, ASK_ERROR, FILE_ERROR, BUILD_ERROR


class Contracts(unittest.TestCase):
    def setUp(self):
        env=patch.dict(os.environ,{'PYTHON_DOTENV_DISABLED':'1'})
        env.start()
        self.addCleanup(env.stop)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        os.environ['RUBIK_HOME'] = str(self.root/'home')
        self.file = self.root/'orders.csv'
        self.file.write_text('name,amount\na,42\nb,68\n',encoding='utf8')
        self.b = Bridge()
        self.addCleanup(self.b.close)

    def ready(self):
        self.b.started.set()
        self.b.available.set()

    def row(self):
        row = dict(job='job',source='s',name=self.file.name,progress_pct=30,
                   ready=False,starter_done=False,suggested_questions=[],retries=0,starter_retries=0)
        self.b.state['files'][os.path.normcase(str(self.file.resolve()))] = row
        return row

    def test_large_csv(self):
        self.file.write_text('a,b\n'+'1,2\n'*100000, encoding='utf8')
        seen=[]
        convert(self.file,self.root/'t.sqlite',lambda p,t:seen.append(p))
        self.assertEqual(set(seen),set(range(31)))
        self.assertEqual(seen,sorted(seen))

    def test_restart_and_reset(self):
        self.ready()
        row = self.row()
        self.b.api = Mock(return_value={'status':'running','progress':87,'phase':'embedding'})
        self.b.refresh(row)
        self.assertEqual(row['progress_pct'],90)
        self.b.close()
        b=Bridge()
        self.addCleanup(b.close)
        b.started.set()
        b.available.set()
        row=b.select()
        b.api = Mock(return_value={'status':'queued','progress':0,'phase':'connect'})
        b.refresh(row)
        self.assertEqual(b.status(None),RESUMING.format(pct=90))
        b.api.return_value = {'status':'done','progress':100,'phase':'publish'}
        b.refresh(row)
        self.assertTrue(row['ready'])
        self.assertFalse(row['starter_done'])
        self.assertEqual(b.status(None),READY)
        with patch.object(b,'schedule') as schedule:
            self.assertEqual(b.add(self.file),RECEIVED)
            self.assertEqual(b.select()['progress_pct'],0)
            b.add(self.file)
            self.assertEqual(schedule.call_count,1)

    def test_retry_and_refresh_grace(self):
        self.ready()
        row=self.row()
        row['ready']=True
        info={'assist':{'generation':{},'starter':{'auto':{'questions':[]}}}}
        sent=[]
        def api(url,*args):
            if url.endswith('refresh'):
                sent.append(time.time())
                if len(sent)==1:
                    raise httpx.ConnectError('offline')
                return {}
            return info
        self.b.api=api
        def poll(at):
            with patch('rubik.time.time',return_value=at):
                self.b.generation(row)
        poll(10)
        poll(69)
        self.assertFalse(sent)
        poll(70)
        self.assertEqual(row['starter_retries'],0)
        poll(71)
        self.assertEqual(sent,[70])
        poll(80)
        self.assertEqual(row['sent_at'],80)
        poll(130)
        self.assertEqual(len(sent),2)
        self.assertFalse(row['starter_done'])
        info['assist']['generation']['status']='running'
        poll(151)
        info['assist']['generation']['status']='failed'
        poll(152)
        self.b.close()
        self.b=Bridge()
        self.addCleanup(self.b.close)
        self.b.api=api
        row=self.b.select()
        poll(212)
        poll(220)
        self.assertEqual(row['starter_retries'],2)
        self.assertFalse(row['starter_done'])
        poll(272)
        poll(572)
        poll(632)
        poll(1532)
        self.assertFalse(row['starter_done'])
        poll(1592)
        self.assertTrue(row['starter_done'])
        self.assertEqual(sent,[70,80,212,572,1532])

    def test_partial(self):
        self.ready()
        row=self.row()
        row['ready']=True
        info={'assist':{'generation':{'status':'failed'},'starter':{'auto':{'questions':['多少条订单？']}}}}
        self.b.api=Mock(return_value=info)
        self.b.generation(row)
        self.assertEqual(self.b.status(None),READY+'\n可以试着问：\n多少条订单？')
        self.assertTrue(row['starter_done'])
        self.assertEqual(row['starter_retries'],0)

    def test_errors(self):
        self.ready()
        self.assertEqual(self.b.status(None),EMPTY)
        self.assertEqual(self.b.ask('q','missing',None)['status'],SOURCE_ERROR)
        self.assertEqual(self.b.ask('q',None,'missing')['status'],CLARIFY_ERROR)
        self.row()['ready']=True
        self.b.state.update(project='p',runs={'r':'s'})
        for code in (400,404,409,410):
            self.b.api=Mock(side_effect=httpx.HTTPStatusError('',request=None,response=httpx.Response(code)))
            self.assertEqual(self.b.ask('q',None,'r')['status'],CLARIFY_ERROR)
        self.b.api=Mock(return_value={})
        self.assertEqual(self.b.ask('q',None,None)['status'],ASK_ERROR)

    def test_long_export_fallback(self):
        from contextlib import nullcontext, redirect_stderr
        import io
        self.b.url='http://127.0.0.1'
        self.b.headers={}
        self.b.state['project']='p'
        self.b.api=Mock(side_effect=[{'run_id':'run'},{'export_id':'export'}])
        frame=dict(frame_id='f',sql='select 1')
        self.b.wait=Mock(side_effect=[dict(status='done',result=dict(frames=[frame],
                         main_frame_id='f',answer_markdown='ok')),dict(status='success')])
        resp=Mock()
        resp.iter_bytes.return_value=[b'amount\n1\n']
        folder=self.root/('x'*200)
        with patch.object(self.b.http,'stream',return_value=nullcontext(resp)), redirect_stderr(io.StringIO()) as log:
            result=self.b.run_question('q',self.row(),None,folder)
        self.assertFalse(folder.exists())
        self.assertEqual(Path(result['csv']).parent,self.b.root/'exports')
        self.assertGreater(Path(result['csv']).stat().st_size,0)
        self.assertIn('limit=200',log.getvalue())

    def test_partial_export_is_removed(self):
        from contextlib import nullcontext
        def chunks():
            yield b'amount\n'
            raise httpx.ReadError('interrupted')
        self.b.url='http://127.0.0.1'
        self.b.headers={}
        self.b.state['project']='p'
        self.b.api=Mock(side_effect=[{'run_id':'run'},{'export_id':'export'}])
        frame=dict(frame_id='f',sql='select 1')
        self.b.wait=Mock(side_effect=[dict(status='done',result=dict(frames=[frame],
                         main_frame_id='f',answer_markdown='ok')),dict(status='success')])
        resp=Mock()
        resp.iter_bytes.return_value=chunks()
        folder=self.root/'download'
        with patch.object(self.b.http,'stream',return_value=nullcontext(resp)):
            with self.assertRaises(httpx.ReadError):
                self.b.run_question('q',self.row(),None,folder)
        self.assertTrue(folder.is_dir())
        self.assertFalse(list(folder.glob('*.csv')))
        self.assertFalse((self.b.root/'exports').exists())

    def test_conversion_and_registration_errors(self):
        self.ready()
        self.b.state['project']='p'
        self.b.submit_build=Mock(side_effect=httpx.ConnectError('offline'))
        for f,expected in ((self.root/'bad.xlsx',FILE_ERROR),(self.file,BUILD_ERROR)):
            if f!=self.file:
                f.write_bytes(b'bad')
            with patch.object(self.b,'schedule',self.b.import_file):
                self.assertEqual(self.b.add(str(f)),RECEIVED)
            self.assertEqual(self.b.status(None),expected)
        self.b.close()
        with closing(Bridge()) as restarted:
            restarted.started.set()
            self.assertEqual(restarted.status(None),BUILD_ERROR)

    def test_job_active(self):
        self.ready()
        err=httpx.HTTPStatusError('',request=None,response=httpx.Response(409,json={'error':{'code':'job_active'}}))
        for path in ('/sources','/sources/s/rebuild'):
            self.b.api=Mock(side_effect=[err,[dict(status='running')],[],{'job_id':'ok'}])
            with patch.object(self.b.closing,'wait',return_value=False):
                self.assertEqual(self.b.submit_build(path,{}),{'job_id':'ok'})
            self.assertEqual(self.b.api.call_args_list[1].args[0],'/jobs?limit=-1')

    @unittest.skipUnless(importlib.util.find_spec('xlwt'), 'xlwt')
    def test_legacy(self):
        import xlwt
        book=xlwt.Workbook()
        ws=book.add_sheet('销售')
        for n,row in enumerate([['金额','日期'],[100,'2026-12-15']]):
            for i,v in enumerate(row):
                ws.write(n,i,v)
        import datetime
        ws.write(2,0,200)
        ws.write(2,1,datetime.datetime(2025,3,9,11,12),xlwt.easyxf(num_format_str='YYYY-MM-DD hh:mm'))
        book.save(str(self.root/'legacy.xls'))
        db=self.root/'old.sqlite'
        convert(self.root/'legacy.xls',db)
        with closing(sqlite3.connect(db)) as conn:
            self.assertEqual(conn.execute('select 日期 from 销售 where 金额=200').fetchone()[0],'2025-03-09T11:12:00')
            self.assertEqual(conn.execute('select 金额 from 销售').fetchone()[0],100)

    def test_none_after_refresh(self):
        row=self.row()
        row['ready']=True
        self.b.api=Mock(return_value={})
        for t in (0,60,119,120):
            with patch('rubik.time.time',return_value=t):
                self.b.generation(row)
                self.assertEqual(row['starter_done'],t==120)
        self.assertEqual(row['starter_retries'],1)
        self.assertEqual(self.b.api.call_count,5)

    def test_auxiliary_deadlines(self):
        self.ready()
        self.b.pending={'a':None,'b':None}
        self.b.api=Mock(return_value={'status':'done','result':{'auxiliary_pending':True}})
        with patch('rubik.time.monotonic',return_value=10):
            self.assertTrue(self.b.background())
            self.assertEqual(self.b.pending,{'a':610,'b':610})
        with patch('rubik.time.monotonic',return_value=610):
            self.assertFalse(self.b.background())
            self.assertFalse(self.b.pending)

    @unittest.skipUnless(importlib.util.find_spec('rubik_engine'), 'engine')
    def test_prestart_binding(self):
        from rubik import bind_services
        from types import SimpleNamespace
        services=Mock()
        m=services.models
        m.list_chat.return_value=[SimpleNamespace(id='chat')]
        m.list_embeddings.return_value=[
            SimpleNamespace(id=k,is_active=k=='a',model='m',base_url='old') for k in 'ab']
        services.jobs.list.return_value=[
            dict(id='r',kind='embedding_rebuild',status='queued'),
            dict(id='s',kind='source_build',status='running'),
            dict(id='p',kind='source_build',status='paused')]
        bind_services(services,{'model':'current'},dict(model='m',base_url='new'))
        m.update_chat.assert_called_once_with('chat',{'model':'current'})
        self.assertEqual([c.args for c in m.update_embedding.call_args_list],[
            ('b',dict(base_url='new'))])
        self.assertEqual([c.args[0] for c in services.jobs.pause.call_args_list],['r','s'])
        services.jobs.pause.reset_mock()
        m.list_embeddings.return_value[0].model='other'
        bind_services(services,{},dict(model='m',base_url='old'))
        self.assertEqual(services.jobs.pause.call_count,2)
        m.update_embedding.side_effect=OSError()
        with self.assertRaises(OSError):
            bind_services(services,{},dict(model='m',base_url='new'))

    def test_locked_temp_is_not_fatal(self):
        from contextlib import redirect_stderr
        import io
        self.b.close()
        p=self.b.root/'locked.sqlite.tmp'
        p.touch()
        other=p.with_name('second.sqlite.tmp')
        other.touch()
        unlink=Path.unlink
        def blocked(path,*a,**kw):
            if path==p:
                raise PermissionError()
            return unlink(path,*a,**kw)
        with patch.object(Path,'unlink',blocked),redirect_stderr(io.StringIO()) as err,closing(Bridge()):
            self.assertFalse(other.exists())
            self.assertEqual(len(err.getvalue().splitlines()),1)

    def test_add_while_closing(self):
        self.ready()
        self.b.closing.set()
        with patch.object(self.b,'schedule') as schedule:
            self.assertFalse(self.b.state['files'])
            self.assertEqual(self.b.add(str(self.file)),START_ERROR)
            schedule.assert_not_called()
            self.assertFalse(self.b.state['files'])

    def test_start_locking(self):
        b=self.b
        with patch('rubik.Relay'),patch.dict(os.environ,RUBIK_WEIGHTS=str(self.root)):
            b.chat=('http://localhost','key','local')
            b.configure_chat=Mock()
            b.launch=lambda role,*args: ('here',{'version':'v','data':[{'dimensions':1}]},1)
            b.monitor=Mock()
            b.activate=lambda *args:b.rebuilding('id')
            orig=b.available.set
            calls=[]
            def available():
                calls.append((b.mutex._is_owned(),'rebuild' in b.state))
                orig()
            with patch.object(b.available,'set',available):
                b.start()
            self.assertEqual(calls,[(True,False)])

    def test_failed_join_outside_lock(self):
        b=self.b
        seen=[]
        t=Mock()
        t.join.side_effect=lambda **kw:seen.append(b.mutex._is_owned())
        b.importing.add(t)
        with patch('rubik.validate_url',side_effect=ValueError):
            b.chat=('invalid','','')
            b.start()
        self.assertEqual(seen,[False])

    def test_failed_replacement(self):
        b=self.b
        row=self.row()
        row.update(engine_id='physical',replace_job='job')
        b.api=Mock(side_effect=[[dict(target_id='physical',status='failed',id='job')],dict(job_id='fresh')])
        b.replace_builds()
        self.assertEqual(row['job'],'fresh')
        self.assertEqual(b.api.call_args.args[0],'/sources/physical/rebuild')
    def test_resume_no_checkpoint(self):
        b=self.b
        row=self.row()
        row['job']='fresh'
        b.api=Mock(side_effect=[dict(status='paused',resumable=False),dict(resumable=False)])
        b.refresh(row)
        self.assertEqual(b.api.call_args.args[0],'/jobs/fresh/resume')
        self.assertFalse(row.get('error'))

    def test_rebuild_admission(self):
        b=self.b
        candidate=dict(id='next',model='m',base_url='here',is_active=False)
        old=dict(candidate,id='old',is_active=True,base_url='gone')
        for status,cancelling,other,take in [
                ('running',True,None,False),('pausing',True,None,False),
                ('cancelling',False,None,False),('failed',False,None,True),
                ('paused',False,'paused',True),('running',False,'running',True),
                *(('failed',False,x,False) for x in ('paused','running','queued','pausing','cancelling'))]:
            with self.subTest(status=status,cancelling=cancelling,other=other):
                b.state.pop('rebuild',None)
                jobs=[dict(kind='embedding_rebuild',status=status,cancelling=cancelling,
                           resumable=True,id='r',target_id='next')]
                if other:
                    jobs.append(dict(kind='source_build',id='s',status=other,target_id='physical'))
                events=[]
                def api(path,data=None,method=None):
                    events.append(path)
                    if path=='/embeddings':
                        return [old,candidate] if events.count(path)==1 else [dict(candidate,is_active=True)]
                    if path=='/jobs?limit=-1':
                        if events.count(path)==1:
                            return jobs
                        return []
                    if path=='/embeddings/activation-preflight':
                        return {'has_knowledge':True}
                    if path=='/embeddings/next/activate':
                        return {'job_id':'fresh'}
                    if path.endswith('/cancel'):
                        return {}
                    self.fail(path)
                with patch.object(b,'api',api),patch.object(b,'track_rebuild') as track:
                    b.activate('m','here',768)
                track.assert_called_once_with('r' if take else 'fresh')
                self.assertEqual('/jobs/r/cancel' in events,status=='failed' and bool(other))
                self.assertEqual('/jobs/s/cancel' in events,bool(other) and other!='cancelling')
                if not take:
                    self.assertGreater(events.count('/jobs?limit=-1'),1)

    def test_concurrency(self):
        from embed import concurrency
        for physical,limit,workers,expected in [(None,4,4,(1,1)),(2,4,2,(1,2)),(8,3,4,(1,3)),
                                               (8,4,1,(1,4)),(4,4,2,(2,2)),(16,4,4,(4,1))]:
            with patch('psutil.cpu_count',return_value=physical) as count,patch.dict(
                    os.environ,RUBIK_EMBED_CORES=str(limit),RUBIK_EMBED_WORKERS=str(workers)):
                self.assertEqual(concurrency(),expected)
                count.assert_called_once_with(logical=False)

    def test_queue_order(self):
        import asyncio
        from embed import InferenceQueue
        async def run():
            gate=threading.Event()
            started=asyncio.Event()
            loop=asyncio.get_running_loop()
            seen=[]
            model=Mock()
            model.prepare=lambda t:(t,1)
            def infer(t):
                seen.append(t)
                if t=='a':
                    loop.call_soon_threadsafe(started.set)
                    gate.wait(5)
                return t
            model.infer=infer
            q=InferenceQueue(model)
            worker=asyncio.create_task(q.worker())
            try:
                batch=asyncio.create_task(q.submit(['a','b','c']))
                await asyncio.wait_for(started.wait(),3)
                tasks=[asyncio.create_task(q.submit([t])) for t in ('x','y')]
                await asyncio.sleep(0)
                gate.set()
                result=await asyncio.wait_for(asyncio.gather(batch,*tasks),5)
                self.assertEqual(seen,['a','x','y','b','c'])
                self.assertEqual(result[0],(['a','b','c'],3))
            finally:
                gate.set()
                worker.cancel()
                await asyncio.gather(worker,return_exceptions=True)
        asyncio.run(run())

    def test_conversion_temps(self):
        dest=self.b.root/'x.sqlite'
        temp=dest.with_name(dest.name+'.tmp')
        leftovers=[Path(str(temp)+suffix) for suffix in ('','-journal','-wal','-shm')]
        for file in leftovers:
            file.write_bytes(b'partial')
        convert(self.file,dest)
        self.assertFalse(any(p.exists() for p in leftovers))
        with closing(sqlite3.connect(dest)) as db:
            self.assertEqual(db.execute('SELECT sum(amount) FROM orders').fetchone(),(110,))
        keep=[dest,self.b.path,self.b.root/'.bridge.json.1.abc.tmp',self.b.root/'other.tmp']
        for p in keep[2:]:
            p.touch()
        self.b.close()
        leftovers += [self.b.root/('b'*32+'.tmp'+s) for s in ('','-journal','-wal','-shm')]
        for p in leftovers:
            p.touch()
        with closing(Bridge()):
            self.assertFalse(any(p.exists() for p in leftovers))
            self.assertTrue(all(p.exists() for p in keep))

    def test_switch_recovers_after_each_write(self):
        # Stop between successive API writes and the local bookkeeping.
        for interruption in ('cancel','create','activate','delete','submit',None):
            with self.subTest(interruption=interruption):
                b=self.b
                b.state.pop('rebuild',None)
                b.started.clear()
                row=self.row()
                row.update(engine_id='physical',error=BUILD_ERROR,retries=3)
                entries=[dict(id='old',model='m',base_url='old',is_active=True)]
                jobs=[dict(id='job',kind='source_build',status='failed',resumable=True,target_id='physical')]
                calls=[]
                def stop(point):
                    calls.append(point)
                    if point==interruption and calls.count(point)==1:
                        raise InterruptedError

                def api(path,data=None,method=None):
                    if path.startswith('/jobs?'):
                        return jobs.copy()
                    if path=='/embeddings/activation-preflight':
                        return dict(has_knowledge=True)
                    if path=='/embeddings' and data is None:
                        return entries.copy()
                    if path=='/embeddings/old' and method=='PATCH':
                        httpx.Response(400,json={'error':{'code':'validation_error'}},
                                       request=httpx.Request('PATCH','http://localhost')).raise_for_status()
                    elif path=='/jobs/job/cancel':
                        self.assertEqual(json.loads(b.path.read_text('utf8'))['files'][next(iter(b.state['files']))]['replace_job'],'job')
                        jobs[0].update(status='cancelled')
                        stop('cancel')
                    elif path=='/embeddings':
                        entries.append(dict(id='new',model='m',base_url='here',is_active=False))
                        stop('create')
                        return entries[-1]
                    elif path=='/embeddings/new/activate':
                        self.assertEqual(data,{'rebuild':True})
                        self.assertIn('rebuild',b.state)
                        jobs.insert(0,dict(id='r',kind='embedding_rebuild',target_id='new',status='paused'))
                        stop('activate')
                        return dict(job_id='r')
                    elif path=='/jobs/r':
                        jobs[0]['status']='done'
                        entries[0]['is_active']=False
                        entries[1]['is_active']=True
                        return jobs[0]
                    elif path=='/embeddings/old' and method=='DELETE':
                        entries.pop(0)
                        stop('delete')
                    elif path=='/sources/physical/rebuild':
                        jobs.insert(0,dict(id='second',kind='source_build',status='queued',target_id='physical'))
                        stop('submit')
                        return dict(job_id='second')
                    else:
                        self.fail(path)
                b.api=api
                if interruption:
                    with self.assertRaises(InterruptedError):
                        b.activate('m','here',768)
                    b.state=json.loads(b.path.read_text('utf8'))
                    b.state.pop('rebuild',None)
                b.activate('m','here',768)
                b.activate('m','here',768)
                self.assertEqual(calls,['cancel','create','activate','delete','submit'])
                saved=next(iter(json.loads(b.path.read_text('utf8'))['files'].values()))
                self.assertEqual((saved['job'],saved['retries'],saved.get('error')),('second',0,None))

    def test_port_free_again_before_cancel(self):
        row=self.row()
        row.update(engine_id='physical',replace_job='job')
        self.b.api=Mock(return_value=[dict(id='job',target_id='physical',status='running')])
        self.b.replace_builds()
        self.assertEqual(self.b.api.call_count,1)
        self.assertNotIn('replace_job',row)
        self.assertEqual(row['job'],'job')

    def test_verified_resume_and_duplicates(self):
        entries=[dict(id=i,model='m',base_url='old',is_active=i=='a') for i in 'abc']
        self.b.api=Mock(side_effect=[entries,[dict(id='j',status='paused',kind='source_build')],{},{},entries,None,None])
        self.b.activate('m','here',768)
        calls=self.b.api.call_args_list
        self.assertEqual(calls[2].args,('/embeddings/a',dict(base_url='here',verify_endpoint=True),'PATCH'))
        self.assertEqual(calls[3].args[0],'/jobs/j/resume')
        self.assertEqual([c.args[0] for c in calls if c.kwargs.get('method')=='DELETE'],
                         ['/embeddings/b','/embeddings/c'])

    @unittest.skipUnless(os.environ.get('RUBIK_WEIGHTS'),'RUBIK_WEIGHTS')
    def test_failed_start_stops_services(self):
        import socket
        b=self.b
        resources=[]
        def fail():
            resources.extend([b.relay.port,*b.children])
            raise RuntimeError()
        b.configure_chat=fail
        self.fake_server()
        self.assertTrue(b.available.wait(90))
        self.assertEqual(len(resources),3)
        self.assertTrue(b.failed)
        self.assertFalse(b.children)
        self.assertIsNone(b.relay)
        for p in resources[1:]:
            self.assertIsNotNone(p.poll())
        with socket.socket() as sock:
            self.assertNotEqual(sock.connect_ex(('127.0.0.1',resources[0])),0)
        b.close()

    @unittest.skipUnless(os.environ.get('RUBIK_WEIGHTS'),'RUBIK_WEIGHTS')
    def test_independent_vectors(self):
        import numpy as np
        from embed import BGE
        model=BGE(Path(os.environ['RUBIK_WEIGHTS']))
        texts=['明细','订单的成交价'*100,'单价（元）']
        singles=[model.encode([text]) for text in texts]
        self.assertEqual(singles[1][1],512)
        for order in ((0,1),(2,1,0),(0,2,1,1)):
            vectors,n=model.encode([texts[i] for i in order])
            self.assertEqual(n,sum(singles[i][1] for i in order))
            self.assertTrue(np.allclose(vectors,np.vstack([singles[i][0] for i in order]),rtol=0,atol=1e-6))

    def test_cancelled_rebuild_reactivation(self):
        for pending, cancellations in ((True, 1), (False, 1), (False, 20), (True, 20)):
            with self.subTest(pending=pending, cancellations=cancellations):
                b=self.b
                entry=dict(id='e',model='small',base_url='here',is_active=False)
                seen=[]
                def api(path,data=None,method=None):
                    if path=='/embeddings':
                        return [entry.copy()]
                    if path.startswith('/jobs?'):
                        if pending and not seen:
                            return [dict(id='previous',kind='embedding_rebuild',target_id='e',status='running')]
                        return []
                    if path=='/embeddings/activation-preflight':
                        return dict(has_knowledge=True)
                    if path=='/embeddings/e/activate':
                        return dict(job_id='new')
                    if path in ('/jobs/new','/jobs/previous'):
                        seen.append(path)
                        if len(seen)>5:
                            self.fail('unbounded reactivation')
                        if len(seen)<=cancellations:
                            return dict(status='cancelled')
                        entry['is_active']=True
                        return dict(status='done')
                    self.fail(path)
                with patch.object(b,'api',api):
                    if cancellations>3:
                        with self.assertRaisesRegex(RuntimeError,START_ERROR):
                            b.activate('small','here',512)
                        self.assertEqual(len(seen),4)
                    else:
                        b.activate('small','here',512)
                        self.assertEqual(len(seen),2)
                        self.assertTrue(entry['is_active'])
                self.assertEqual(seen[0],'/jobs/previous' if pending else '/jobs/new')

    def test_pause_preserves_failure_budget(self):
        row=self.row()
        job={'status':'paused'}
        def api(path,*args):
            if path.endswith('/resume-state'):
                return dict(resumable=True)
            return job
        self.b.api=Mock(side_effect=api)
        for _ in range(5):
            self.b.refresh(row)
        self.assertEqual(row['retries'],0)
        job['status']='failed'
        for count in range(1,4):
            self.b.refresh(row)
            self.assertEqual(row['retries'],count)
            self.assertFalse(row.get('error'))
        self.b.refresh(row)
        self.assertEqual(row['error'],BUILD_ERROR)
        self.assertEqual(sum(c.args[0].endswith('/resume') for c in self.b.api.call_args_list),8)

    def test_smoke_imports(self):
        import runpy, sys
        from contextlib import redirect_stdout
        from io import StringIO
        path=Path(__file__).with_name('rubik.py')
        with patch.object(sys,'argv',[str(path),'--sqlite-smoke']), \
             patch.dict(sys.modules,{'psutil':None}):
            with self.assertRaises(ImportError):
                runpy.run_path(str(path),run_name='__main__')
        with patch.object(sys,'argv',[str(path),'--sqlite-smoke']), \
             patch('embed.BGE') as model,patch('embed.request_high_qos') as qos,redirect_stdout(StringIO()) as output:
            runpy.run_path(str(path),run_name='__main__')
            model.assert_not_called()
            qos.assert_not_called()
            self.assertIn('SQLite parse and execution (0,)',output.getvalue())

    @unittest.skipUnless(os.name=='nt','Windows process policy')
    def test_power_policy(self):
        import ctypes, embed
        from contextlib import redirect_stderr
        from io import StringIO
        for result in (None,0,1):
            api=object() if result is None else Mock()
            seen=[]
            def record(handle,kind,ptr,size):
                seen.append((kind,size,list((ctypes.c_uint32*3).from_address(ctypes.addressof(ptr._obj)))))
                return result
            if result is not None:
                api.SetProcessInformation.side_effect=record
            with patch.object(embed,'_kernel32',return_value=api), \
                 patch.object(embed,'BGE') as model,patch('uvicorn.run') as run,patch('embed.FastAPI'), \
                 redirect_stderr(StringIO()) as output:
                model.side_effect=lambda *_:self.assertEqual(len(seen),int(result is not None))
                embed.serve(30001,self.root,'test')
                self.assertEqual(len(output.getvalue().strip().splitlines()),int(not result))
                if result is not None:
                    self.assertEqual(seen,[(4,12,[1,1,0])])
                model.assert_called_once()
                run.assert_called_once()

    def test_interrupted_rebuild(self):
        for status in ('paused','queued','running'):
            entry=dict(id='e',model='small',base_url='http://localhost/v1',is_active=False)
            replies=[[entry],[dict(id='r',kind='embedding_rebuild',status=status,target_id='e')]]
            if status=='paused':
                replies.extend([dict(status='paused'),{}])
            replies.extend([dict(status='done',progress=100),[dict(entry,is_active=True)]])
            self.b.api=Mock(side_effect=replies)
            self.b.activate('small','http://localhost/v1',512)
            paths=[x.args[0] for x in self.b.api.call_args_list]
            self.assertNotIn('/embeddings/e/activate',paths)
            self.assertEqual('/jobs/r/resume' in paths,status=='paused')

    def test_during_rebuild(self):
        b=self.b
        row=self.row()
        row['ready']=True
        b.started.set()
        b.state['rebuild']={'id':'r','pct':65}
        self.assertEqual(b.status(None),REBUILD.format(pct=65))
        b.state['project']='p'
        added=threading.Event()
        def api(path,*a):
            if path=='/sources':
                added.set()
                return {'source':{'id':'second'},'job_id':'j'}
            raise AssertionError(path)
        b.api=api
        other=self.root/'other.csv'
        other.write_text('a,b\n1,2\n')
        with patch.object(b,'run_question',return_value={'answer':'ok'}) as run, ThreadPoolExecutor(1) as pool:
            pending=pool.submit(b.ask,'test','s',None)
            try:
                self.assertEqual(b.add(other),RECEIVED)
                self.assertFalse(added.wait(.3))
                self.assertFalse(pending.done())
                self.assertEqual(len(b.listing()),2)
                self.assertTrue((b.root/b.select()['db']).is_file())
            finally:
                b.available.set()
            self.assertTrue(added.wait(3))
            self.assertEqual(pending.result(timeout=2)['answer'],'ok')
            run.assert_called_once()

    def fake_server(self):
        os.environ.update(RUBIK_CHAT_URL='http://127.0.0.1:'+str(choose_port())+'/v1',
                          RUBIK_CHAT_MODEL='offline',RUBIK_CHAT_KEY='local',
                          RUBIK_EMBED_MODEL='bge-base-zh-v1.5',
                          RUBIK_WEIGHTS=os.environ['RUBIK_WEIGHTS'])
        port=int(os.environ['RUBIK_CHAT_URL'].split(':')[-1].split('/')[0])
        fake=ThreadingHTTPServer(('127.0.0.1',port),Fake)
        self.addCleanup(fake.server_close)
        self.addCleanup(fake.shutdown)
        fake.total=110
        fake.wording=threading.Event()
        fake.hold_starter=threading.Event()
        fake.hold_question=threading.Event()
        fake.release=threading.Event()
        fake.release.set()
        fake.inject=False
        threading.Thread(target=fake.serve_forever,daemon=True).start()
        self.b.begin()
        return fake

    @unittest.skipUnless(os.environ.get('RUBIK_WEIGHTS'),'RUBIK_WEIGHTS')
    def test_fake_chat(self):
        fake=self.fake_server()
        fake.inject=True
        self.assertEqual(self.b.add(self.file),RECEIVED)
        start=time.monotonic()
        while time.monotonic()-start<150:
            row=self.b.select()
            if row.get('error') or row['starter_done']:
                break
            time.sleep(.25)
        data=self.b.api('/sources/'+row['source'])['assist']['starter']
        print('offline generation',data.get('error'),(data.get('auto') or {}).get('verification_drops'),flush=True)
        print('offline integration',self.b.listing(),row.get('starter_retries'),flush=True)
        self.assertTrue(row['ready'] and row['starter_done'])
        self.assertEqual(row['starter_retries'],1)
        self.assertTrue(row['suggested_questions'])
        fake.total=110
        fake.wording=threading.Event()
        started=time.monotonic()
        got=self.b.ask('订单的金额总共是多少？',None,None)
        elapsed=time.monotonic()-started
        self.assertIn('answer',got)
        self.assertLess(elapsed,7)
        self.assertGreater(Path(got['csv']).stat().st_size,0)
        self.assertTrue(fake.wording.wait(3))
        url='/runs/'+got['run_id']
        result=self.b.api(url)['result']
        self.assertTrue(result.get('auxiliary_pending'))
        until=time.monotonic()+40
        while result.get('auxiliary_pending') and time.monotonic()<until:
            time.sleep(.25)
            result=self.b.api(url)['result']
        self.assertFalse(result.get('auxiliary_pending'))
        self.assertTrue(result.get('auxiliary_updated'))
        print('foreground_s',elapsed,'wording_delay_s',7,'settled',result.get('auxiliary_updated'))


    @unittest.skipUnless(os.environ.get('RUBIK_WEIGHTS'),'RUBIK_WEIGHTS')
    def test_replace_while_busy(self):
        fake=self.fake_server()
        fake.release.clear()
        self.addCleanup(fake.release.set)
        def workbook(name,amount):
            p=self.root/(name+'.xlsx')
            book=openpyxl.Workbook()
            book.active.title='orders'
            book.active.append(['name','amount'])
            book.active.append(['one',amount])
            book.save(p)
            return p
        def wait_ready(name):
            deadline=time.monotonic()+120
            while time.monotonic()<deadline:
                row=self.b.select(name)
                if row.get('error'):
                    self.fail(row['error'])
                if row['ready']:
                    return row
                time.sleep(.2)
            self.fail('build timeout')
        def total(response):
            with open(response['csv'],encoding='utf-8-sig',newline='') as f:
                return int(next(iter(csv.DictReader(f)))['total'])
        p=workbook('orders',110)
        self.b.add(p)
        first=wait_ready(p.name)
        self.assertTrue(fake.hold_starter.wait(15))
        with ThreadPoolExecutor(1) as pool:
            pending=pool.submit(self.b.ask,'订单金额总共是多少？',first['source'],None)
            try:
                self.assertTrue(fake.hold_question.wait(15))
                self.assertEqual(self.b.add(workbook('orders',220)),RECEIVED)
                self.assertEqual(self.b.add(workbook('another',330)),RECEIVED)
                self.assertFalse(first['starter_done'])
                self.assertNotEqual(self.b.select(p.name)['db'],first['db'])
            finally:
                fake.release.set()
            old=pending.result(timeout=50)
        self.assertEqual(total(old),110)
        self.assertIn('110',old['answer'])
        edited=wait_ready(p.name)
        wait_ready('another.xlsx')
        self.assertEqual(first['source'],edited['source'])
        self.assertNotEqual(first['engine_id'],edited['engine_id'])
        fake.total=220
        current=self.b.ask('订单金额总共是多少？',edited['source'],None)
        self.assertEqual(total(current),220)
        self.assertIn('220',current['answer'])
        self.assertEqual([r['ready'] for r in self.b.listing()],[True,True])
        deadline=time.monotonic()+60
        while any(not r.get('detached') for r in self.b.state['retired']) and time.monotonic()<deadline:
            time.sleep(.5)
        self.assertTrue(all(r.get('detached') for r in self.b.state['retired']))
        while time.monotonic()<deadline:
            final=self.b.api('/runs/'+current['run_id'])['result']
            if final.get('auxiliary_updated'):
                break
            time.sleep(.25)
        old_file=self.b.root/first['db']
        if old_file.exists():
            import psutil
            holders=[p.pid for p in psutil.Process().children(recursive=True)
                     if any(Path(f.path)==old_file for f in p.open_files())]
            print('old file awaiting handle release',holders)
        with patch.dict('sys.modules',{'psutil':None}):
            self.b.close()
        self.assertTrue(all(p.poll() is not None for p in self.b.children))
        self.assertFalse(old_file.exists())
        self.assertTrue((self.b.root/edited['db']).exists())
        self.assertFalse(self.b.state['retired'])
        print('reimport old=110 new=220 ready=2 retired=0')


class Fake(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_POST(self):
        req=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        messages=req['messages']
        if hasattr(self.server,'record'):
            self.server.record(req,self.headers.get('Authorization'))
        if getattr(self.server,'fail',False):
            self.send_error(401)
            return
        prompt=messages[-1]['content']
        items=[dict(question='共有多少笔订单？',sql='SELECT COUNT(*) AS n FROM main.orders',tables=['main.orders'],kind='overview'),
               dict(question='订单金额一共是多少？',sql='SELECT SUM(amount) AS total FROM orders',tables=['main.orders'],kind='overview')]
        value={'items':items,'table_examples':{'main.orders':items},'overview':{'table_group':'订单','event_date_columns':[]}}
        if '为每张表生成 2-3 条' in prompt:
            self.server.hold_starter.set()
            self.server.release.wait(45)
        if '为每张表生成 2-3 条' in prompt and self.server.inject:
            self.server.inject=False
            self.send_error(502)
            return
        if 'allowed_evidence' in prompt and prompt.lstrip().startswith('{') and '"targets"' in prompt:
            targets=json.loads(prompt)['targets']
            value={k:v['allowed_evidence'][:2] for k,v in targets.items()}
        names={t.get('function',{}).get('name') for t in req.get('tools',[])}
        system=messages[0]['content']
        tool=None
        answer=json.dumps(value,ensure_ascii=False)
        if 'submit_final_sql' in names or 'finish' in names:
            called=[c['function']['name'] for msg in messages for c in msg.get('tool_calls',[])]
            self.server.hold_question.set()
            self.server.release.wait(45)
            sql='SELECT sum(amount) AS total FROM orders'
            if 'run_sql' not in called:
                action,args='run_sql',{'sql':sql}
            elif 'submit_final_sql' not in called:
                action,args='submit_final_sql',{'sql':sql}
            else:
                action,args='finish',{'answer_markdown':'The total amount of all orders in this table is '+str(self.server.total)+'.'}
            tool={'index':0,'id':'call_'+str(len(called)), 'type':'function',
                  'function':{'name':action,'arguments':json.dumps(args)}}
        elif 'You revise the wording' in system:
            self.server.wording.set()
            time.sleep(getattr(self.server,'delay',7))
            answer='订单金额合计 '+str(self.server.total)
        elif 'submit_number_check' in names:
            tool={'index':0,'id':'check','type':'function','function':{'name':'submit_number_check',
                'arguments':json.dumps({'answer_markdown':'订单金额合计 '+str(self.server.total),'checks':[]})}}

        self.send_response(200)
        self.send_header('Content-Type','text/event-stream')
        self.end_headers()
        reply = {'tool_calls':[tool]} if tool else {'content':answer}
        for delta,reason in [({'role':'assistant',**reply},None),({},'tool_calls' if tool else 'stop')]:
            out=dict(id='chatcmpl-fixture',model='offline',object='chat.completion.chunk',
                     choices=[dict(index=0,delta=delta,finish_reason=reason)])
            self.wfile.write(('data: '+json.dumps(out)+'\n\n').encode())
        self.wfile.write(b'data: [DONE]\n\n')


if __name__=='__main__':
    unittest.main(verbosity=2)
