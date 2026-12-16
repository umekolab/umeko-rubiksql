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
from rubik import Bridge, READY, RECEIVED, REBUILD, RESUMING, choose_port, EMPTY, SOURCE_ERROR, CLARIFY_ERROR, ASK_ERROR, FILE_ERROR, BUILD_ERROR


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

    def test_interrupted_rebuild(self):
        for status in ('paused','queued','running'):
            replies=[[],dict(id='e',is_active=False),[dict(id='r',status=status,target_id='e')]]
            if status=='paused':
                replies.extend([dict(status='paused'),{}])
            replies.append(dict(status='done',progress=100))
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
