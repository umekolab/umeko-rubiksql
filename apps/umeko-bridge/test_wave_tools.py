import json, asyncio, threading, unittest
from http.server import BaseHTTPRequestHandler
import test_wave_documents as d
from unittest.mock import patch

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def do_POST(self):
        req=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "CONVERSION_DELAY" in str(req):
            self.server.preview_started.set()
            self.server.release_preview.wait(30)
            return
        tools={t["function"]["name"] for t in req.get("tools",[])}
        done=[m for m in req["messages"] if m["role"]=="tool"]
        if "ping" in tools:
            calls=[("ping",dict(ok=True))]
        elif not done:
            calls=self.server.actions
        else:
            self.server.results=done
            calls=[("finish",dict(answer_markdown="Complete"))]
        self.send_response(200)
        self.send_header("Content-Type","text/event-stream")
        self.end_headers()
        events=[dict(index=i,id=f"tool{i}",type="function",function=dict(name=name,arguments=json.dumps(args))) for i,(name,args) in enumerate(calls)]
        for delta,reason in [(dict(role="assistant",tool_calls=events),None),({}, "tool_calls")]:
            self.wfile.write(("data: "+json.dumps(dict(id="chatcmpl-probe",model="offline",object="chat.completion.chunk",choices=[dict(index=0,delta=delta,finish_reason=reason)]))+"\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")

class Live(unittest.IsolatedAsyncioTestCase):
    asyncSetUp=d.Documents.asyncSetUp
    register=d.Documents.register
    http=d.Documents.http
    ask=d.Documents.ask
    async def test_scope(self):
        self.fake.RequestHandlerClass=Handler
        b=self.service.bridge
        csv=self.root/"sales.csv"
        csv.write_text("amount,area\n10,east\n20,west\n")
        ready=threading.Event()
        refresh=b.refresh
        def notify(row,*a,**kw):
            ret=refresh(row,*a,**kw)
            if row.get("ready"):ready.set()
            return ret
        with patch.object(b,"refresh",notify):
            source=await self.http("POST","/admin/scopes/global/sources",path=str(csv))
            self.assertTrue(await asyncio.to_thread(ready.wait,90))
        sid=source["source_id"]
        await self.http("PUT",d.BASE+"/descriptions",items=[dict(logical_source_id=sid,table_name="sales",column_name=c,content="SESSION_PRIVATE_"+c) for c in ("","amount")])
        self.fake.actions=[("get_db_info",{}),("get_tab_info",dict(table_name="main.sales")),("get_col_info",dict(table_name="main.sales",col_name="amount")),("search_columns",dict(keyword="amount")),("query_knowledge",dict(entity="column")),("query_spec",dict(entity="column",spec=dict(select=["name","desc"])))]
        self.fake.preview_started = threading.Event()
        self.fake.release_preview = threading.Event()
        self.addCleanup(self.fake.release_preview.set)
        text = self.root / "convert.txt"
        text.write_text("CONVERSION_DELAY " * 4000)
        job = await self.http("POST", d.BASE + "/knowledge/convert-preview", kind="rules",
                              path=str(text), chat=dict(zip(("url","key","model"), self.settings)))
        self.assertTrue(await asyncio.to_thread(self.fake.preview_started.wait, 15))
        self.assertTrue(await self.service.busy())
        for session in [d.SID,d.OTHER]:
            self.fake.results=[]
            ask = asyncio.create_task(self.ask(sid=session,source=sid))
            if session == d.SID:
                cancelled = await self.http("DELETE", d.BASE + "/knowledge/previews/" + job["preview_id"])
                self.assertEqual(cancelled["status"], "cancelled")
                self.fake.release_preview.set()
            await ask
            found=[]
            for (name,_),m in zip(self.fake.actions,self.fake.results):
                content=str(m["content"])
                self.assertNotIn('"error":', content, name)
                found.append("SESSION_PRIVATE_" in content)
            self.assertEqual(found,[session==d.SID]*6)
