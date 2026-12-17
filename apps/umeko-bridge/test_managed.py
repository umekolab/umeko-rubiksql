"""Source integration using two real MCP pipes and a loopback chat fixture."""
import asyncio
from contextlib import AsyncExitStack
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import unittest

import httpx
import test_shared as fixtures


@unittest.skipUnless(os.name == "nt" and os.environ.get("RUBIK_WEIGHTS"), "Windows with RUBIK_WEIGHTS")
class Managed(unittest.TestCase):
    def test_two_projects(self):
        class CheckedSession(fixtures.SharedTests):
            async def call(self, c, name, notes=None, **args):
                try:
                    return await super().call(c, name, notes, **args)
                except Exception:
                    print("MCP failure", name, "stdio exit", c[1].returncode, flush=True)
                    raise
        case = CheckedSession()
        self.addCleanup(case.doCleanups)
        case.setUp()
        asyncio.run(self.exercise(case))

    async def exercise(self, case):
        job = fixtures.HostJob()
        self.addCleanup(job.close)
        admin = secrets.token_urlsafe()
        env = dict(os.environ, RUBIK_HOME=str(case.home), RUBIK_EMBED_MODEL="bge-base-zh-v1.5")
        proc = await asyncio.create_subprocess_exec(
            sys.executable, str(Path(__file__).with_name("rubik.py")), "daemon",
            "--host-managed", str(case.home), env=env, stdin=-1,
            creationflags=subprocess.CREATE_NO_WINDOW)
        job.assign(proc.pid)
        proc.stdin.write((json.dumps(dict(admin_token=admin)) + "\n").encode())
        await proc.stdin.drain()
        proc.stdin.close()
        async with asyncio.timeout(60):
            while not case.path.exists():
                self.assertIsNone(proc.returncode)
                await asyncio.sleep(.1)
        info = json.loads(case.path.read_bytes())
        self.assertTrue(info["shared"])
        self.assertFalse({"token", "admin_token"} & info.keys())
        fake = case.fake()
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{info['port']}",
                                    trust_env=False, timeout=90) as api, AsyncExitStack() as stack:
            def auth(token):
                return {"Authorization": "Bearer " + token}

            async def register(model):
                sid, token = secrets.token_hex(8), secrets.token_urlsafe()
                response = await api.post("/admin/sessions", headers=auth(admin),
                                          json=dict(session_id=sid, token=token))
                self.assertEqual(response.status_code, 200, response.text)
                settings = dict(case.env(fake, model), RUBIK_SHARED_MODE="1", RUBIK_SESSION_TOKEN=token)
                pipe = await stack.enter_async_context(fixtures.client(job, settings))
                return pipe, sid, auth(token)

            a, sid, bearer = await register("one")
            b, _, other = await register("two")
            self.assertEqual((await api.post("/retire", headers=bearer)).status_code, 403)
            self.assertEqual((await api.get("/health")).status_code, 401)
            second = case.root / "other" / "orders.csv"
            second.parent.mkdir()
            second.write_bytes(case.file.read_bytes())
            await asyncio.gather(case.call(a, "add_data_file", path=str(case.file)),
                                 case.call(b, "add_data_file", path=str(second)))
            await asyncio.gather(case.ready(a), case.ready(b))
            first, last = await asyncio.gather(case.call(a, "list_data"), case.call(b, "list_data"))
            self.assertEqual(len(first), 1)
            self.assertEqual(len(last), 1)
            self.assertNotEqual(first[0]["source"], last[0]["source"])
            await asyncio.gather(case.ask(a, "one"), case.ask(b, "two"))
            self.assertTrue(fake.calls)
            self.assertTrue(all(valid and marker in (None, model)
                                for model, valid, marker, _, _ in fake.calls))
            fake.hold_question.clear()
            fake.release.clear()
            pending = asyncio.create_task(case.call(a, "ask", question="case-one 订单的金额总共是多少？"))
            self.assertTrue(await asyncio.to_thread(fake.hold_question.wait, 30))
            deleted = await api.delete("/admin/sessions/" + sid, headers=auth(admin))
            fake.release.set()
            await asyncio.gather(pending, return_exceptions=True)
            self.assertEqual(deleted.status_code, 200, deleted.text)
            self.assertEqual((await api.get("/health", headers=bearer)).status_code, 401)
            self.assertEqual((await api.get("/health", headers=other)).status_code, 200)
            await case.ask(b, "two")
            self.assertEqual((await api.post("/retire", headers=auth(admin))).status_code, 200)
        self.assertEqual(await asyncio.wait_for(proc.wait(), 30), 0)
