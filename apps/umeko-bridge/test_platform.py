"""Windows process regression checks. Each run starts with empty platform caches."""
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


# Loaded by sitecustomize in source children, or as a diagnostic runtime hook.
AUDIT = r'''
import os, sys

def _audit(event, args):
    if event not in ('subprocess.Popen', 'os.system'):
        return
    import traceback, json
    command = args[1] if event == 'subprocess.Popen' else str(args[0])
    with open(_record, 'a', encoding='utf8') as f:
        f.write(json.dumps([event, command, traceback.format_stack()]) + '\n')

if os.environ.get('TRACE_BRIDGE'):
    _record = os.path.join(os.environ['TRACE_BRIDGE'], str(os.getpid()) + '.jsonl')
    with open(_record, 'x', encoding='utf8') as f:
        role = (sys.argv[1:2] or ['stdio'])[0]
        f.write(('stdio' if role == os.environ.get('RUBIK_HOME') else role) + '\n')
    sys.addaudithook(_audit)
'''

PLATFORM = """
import sys
events = []
sys.addaudithook(lambda e, a: events.append(e) if e in ('subprocess.Popen','os.system') else None)
import rubik
import platform
for fn in (platform.platform, platform.uname, platform.win32_ver,
           platform.version, platform.release, platform.system):
    print(fn.__name__, fn())
import ctypes
# Read the first five DWORD fields of OSVERSIONINFOW independently.
size = 5 * ctypes.sizeof(ctypes.c_uint32) + 128 * ctypes.sizeof(ctypes.c_wchar)
info = (ctypes.c_uint32 * (size // 4))()
info[0] = ctypes.sizeof(info)
assert ctypes.WinDLL('ntdll').RtlGetVersion(ctypes.byref(info)) == 0
assert platform.system() == 'Windows'
if info[1:3] == [10, 0] and sys.getwindowsversion().product_type == 1:
    assert platform.release() == '10'
assert platform.version().split('.') == [str(n) for n in info[1:4]]
assert not events, events
"""


@unittest.skipUnless(sys.platform == 'win32', 'Windows version discovery')
class WindowsProcesses(unittest.TestCase):
    def test_platform(self):
        subprocess.run([sys.executable, '-c', PLATFORM], check=True,
                       cwd=Path(__file__).parent, creationflags=subprocess.CREATE_NO_WINDOW)

    def test_child_environments(self):
        from unittest.mock import patch
        import rubik
        import shared

        homes = rubik.Homes(Path('data'), Path('hb'))
        bridge = object.__new__(rubik.Bridge)
        bridge.root, bridge.homes = homes.root, homes
        bridge.token, bridge.state = 'local', {'secret': 'test'}
        root = os.environ['SystemRoot']
        keep = dict(TEMP='tmp', CUSTOM='中文 value', RUBIK_EMBED_MODEL='offline')
        with patch.dict(os.environ, PATH='host-bin', RUBIK_CHAT_KEY='host-only', **keep):
            for role in ('launch-daemon', 'daemon', 'engine', 'embed'):
                with self.subTest(role=role), patch.object(subprocess, 'Popen',
                                                            side_effect=OSError) as popen:
                    with self.assertRaises(OSError):
                        if role in ('engine', 'embed'):
                            bridge.launch(role, [], '/health')
                        else:
                            shared.launch(role, homes)
                    env = popen.call_args.kwargs['env']
                    self.assertEqual(env['PATH'], os.path.join(root, 'System32') + ';' + root)
                    self.assertEqual({k: env[k] for k in keep}, keep)
                    self.assertNotIn('RUBIK_CHAT_KEY', env)
                    self.assertEqual(env['HOME'], str(homes.profile))
                    self.assertEqual(os.environ['PATH'], 'host-bin')

    def test_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            book = Path(tmp) / 'orders.csv'
            book.write_text('name,amount\na,42\nb,68\n', encoding='utf8')
            subprocess.run([sys.executable, '-c', """
import sys
from pathlib import Path
events = []
sys.addaudithook(lambda e, a: events.append(e) if e in ('subprocess.Popen', 'os.system') else None)
import rubik
from ingest import convert
src = Path(sys.argv[1])
dest = src.with_suffix('.sqlite')
convert(src, dest)
assert dest.stat().st_size and not events, events
""", str(book)], cwd=Path(__file__).parent, check=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)

    @unittest.skipUnless(os.environ.get('RUBIK_WEIGHTS'), 'real ONNX weights')
    def test_tool_and_children(self):
        from check_frozen import remove_tree
        root = Path(tempfile.mkdtemp())
        self.addCleanup(remove_tree, root)
        asyncio.run(audit_roles(root, root / 'logs'))


async def audit_roles(root, logs, frozen=None):
    from check_frozen import environment, client, host_job, chat, tool
    logs.mkdir()
    home = root / 'home'
    entry = frozen or Path(__file__).with_name('rubik.py')
    with chat() as server, host_job(home) as job:
        env = environment(root, root / 'temp', home, Path(os.environ['RUBIK_WEIGHTS']),
                          root / 'out', server)
        env.update(TRACE_BRIDGE=str(logs), RUBIK_HB_HOME=str(root / 'hb'))
        if not frozen:
            (root / 'sitecustomize.py').write_text(AUDIT, encoding='utf8')
            env['PYTHONPATH'] = os.pathsep.join([str(root), *sys.path])
        command = [str(entry)] if frozen else [sys.executable, str(entry)]
        subprocess.run([*command, '--sqlite-smoke'], env=env, check=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
        async with client(job, env, entry, frozen=bool(frozen)) as a, \
                   client(job, env, entry, frozen=bool(frozen)) as b:
            await tool(a, 'list_data')
            result = await tool(b, 'data_status')
            assert result['versions']['engine'] and result['file'] is None
    roles, edges, errors = Counter(), Counter(), []
    for file in logs.glob('*.jsonl'):
        role, *events = file.read_text(encoding='utf8').splitlines()
        roles[role] += 1
        for event in events:
            kind, cmd, stack = json.loads(event)
            if kind == 'subprocess.Popen':
                # Windows audits the command after list2cmdline quoting.
                for child in ('launch-daemon', 'daemon', 'engine', 'embed'):
                    prefixes = [[str(entry)]] if frozen else [
                        [exe, str(entry)] for exe in (sys.executable, sys._base_executable)]
                    if any(cmd.startswith(subprocess.list2cmdline(p + [child]) + ' ')
                           for p in prefixes):
                        edges[role, child] += 1
                        break
                else:
                    errors.append((role, cmd, ''.join(stack)))
                continue
            errors.append((role, cmd, ''.join(stack)))
    print(roles, edges)
    assert roles == Counter(['stdio', 'stdio', 'launch-daemon', 'daemon', 'engine',
                             'embed', '--sqlite-smoke']), roles
    assert edges == Counter([('stdio', 'launch-daemon'), ('launch-daemon', 'daemon'),
                             ('daemon', 'engine'), ('daemon', 'embed')]), edges
    assert not errors, errors


class ImportBudget(unittest.TestCase):
    def test_cold_daemon_and_csv(self):
        bridge = Path(__file__).resolve().parent
        keys = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        env = os.environ.copy()
        for key in keys:
            env.pop(key, None)
        env["PYTHONPATH"] = os.pathsep.join(map(str, (bridge, bridge.parent / "engine" / "src")))
        child = r"""
import sys, os, tempfile
from pathlib import Path
import rubik
assert all(os.environ.get(k) == '1' for k in sys.argv[1:])
import relay, shared, ingest
from rubik_engine.hb.tls import configure_tls
with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    configure_tls(ca_file=None, insecure=False, data_dir=root)
    source = root / 'example.csv'
    source.write_text('item,value\na,1\n', encoding='utf8')
    ingest.convert(source, root / 'example.sqlite')
assert not {'numpy', 'openpyxl', 'rubiksql_hb'} & sys.modules.keys()
if sys.platform == 'win32':
    import psutil
    process = psutil.Process()
    before = process.memory_info().private
    import numpy
    delta = process.memory_info().private - before
    print('numpy private bytes', delta)
    assert delta < 64 * 1024**2, delta
"""
        subprocess.run([sys.executable, "-c", child, *keys], env=env, check=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


if __name__ == '__main__':
    unittest.main()
