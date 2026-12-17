"""Windows x64. Build with Python 3.11, inside the engine environment."""
from pathlib import Path
import sys
from PyInstaller.utils.hooks import collect_all
root = Path(SPECPATH)
src = root.parent / "engine" / "src"
sys.path.insert(0, str(src))
datas, binaries, hidden = [], [], []
for module in ("rubik_engine", "rubiksql_hb", "heavenbase", "xlrd", "openpyxl", "httpx2", "mcp_types", "chromadb", "onnxruntime",
               "tokenizers", "sqlalchemy", "sqlglot", "mcp", "uvicorn", "starlette", "dotenv"):
    data, bins, imports = collect_all(module, include_py_files=module in ("rubik_engine","rubiksql_hb","heavenbase"))
    datas.extend(data)
    binaries.extend(bins)
    hidden.extend(imports)
version = src / "rubik_engine" / ".build_version"
if version.is_file():
    datas.append((str(version), "rubik_engine"))
a = Analysis([str(root / "rubik.py")], pathex=[str(src), str(root)],
             excludes=["psycopg2", "psycopg2_binary", "oracledb", "clickhouse_connect",
                       "trino", "pyhive", "thrift", "thrift_sasl", "pure_sasl", "kazoo",
                       "pymysql", "tkinter", "_tkinter", "PIL", "pypdfium2", "pypdfium2_raw",
                       "pdfplumber", "pdfminer", "docx", "lxml"],
             runtime_hooks=[str(root / "win_platform.py")],
             hiddenimports=sorted(set(hidden + ["shared","psutil","contract","relay","socksio","cryptography.fernet","ingest","embed","mcp.client.streamable_http",
                "mcp.server.streamable_http","uvicorn.lifespan.on","uvicorn.protocols.http.h11_impl"])), datas=datas, binaries=binaries)
a.datas = [item for item in a.datas if not item[0].lower().endswith(".ipynb")]
hooks = [Path(source).stem for _, source, _ in a.scripts]
if not all(hooks.index("win_platform") < i for i, hook in enumerate(hooks) if hook.startswith("pyi_rth_")):
    raise ValueError("Numerical thread defaults must run before built-in hooks")
print("Runtime hook order:", hooks)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="rubik", console=True, upx=False,
          manifest=str(root / "rubik.manifest"))
coll = COLLECT(exe, a.binaries, a.datas, name="rubik", upx=False)
