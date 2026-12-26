"""Windows x64. Build with Python 3.11, inside the engine environment."""
from pathlib import Path
import sys
from PyInstaller.utils.hooks import collect_all
root = Path(SPECPATH)
src = root.parent / "engine" / "src"
sys.path.insert(0, str(src))
datas, binaries, hidden = [], [], []
for module in ("rubik_engine", "rubiksql_hb", "heavenbase", "xlrd", "openpyxl", "httpx2", "mcp_types", "chromadb", "onnxruntime",
               "tokenizers", "sqlalchemy", "sqlglot", "mcp", "uvicorn", "starlette", "dotenv",
               "docx", "lxml", "pdfplumber", "pdfminer", "pypdfium2", "pypdfium2_raw"):
    data, bins, imports = collect_all(module, include_py_files=module in ("rubik_engine","rubiksql_hb","heavenbase"))
    datas.extend(data)
    binaries.extend(bins)
    hidden.extend(imports)
version = src / "rubik_engine" / ".build_version"
if version.is_file():
    datas.append((str(version), "rubik_engine"))
a = Analysis([str(root / "rubik.py")], pathex=[str(src), str(root)],
             excludes=["psycopg2", "psycopg2_binary", "oracledb", "clickhouse_connect",
                       "trino", "pyhive", "TCLIService", "thrift", "thrift_sasl", "pure_sasl", "kazoo",
                       "rubik_engine.runs.python_worker", "pymysql", "scipy", "tkinter", "_tkinter", "PIL", "pillow"],
             runtime_hooks=[str(root / "win_platform.py")],
             hiddenimports=sorted(set(hidden + ["shared","psutil","contract","relay","socksio","cryptography.fernet","ingest","embed","mcp.client.streamable_http",
                "mcp.server.streamable_http","uvicorn.lifespan.on","uvicorn.protocols.http.h11_impl",
                "slim_stdio","scope_admin","scope_query","run_public","knowledge_store","doc_admin",
                "description_admin","knowledge_preview","preview_commit",
                "rubik_engine.runs.number_provenance_worker"])), datas=datas, binaries=binaries)
# Package hooks can collect distribution metadata even for excluded imports.
excluded_distributions = {name.lower() for name in a.excludes} | {
    "pillow", "puresasl", "_tcl_data", "_tk_data"
}


def keep_data(item):
    if Path(item[0]).name == "python_worker.py":
        return False
    name = Path(item[0]).parts[0].lower()
    if name.endswith((".dist-info", ".egg-info")):
        name = name.split("-", 1)[0]
    return name not in excluded_distributions and not item[0].lower().endswith(".ipynb")


a.datas = [item for item in a.datas if keep_data(item)]
hooks = [Path(source).stem for _, source, _ in a.scripts]
if not all(hooks.index("win_platform") < i for i, hook in enumerate(hooks) if hook.startswith("pyi_rth_")):
    raise ValueError("Numerical thread defaults must run before built-in hooks")
print("Runtime hook order:", hooks)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="rubik", console=True, upx=False,
          manifest=str(root / "rubik.manifest"))
coll = COLLECT(exe, a.binaries, a.datas, name="rubik", upx=False)
