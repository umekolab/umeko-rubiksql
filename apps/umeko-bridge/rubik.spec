"""Windows x64. Build with Python 3.11, inside the engine environment."""
from pathlib import Path
import sys
from PyInstaller.utils.hooks import collect_all
root = Path(SPECPATH)
src = root.parent / "engine" / "src"
sys.path.insert(0, str(src))
datas, binaries, hidden = [], [], []
for module in ("rubik_engine", "rubiksql_hb", "heavenbase", "chromadb", "onnxruntime",
               "tokenizers", "sqlalchemy", "sqlglot", "mcp", "uvicorn", "starlette", "dotenv",
               "psycopg2", "pymysql", "pyhive", "trino", "clickhouse_connect", "oracledb"):
    data, bins, imports = collect_all(module, include_py_files=module in ("rubik_engine","rubiksql_hb","heavenbase"))
    datas.extend(data)
    binaries.extend(bins)
    hidden.extend(imports)
datas.append((str(src / "rubik_engine" / ".build_version"), "rubik_engine"))
a = Analysis([str(root / "rubik.py")], pathex=[str(src), str(root)],
             hiddenimports=sorted(set(hidden)), datas=datas, binaries=binaries)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="rubik", console=True, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="rubik", upx=False)
