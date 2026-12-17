"""Reconcile PyInstaller contents with installed distributions and pip provenance."""
import ast
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlparse, unquote


def key(name):
    return re.sub("[-_.]+", "-", name.lower())


downloads = {}
for file in ["tools.json", "runtime.json"]:
    for install in json.loads(Path(file).read_text(encoding="utf8"))["install"]:
        info = install["download_info"]
        downloads[key(install["metadata"]["name"])] = (
            info["url"], info.get("archive_info", {}).get("hashes", {}).get("sha256", ""))

sources = set()


def collect(node):
    if isinstance(node, (list, tuple, set)):
        if len(node) == 3 and isinstance(node, tuple) and isinstance(node[1], str) and os.path.isabs(node[1]):
            sources.add(Path(node[1]).resolve())
        else:
            for child in node:
                collect(child)
    elif isinstance(node, dict):
        for child in node.values():
            collect(child)


for toc in Path("build/rubik").glob("*.toc"):
    if toc.name.startswith(("PYZ-", "COLLECT-", "PKG-", "EXE-")):
        collect(ast.literal_eval(toc.read_text(encoding="utf8")))
assert sources, "No PyInstaller inputs"
rows = []
owned = set()
for dist in metadata.distributions():
    meta = dist.metadata
    name = meta["Name"]
    files = {Path(dist.locate_file(p)).resolve() for p in dist.files or ()}
    used = files & sources
    if not used and key(name) != "pyinstaller":
        continue
    owned |= used
    license_text = meta.get("License-Expression") or meta.get("License") or ", ".join(
        c.split(" :: ")[-1] for c in meta.get_all("Classifier", []) if c.startswith("License ::"))
    url, digest = downloads.get(key(name), (f"https://pypi.org/project/{name}/{dist.version}/", ""))
    if url.startswith("file:"):
        wheel = Path("vendor") / unquote(urlparse(url).path.split("/")[-1])
        url = "https://github.com/umekolab/umeko-rubiksql/blob/" + os.environ["GITHUB_SHA"] + "/" + wheel.as_posix()
        digest = digest or hashlib.sha256(wheel.read_bytes()).hexdigest()
    rows.append([name, dist.version, url, digest, license_text, len(used)])
native = []
for path in sorted(sources - owned):
    if path.is_file() and (path.suffix.lower() in [".dll", ".pyd", ".exe"] or "site-packages" in str(path)):
        native.append([path.name, str(path.relative_to(sys.base_prefix)) if path.is_relative_to(sys.base_prefix) else path.name,
                       hashlib.sha256(path.read_bytes()).hexdigest()])
assert any(key(r[0]) == "heavenbase" for r in rows)

from bundle import FILES, MODEL, REV

base = f"https://huggingface.co/Xenova/{MODEL}/resolve/{REV}/"
weights = [[name, REV, base + remote, digest, None, size] for name, (remote, size, digest) in FILES.items()]
weights.append(["BAAI/" + MODEL, "v1.5", "https://huggingface.co/BAAI/" + MODEL, None, "mit", None])
extra = [["CPython", "3.11.9", "https://www.python.org/downloads/release/python-3119/", None,
          "Python Software Foundation License Version 2"]]
tokens = Path("apps/engine/src/rubik_engine/hb/tokenizer_data")
source = json.loads((tokens / "manifest.json").read_bytes())
for item in source["files"]:
    if (tokens / item["file"]).is_file():
        extra.append([source["repo"] + "/" + item["file"], source["revision"],
                      "https://huggingface.co/" + source["repo"] + "/resolve/" + source["revision"] + "/" + item["file"],
                      item["sha256"], "mit"])
# Keep a per-file index so redistributed native components can be identified separately.
files = []
for path in sorted(Path("dist/rubik").rglob("*")):
    if path.is_file():
        with path.open("rb") as stream:
            files.append([path.relative_to("dist").as_posix(), path.stat().st_size,
                          hashlib.file_digest(stream, "sha256").hexdigest()])
# Check the frozen tree, including data copied by indirect PyInstaller hooks.
excluded = {
    "psycopg2", "psycopg2_binary", "oracledb", "clickhouse_connect", "trino", "pyhive",
    "thrift", "thrift_sasl", "pure_sasl", "puresasl", "kazoo", "pymysql", "tkinter",
    "_tkinter", "_tcl_data", "_tk_data", "pil", "pillow", "pypdfium2", "pypdfium2_raw",
    "pdfplumber", "pdfminer", "pdfminer_six", "docx", "python_docx", "lxml",
}
for filename, _, _ in files:
    if filename.startswith("rubik/_internal/"):
        package = filename.split("/")[2].casefold().split("-")[0].split(".")[0]
        if package in excluded or filename.casefold().endswith(".ipynb"):
            raise ValueError(f"Unexpected frozen dependency: {filename}")
print("Inventory exclusions verified:", sorted(excluded))
inventory = {
    "commit": os.environ["GITHUB_SHA"],
    "packageColumns": ["name", "version", "source", "sha256", "license", "matchedInputs"],
    "packages": sorted(rows),
    "otherColumns": ["file", "sourcePath", "sha256"],
    "other": native,
    "runtimeColumns": ["name", "version", "source", "sha256", "license"],
    "runtime": extra,
    "weightsColumns": ["name", "version", "source", "sha256", "license", "bytes"],
    "weights": weights,
    "fileColumns": ["path", "bytes", "sha256"],
    "files": files,
}
Path("inventory.json").write_text(json.dumps(inventory, indent=2, ensure_ascii=False), encoding="utf8")
