"""Build Umeko bundles from the repository root on Windows x64."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import urllib.request
import zipfile

OUT = Path("release")
MODEL = "bge-base-zh-v1.5"
REV = "71e50dc531959f9e04ebf190ea25b00261a0a186"
WEIGHTS = MODEL + "-r1"
TAG = "weights-" + WEIGHTS
FILES = {
    "tokenizer.json": ("tokenizer.json", 439124, "7dfbf1966ebf99d471c3796e9b457329d2b2182b817e144f1e904b957745c839"),
    "model.onnx": ("onnx/model_quantized.onnx", 102868746, "b665f3bba56c3119bc76ba131ebcc544d720a7408cb11581bdf354aaa0198d43"),
}
BASE = "https://github.com/umekolab/umeko-rubiksql/releases/download/"
ENGINE_PATH = {"engine": "rubik/rubik.exe"}
MODEL_PATHS = {"weights": MODEL, "model": MODEL + "/model.onnx", "tokenizer": MODEL + "/tokenizer.json"}


def require(ok, item):
    if not ok:
        raise ValueError(str(item))


def zip_tree(root, name, required):
    output = OUT / (name + ".zip")
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(root.rglob("*")):
            meta = path.lstat()
            require(not path.is_symlink() and not getattr(meta, "st_file_attributes", 0) & 1024, path)
            if stat.S_ISDIR(meta.st_mode):
                continue
            require(stat.S_ISREG(meta.st_mode), path)
            z.write(path, path.relative_to(root.parent).as_posix())
    with zipfile.ZipFile(output) as z:
        entries = z.infolist()
        require(0 < len(entries) <= 20000, len(entries))
        require(sum(i.file_size for i in entries) <= 12 * 1024**3, "unpacked size")
        seen = set()
        for i in entries:
            require(stat.S_IFMT(i.external_attr >> 16) in (0, stat.S_IFREG) and not i.is_dir(), i.filename)
            require(i.filename.casefold() not in seen, i.filename)
            seen.add(i.filename.casefold())
            for part in i.filename.split("/"):
                require(part and not part.endswith((" ", ".")) and not re.search(r'[\\:<>"|?*\x00-\x1f]', part), part)
                require(not re.fullmatch(r'CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM\d|LPT\d', part.split(".")[0], re.I), part)
        for key in required:
            require(z.getinfo(key).file_size > 0, key)
        print(output, len(entries), "regular files")
    with output.open("rb") as f:
        return dict(bytes=output.stat().st_size, sha256=hashlib.file_digest(f, "sha256").hexdigest(), format="zip")


def weights():
    root = Path("dist") / MODEL
    root.mkdir(parents=True)
    for name, (remote, size, digest) in FILES.items():
        url = f"https://huggingface.co/Xenova/{MODEL}/resolve/{REV}/{remote}"
        with urllib.request.urlopen(url, timeout=180) as response:
            data = response.read(size + 1)
        require(len(data) == size and hashlib.sha256(data).hexdigest() == digest, name)
        if name == "tokenizer.json":
            blob = b"blob %d\0" % size + data
            require(hashlib.sha1(blob).hexdigest() == "15df791881f91e7963c9e0d704de2f2037baa002", name)
        (root / name).write_bytes(data)
    return zip_tree(root, WEIGHTS, [MODEL + "/" + k for k in FILES])


def write_capabilities(stage, root):
    # Read the staged literals without importing the runtime or its SDK dependencies.
    import ast
    fields = {"VERSION": "bridge_version", "PROTOCOL_VERSION": "protocol_version",
              "CAPABILITIES": "capabilities", "DOCUMENT_FORMATS": "document_formats"}
    tree = ast.parse((stage / "umeko-bridge/contract.py").read_text(encoding="utf8"))
    values = {fields[t.id]: ast.literal_eval(node.value) for node in tree.body
              if isinstance(node, ast.Assign) for t in node.targets
              if isinstance(t, ast.Name) and t.id in fields}
    require(len(values) == len(fields), "incomplete bridge capabilities")
    (root / "capabilities.json").write_text(json.dumps(values, indent=2), encoding="utf8")


def engine(name):
    require(sys.version_info[:3] == (3, 11, 9) and sys.platform == "win32" and sys.maxsize > 2**32, sys.version)
    stage = Path("build/stage/apps").resolve()
    shutil.copytree("apps", stage)
    src = stage / "engine/src"
    timestamp = subprocess.check_output(["git", "show", "-s", "--format=%ct", "HEAD"], text=True)
    from datetime import datetime, UTC
    utc = datetime.fromtimestamp(int(timestamp), UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    (src / "rubik_engine/.build_version").write_text(utc, encoding="ascii")
    env = dict(os.environ, PYTHON_DOTENV_DISABLED="1", PYTHONPATH=str(src))
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", str(stage / "umeko-bridge/rubik.spec")], env=env, check=True)
    root = Path("dist/rubik")
    write_capabilities(stage, root)
    import pefile
    from xml.etree import ElementTree
    with pefile.PE(str(root / "rubik.exe")) as pe:
        resource, = [entry for entry in pe.DIRECTORY_ENTRY_RESOURCE.entries if entry.id == 24]
        data = resource.directory.entries[0].directory.entries[0].data.struct
        manifest = ElementTree.fromstring(pe.get_data(data.OffsetToData, data.Size))
        require(manifest.findtext(".//{*}activeCodePage") == "UTF-8", "activeCodePage")
    libraries = {path.name.casefold() for path in root.rglob("*.dll")}
    for dll in ("msvcp140.dll", "vcruntime140.dll"):
        require(dll in libraries, dll)
    print("PE activeCodePage UTF-8, msvcp140.dll, vcruntime140.dll verified")
    require((root / "_internal/rubik_engine/.build_version").read_text() == utc, "build time")
    subprocess.run([str(root / "rubik.exe"), "--sqlite-smoke"], env=env, check=True, timeout=90)
    return zip_tree(root, name, [ENGINE_PATH["engine"], "rubik/capabilities.json"])


def validate(doc, version):
    require(doc["schema"] == 1 and len(doc["assets"]) == 2, "schema")
    for asset, kind, platform, paths, ver, url in zip(doc["assets"], ["engines","weights"],
            ["windows-x64","all"], [ENGINE_PATH, MODEL_PATHS], [version, "1.0.0"],
            [f"v{version}/rubik-{version}-windows-x64.zip", f"{TAG}/{WEIGHTS}.zip"], strict=True):
        for field in ("id", "capability", "kind", "version"):
            require(isinstance(asset[field], str) and asset[field], field)
        require(len(asset["version"].split(".")) == 3, asset["version"])
        require(asset["kind"] == kind and asset["version"] == ver, kind)
        require(isinstance(asset["names"], list) and len(asset["names"]) == 2 and
                all(isinstance(v, str) and v for v in asset["names"]), "names")
        require(list(asset["variants"]) == [platform], platform)
        v = asset["variants"][platform]
        require(v["url"] == BASE + url and v["format"] == "zip" and v["paths"] == paths, platform)
        require(type(v["bytes"]) is int and 0 < v["bytes"] < 2**64 and re.fullmatch("[a-f0-9]{64}", v["sha256"]), platform)
        require(v.get("executable") == ["engine"] if kind == "engines" else "executable" not in v, platform)


if __name__ == "__main__":
    version = sys.argv[1]
    require(re.fullmatch(r"^\d+\.\d+\.\d+(-[a-z0-9-]+)?$", version), version)
    OUT.mkdir()
    name = f"rubik-{version}-windows-x64"
    exe = engine(name)
    if len(sys.argv) == 3 and sys.argv[2] == "--weights":
        model = weights()
    else:
        info = json.loads(subprocess.check_output(["gh", "api", "repos/umekolab/umeko-rubiksql/releases/tags/" + TAG]))
        asset, = [a for a in info["assets"] if a["name"] == WEIGHTS + ".zip"]
        require(asset["digest"].startswith("sha256:") and not info["draft"], TAG)
        model = dict(bytes=asset["size"], sha256=asset["digest"][7:], format="zip")
    exe.update(url=BASE + f"v{version}/{name}.zip", paths=ENGINE_PATH, executable=["engine"])
    model.update(url=BASE + f"{TAG}/{WEIGHTS}.zip", paths=MODEL_PATHS)
    doc = dict(schema=1, assets=[
        dict(id="data-qa-engine", capability="data-qa", kind="engines", version=version,
             names=["数据问答引擎","Data Q&A engine"], variants={"windows-x64": exe}),
        dict(id="data-qa-bge-base-zh", capability="data-qa", kind="weights", version="1.0.0",
             names=["数据问答中文嵌入模型","Chinese embeddings for data Q&A"], variants={"all": model})])
    raw = json.dumps(doc, ensure_ascii=False, indent=2)
    validate(json.loads(raw), version)
    (OUT / "manifest.json").write_text(raw + "\n", encoding="utf8", newline="\n")
    print(raw)

