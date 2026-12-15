"""上传件：`uploads/<upload_id>/<原文件名>`。四种 kind 各有扩展名与校验；SQLite / 业务元数据任一文件失败整目录删除。

说明 / 规则允许一次传多个文件（整个目录），并且允许非标准格式的文本文件：保存时逐文件校验，标准的留在上传目录里，
解析不过的挪到 `<upload_id>.source/`、在上传目录里留一个 `pending-conversion.json` 标记，等初始化任务先由模型转换成
标准文件写回上传目录的 `converted/` 子目录（不和用户自己传的同名文件撞在一起）。
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Protocol

from rubiksql_hb.schema import RULE_SCOPES

from ..errors import Unprocessable, ValidationError
from ..knowledge.convert import CONVERT_MAX_BYTES
from ..knowledge.parsers import decode_text, parse_description_file, parse_rules, parse_rules_files
from ..settings import Settings

UPLOAD_KINDS: dict[str, set[str]] = {"sqlite": {".sqlite", ".sqlite3", ".db"}, "descriptions": {".csv"}, "rules": {".json"}, "metadata": {".json"}}
UPLOAD_KINDS['documents'] = {'.pdf', '.docx', '.xlsx', '.csv', '.tsv', '.txt', '.md', '.html', '.htm', '.eml', '.zip'}
MULTI_FILE_KINDS = {'descriptions', 'rules', 'documents'}
MAX_FILES = 200
#: 「让模型转换成标准格式」可接受的原文扩展名（只支持文本类文件）。
CONVERT_SOURCE_SUFFIXES = {".csv", ".tsv", ".txt", ".md", ".json", ".jsonl", ".yaml", ".yml"}
_SQLITE_MAGIC = b"SQLite format 3\x00"
#: 单个分块的上限；客户端按网速自己选更小的块。
CHUNK_MAX_BYTES = 16 * 1024 * 1024
_UPLOAD_ID = re.compile(r"[0-9a-f]{32}")
_MANIFEST = ".manifest.json"
_DOCUMENT_KIND = ".documents-upload"
#: 待转换标记：只列出还没转换的文件，原文在 <upload_id>.source/ 下；标准文件照常留在上传目录里
PENDING_CONVERSION = "pending-conversion.json"
#: 允许多文件、允许非标准文本等模型转换的两种资料
CONVERTIBLE_KINDS = {"descriptions", "rules"}
#: 模型转换出的标准文件放在上传目录的这个子目录里
CONVERTED_DIR = "converted"
#: 详情页展示上传件内容时每个文件最多带回的字符数
PREVIEW_CHARS = 200_000
_STANDARD_NAME = {"descriptions": "CSV", "rules": "JSON"}


class UploadPart(Protocol):
    """一个待写入的文件：名字 + 分块读取。FastAPI 的 UploadFile 天然满足。"""

    filename: str | None

    async def read(self, size: int = -1) -> bytes: ...


def _reject_constant(_: str) -> Any:
    raise ValueError("NaN / Infinity 不是合法 JSON")


class UploadStore:
    def __init__(self, settings: Settings) -> None:
        self.root = settings.uploads_dir
        self.max_bytes = settings.upload_max_mb * 1024 * 1024
        self.max_mb = settings.upload_max_mb

    def directory(self, upload_id: str) -> Path:
        return self.root / upload_id

    async def save(self, kind: str, parts: list[UploadPart]) -> dict[str, Any]:
        if kind not in UPLOAD_KINDS:
            raise ValidationError("kind 必须是 sqlite / descriptions / rules / metadata")
        if not parts:
            raise ValidationError("请先选择要上传的文件")
        if kind not in MULTI_FILE_KINDS and len(parts) > 1:
            raise ValidationError("这里每次只能上传一个文件")
        if len(parts) > MAX_FILES:
            raise ValidationError(f"一次最多上传 {MAX_FILES} 个文件")
        upload_id = uuid.uuid4().hex
        directory = self.directory(upload_id)
        directory.mkdir(parents=True, exist_ok=False)
        total = 0
        written: list[dict[str, Any]] = []
        seen: set[str] = set()
        try:
            for part in parts:
                name = self._clean_name(kind, part.filename, seen)
                target = directory / name
                size = 0
                with target.open("xb") as fh:
                    while chunk := await part.read(1024 * 1024):
                        size += len(chunk)
                        total += len(chunk)
                        if total > self.max_bytes:
                            raise ValidationError(f"一次上传不能超过 {self.max_mb} MB；较大文件请先放到服务器，再填写服务器路径")
                        fh.write(chunk)
                written.append({"name": name, "bytes": size})
            checked = self._validate_or_defer(kind, upload_id, written)
            if kind == 'documents':
                (directory / _DOCUMENT_KIND).touch()
        except Exception:
            self.discard(upload_id)
            raise
        return {"upload_id": upload_id, "total_bytes": total, **checked}

    @staticmethod
    def _clean_name(kind: str, filename: str | None, seen: set[str]) -> str:
        name = Path(filename or "file").name
        if name.lower() in seen:
            raise ValidationError(f"文件名重复：{name}")
        seen.add(name.lower())
        allowed = UPLOAD_KINDS[kind] | (CONVERT_SOURCE_SUFFIXES if kind in CONVERTIBLE_KINDS else set())
        if Path(name).suffix.lower() not in allowed or name.startswith(".") or any(ch in name for ch in '<>:"|?*\\/'):
            raise ValidationError(f"文件类型不正确，请选择 {'/'.join(sorted(allowed))} 文件：{name}")
        return name

    # ---- 分块上传：网关（如 Cloudflare）限定单个请求 100 秒内必须应答，大文件一次传完会被掐断 ----

    def staging(self, upload_id: str) -> Path:
        """未收齐的文件放在兄弟目录，收齐并校验后才成为上传件。"""
        if not _UPLOAD_ID.fullmatch(upload_id):
            raise ValidationError("上传编号不合法")
        return self.root / f"{upload_id}.parts"

    def _manifest(self, upload_id: str) -> dict[str, Any]:
        path = self.staging(upload_id) / _MANIFEST
        if not path.is_file():
            raise Unprocessable("这次上传不存在或已过期，请重新选择文件上传")
        return json.loads(path.read_text(encoding="utf-8"))

    def begin(self, kind: str, files: list[dict[str, Any]]) -> dict[str, Any]:
        if kind not in UPLOAD_KINDS:
            raise ValidationError("kind 必须是 sqlite / descriptions / rules / metadata")
        if not files:
            raise ValidationError("请先选择要上传的文件")
        if kind not in MULTI_FILE_KINDS and len(files) > 1:
            raise ValidationError("这里每次只能上传一个文件")
        if len(files) > MAX_FILES:
            raise ValidationError(f"一次最多上传 {MAX_FILES} 个文件")
        seen: set[str] = set()
        declared = []
        for item in files:
            size = item.get("bytes")
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise ValidationError("文件大小不合法")
            declared.append({"name": self._clean_name(kind, str(item.get("name") or ""), seen), "bytes": size})
        if sum(item["bytes"] for item in declared) > self.max_bytes:
            raise ValidationError(f"一次上传不能超过 {self.max_mb} MB；较大文件请先放到服务器，再填写服务器路径")
        self._sweep_staging()
        upload_id = uuid.uuid4().hex
        staging = self.staging(upload_id)
        staging.mkdir(parents=True, exist_ok=False)
        (staging / _MANIFEST).write_text(json.dumps({"kind": kind, "files": declared}, ensure_ascii=False), encoding="utf-8")
        return {"upload_id": upload_id, "chunk_max_bytes": CHUNK_MAX_BYTES}

    def append(self, upload_id: str, name: str, offset: int, data: bytes) -> dict[str, Any]:
        """按偏移追加；同一块重发（上一次的应答丢了）视为已收到。"""
        manifest = self._manifest(upload_id)
        declared = next((item for item in manifest["files"] if item["name"] == name), None)
        if declared is None:
            raise ValidationError(f"这次上传里没有文件：{name}")
        if len(data) > CHUNK_MAX_BYTES:
            raise ValidationError(f"单个分块不能超过 {CHUNK_MAX_BYTES // (1024 * 1024)} MB")
        target = self.staging(upload_id) / name
        received = target.stat().st_size if target.exists() else 0
        if offset == received:
            if received + len(data) > declared["bytes"]:
                raise ValidationError("收到的内容超过了声明的文件大小")
            with target.open("ab") as fh:
                fh.write(data)
            received += len(data)
        elif offset + len(data) > received:
            raise ValidationError(f"分块位置不对：服务器已收到 {received} 字节")
        return {"received": received}

    def finish(self, upload_id: str) -> dict[str, Any]:
        staging = self.staging(upload_id)
        directory = self.directory(upload_id)
        if not staging.exists() and directory.is_dir():
            # 上一次收尾已经成功、只是应答没送到：重发得到同样的结果。
            summary = self.describe(upload_id)
            files = [{"name": f["name"], "bytes": f["bytes"], "format": f["format"], "status": "ok", "reason": None} for f in summary["files"]]
            files += [{"name": s["name"], "bytes": s["bytes"], "format": None, "status": "convert", "reason": s["reason"]} for s in summary["sources"] if summary["needs_conversion"]]
            pending = [f for f in files if f["status"] == "convert"]
            return {"upload_id": upload_id, "files": files, "total_bytes": sum(item["bytes"] for item in files),
                    "needs_conversion": bool(pending), "reason": pending[0]["reason"] if pending else None,
                    **({"reused_conversion": True} if summary["converted"] else {})}
        manifest = self._manifest(upload_id)
        kind = manifest["kind"]
        try:
            for item in manifest["files"]:
                target = staging / item["name"]
                if (target.stat().st_size if target.exists() else 0) != item["bytes"]:
                    raise ValidationError(f"文件没有传完整：{item['name']}")
            (staging / _MANIFEST).unlink()
            directory = self.directory(upload_id)
            staging.rename(directory)
            checked = self._validate_or_defer(kind, upload_id, manifest["files"])
            if kind == 'documents':
                (directory / _DOCUMENT_KIND).touch()
        except Exception:
            self.discard(upload_id)
            raise
        return {"upload_id": upload_id, "total_bytes": sum(item["bytes"] for item in manifest["files"]), **checked}

    def _sweep_staging(self) -> None:
        """中途放弃的分块上传留下的目录，一天后清掉。"""
        if not self.root.is_dir():
            return
        for path in self.root.glob("*.parts"):
            if path.is_dir() and time.time() - path.stat().st_mtime > 86_400:
                shutil.rmtree(path, ignore_errors=True)

    # ---- 逐文件校验 ----

    @staticmethod
    def _check_file(kind: str, path: Path, name: str) -> dict[str, Any]:
        """一个文件的校验结果：{"name", "format", "status", "reason"}。

        SQLite / 业务元数据不合格直接抛 ValidationError（没有转换一说）；说明 / 规则不合格只标成 status=convert 并带原因，
        等初始化时由模型转换。format 是识别出的标准写法，只在 status=ok 时有值。
        """
        suffix = Path(name).suffix.lower()
        if kind == 'documents':
            return {'name': name, 'format': suffix.lstrip('.'), 'status': 'ok', 'reason': None}
        if kind == "sqlite":
            with path.open("rb") as fh:
                if fh.read(len(_SQLITE_MAGIC)) != _SQLITE_MAGIC:
                    raise ValidationError("不是合法的 SQLite 3 文件")
            return {"name": name, "format": "sqlite", "status": "ok", "reason": None}
        if kind == "metadata":
            try:
                json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=_reject_constant)
            except (ValueError, UnicodeDecodeError) as exc:
                raise ValidationError(f"业务元数据 JSON 无法解析：{exc}") from exc
            return {"name": name, "format": "json", "status": "ok", "reason": None}
        if suffix not in UPLOAD_KINDS[kind]:
            return {"name": name, "format": None, "status": "convert", "reason": f"{name}：不是 {_STANDARD_NAME[kind]} 文件，初始化时先由模型转换成标准格式"}
        try:
            if kind == "descriptions":
                fmt = parse_description_file(path, name).formats[name]
            else:
                # 初始化导入规则时 main 只认这两个 scope；在这里拦下，别等跑到一半才失败。
                for rule in parse_rules(path):
                    if rule.scope and rule.scope not in RULE_SCOPES:
                        raise Unprocessable(f"{name}：规则 {rule.title} 的 scope 只能是 global 或 database（收到 {rule.scope!r}）")
                fmt = "json"
        except Unprocessable as exc:
            return {"name": name, "format": None, "status": "convert", "reason": str(exc)}
        return {"name": name, "format": fmt, "status": "ok", "reason": None}

    def _validate_or_defer(self, kind: str, upload_id: str, files: list[dict[str, Any]]) -> dict[str, Any]:
        """逐文件校验：标准文件留在原地；说明 / 规则里解析不过的文本挪去待转换，而不是整包拒绝。"""
        directory = self.directory(upload_id)
        checked = [{**self._check_file(kind, directory / item["name"], item["name"]), "bytes": item["bytes"]} for item in files]
        if kind == "rules":
            _, duplicates = parse_rules_files([directory / c["name"] for c in checked if c["status"] == "ok"], root=directory)
            if duplicates:
                detail = "；".join(f"{d.second} 里的规则 '{d.title}' 与 {d.first} 重复" for d in duplicates[:5])
                raise ValidationError(f"{detail}，请去掉其中一份后重新上传")
        pending = [c for c in checked if c["status"] == "convert"]
        if pending:
            if sum(c["bytes"] for c in pending) > CONVERT_MAX_BYTES:
                raise ValidationError(f"不是标准格式的文件合计超过 {CONVERT_MAX_BYTES // (1024 * 1024)} MB，模型无法转换；请整理成标准格式后上传")
            self._defer(kind, upload_id, pending)
            cached = self._conversion_cache_path(upload_id)
            if cached.is_file():
                converted = json.loads(cached.read_text(encoding="utf-8"))["files"]
                written = self.complete_conversion(upload_id, converted, cacheable=False)
                return {"files": [c for c in checked if c["status"] == "ok"] + written,
                        "needs_conversion": False, "reason": None, "reused_conversion": True}
        return {"files": [{k: c[k] for k in ("name", "bytes", "format", "status", "reason")} for c in checked],
                "needs_conversion": bool(pending), "reason": pending[0]["reason"] if pending else None}

    def _defer(self, kind: str, upload_id: str, pending: list[dict[str, Any]]) -> None:
        directory = self.directory(upload_id)
        source_dir = self.source_directory(upload_id)
        shutil.rmtree(source_dir, ignore_errors=True)
        source_dir.mkdir(parents=True)
        for item in pending:
            (directory / item["name"]).replace(source_dir / item["name"])
        marker = {"kind": kind, "reason": pending[0]["reason"], "files": [{"name": c["name"], "bytes": c["bytes"], "reason": c["reason"]} for c in pending]}
        (directory / PENDING_CONVERSION).write_text(json.dumps(marker, ensure_ascii=False), encoding="utf-8")

    def pending_conversion(self, upload_id: str | None) -> dict[str, Any] | None:
        """还没转换成标准格式的上传件：返回标记内容；已是标准格式或未指定返回 None。"""
        if not upload_id or not _UPLOAD_ID.fullmatch(upload_id):
            return None
        marker = self.directory(upload_id) / PENDING_CONVERSION
        if not marker.is_file():
            return None
        return json.loads(marker.read_text(encoding="utf-8"))

    def conversion_sources(self, upload_id: str) -> list[tuple[str, bytes]]:
        marker = self.pending_conversion(upload_id)
        if marker is None:
            raise Unprocessable(f"上传件 {upload_id} 不需要转换")
        source_dir = self.source_directory(upload_id)
        return [(item["name"], (source_dir / item["name"]).read_bytes()) for item in marker["files"]]

    def _conversion_cache_path(self, upload_id: str) -> Path:
        """Identical ordered source files and kind share validated standard outputs.

        The v1 cache is outside uploads/versions, so it survives their deletion.
        Bump the namespace if the standard conversion contract changes.
        """
        marker = self.pending_conversion(upload_id)
        files = [(item["name"], hashlib.sha256((self.source_directory(upload_id) / item["name"]).read_bytes()).hexdigest())
                 for item in marker["files"]]
        key = hashlib.sha256(json.dumps([marker["kind"], files], ensure_ascii=False).encode("utf-8")).hexdigest()
        return self.root / ".conversion-cache-v1" / f"{key}.json"

    def complete_conversion(self, upload_id: str, converted: list[tuple[str, str]], *, cacheable: bool = True) -> list[dict[str, Any]]:
        """把模型转换出的标准文件写进上传目录的 converted/ 子目录并逐个按标准格式校验；校验不过就保持待转换状态。"""
        marker = self.pending_conversion(upload_id)
        if marker is None:
            raise Unprocessable(f"上传件 {upload_id} 不需要转换")
        if not converted:
            raise Unprocessable("没有可保存的转换结果")
        kind = marker["kind"]
        directory = self.directory(upload_id)
        (directory / CONVERTED_DIR).mkdir(exist_ok=True)
        written: list[dict[str, Any]] = []
        seen: set[str] = set()
        try:
            for name, text in converted:
                clean = self._clean_name(kind, name, seen)
                data = text.encode("utf-8")
                (directory / CONVERTED_DIR / clean).write_bytes(data)
                written.append({"name": f"{CONVERTED_DIR}/{clean}", "bytes": len(data)})
            for item in written:
                checked = self._check_file(kind, directory / item["name"], item["name"])
                if checked["status"] != "ok":
                    raise ValidationError(checked["reason"])
                item.update(format=checked["format"], status="ok", reason=None, converted=True)
        except Exception:
            for item in written:
                (directory / item["name"]).unlink(missing_ok=True)
            if not any((directory / CONVERTED_DIR).iterdir()):
                (directory / CONVERTED_DIR).rmdir()
            raise
        if cacheable:
            cached = self._conversion_cache_path(upload_id)
            cached.parent.mkdir(exist_ok=True)
            temporary = cached.with_suffix(f".{uuid.uuid4().hex}.tmp")
            temporary.write_text(json.dumps({"files": converted}, ensure_ascii=False), encoding="utf-8")
            temporary.replace(cached)
        (directory / PENDING_CONVERSION).unlink()
        return written

    def download(self, upload_id: str, kind: str, name: str | None = None) -> tuple[bytes, str, str]:
        """Read full standard files, never the truncated UI preview or source text."""
        if not _UPLOAD_ID.fullmatch(upload_id or ""):
            raise ValidationError("上传编号不合法")
        if kind not in CONVERTIBLE_KINDS:
            raise ValidationError("只支持下载说明 CSV 或规则 JSON")
        directory = self.directory(upload_id)
        files = self.files(upload_id, kind)
        by_name = {path.relative_to(directory).as_posix(): path for path in files}
        if name is not None:
            if name not in by_name:
                raise Unprocessable("上传件里没有这个标准文件")
            path = by_name[name]
            return path.read_bytes(), "text/csv" if kind == "descriptions" else "application/json", path.name
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for relative, path in by_name.items():
                archive.write(path, relative)
        return output.getvalue(), "application/zip", f"{kind}-{upload_id[:8]}.zip"

    def describe(self, upload_id: str, kind: str | None = None) -> dict[str, Any]:
        """详情页查看：标准文件（含模型转换的结果）的内容，以及转换前的原文件名。给了 kind 才能识别每个文件的标准写法。"""
        if not _UPLOAD_ID.fullmatch(upload_id or ""):
            raise ValidationError("上传编号不合法")
        directory = self.directory(upload_id)
        if not directory.is_dir():
            raise Unprocessable(f"上传件 {upload_id} 不存在或已清理")
        pending = self.pending_conversion(upload_id)
        if (directory / _DOCUMENT_KIND).exists():
            kind = 'documents'
        files = []
        for path in sorted(p for p in directory.rglob("*") if p.is_file() and p.name not in (PENDING_CONVERSION, _DOCUMENT_KIND)):
            name = path.relative_to(directory).as_posix()
            if kind == 'documents':
                files.append({'name': name, 'bytes': path.stat().st_size, 'text': '', 'truncated': False,
                              'format': path.suffix.lower().lstrip('.'), 'converted': False})
                continue
            data = path.read_bytes()
            try:
                text = decode_text(data)  # 直接按 GBK 读进来的说明，预览也按 GBK 显示
            except UnicodeDecodeError:
                text = data.decode("utf-8-sig", errors="replace")
            fmt = self._check_file(kind, path, name)["format"] if kind in CONVERTIBLE_KINDS else None
            files.append({"name": name, "bytes": path.stat().st_size, "text": text[:PREVIEW_CHARS], "truncated": len(text) > PREVIEW_CHARS,
                          "format": fmt, "converted": name.startswith(f"{CONVERTED_DIR}/")})
        source_dir = self.source_directory(upload_id)
        reasons = {item["name"]: item.get("reason") for item in (pending or {}).get("files", [])}
        sources = [{"name": p.name, "bytes": p.stat().st_size, "reason": reasons.get(p.name)} for p in sorted(source_dir.iterdir())] if source_dir.is_dir() else []
        return {"upload_id": upload_id, "files": files, "sources": sources, "converted": bool(sources) and pending is None, "needs_conversion": pending is not None}

    def source_directory(self, upload_id: str) -> Path:
        """转换原文件存放的兄弟目录，避免混进上传目录被 rglob 当成说明读。"""
        return self.root / f"{upload_id}.source"

    def description_originals(self, upload_id: str) -> list[tuple[str, Path]]:
        """范围预检只读用户原文；已有转换结果时也不把模型生成的文本当成原文。"""
        if not _UPLOAD_ID.fullmatch(upload_id or ""):
            raise ValidationError("上传编号不合法")
        directory = self.directory(upload_id)
        if not directory.is_dir():
            raise Unprocessable(f"上传件 {upload_id} 不存在或已清理")
        source_dir = self.source_directory(upload_id)
        files = [(p.relative_to(directory).as_posix(), p) for p in sorted(directory.rglob("*"))
                 if p.is_file() and p.name not in (PENDING_CONVERSION, _DOCUMENT_KIND)
                 and (not source_dir.is_dir() or CONVERTED_DIR not in p.relative_to(directory).parts)]
        if source_dir.is_dir():
            files += [(p.name, p) for p in sorted(source_dir.iterdir()) if p.is_file()]
        return files

    def discard(self, upload_id: str) -> None:
        shutil.rmtree(self.directory(upload_id), ignore_errors=True)
        shutil.rmtree(self.source_directory(upload_id), ignore_errors=True)
        shutil.rmtree(self.root / f"{upload_id}.parts", ignore_errors=True)

    def files(self, upload_id: str, kind: str) -> list[Path]:
        directory = self.directory(upload_id)
        if not directory.is_dir():
            raise Unprocessable(f"上传件 {upload_id} 不存在或已清理")
        if (directory / PENDING_CONVERSION).is_file():
            raise Unprocessable(f"上传件 {upload_id} 还没有转换成标准格式")
        files = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in UPLOAD_KINDS[kind])
        if not files:
            raise Unprocessable(f"上传件 {upload_id} 里没有 {kind} 文件")
        return files

    def path(self, upload_id: str | None, kind: str) -> Path | None:
        """构建时用：说明 / 规则给目录（可能有多个文件，含 converted/ 子目录），其余给文件；未指定返回 None。"""
        if not upload_id:
            return None
        files = self.files(upload_id, kind)
        return self.directory(upload_id) if kind in CONVERTIBLE_KINDS else files[0]

    def owns(self, path: Path) -> bool:
        return self.root in path.resolve().parents
