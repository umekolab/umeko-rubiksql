"""Asynchronous, cancellable knowledge conversion previews.

This module deliberately keeps preview state outside the canonical knowledge
tables.  Parsing standard files is a local operation and never constructs a
model client.  A model client is created only after the caller supplied an
explicit URL, key and model for that one preview.
"""
from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import time
from pathlib import Path
from uuid import uuid4

from scope_admin import AdminError

from rubik_engine.knowledge.parsers import decode_text, parse_description_file, parse_rules


DEFAULT_DEADLINE_S = 600.0
DEFAULT_TTL_S = 1800.0
_LOCK = threading.RLock()
_PREVIEWS: dict[str, dict] = {}
_TASKS: dict[str, threading.Thread] = {}


def _now() -> float:
    return time.time()


def _clean_warnings(items) -> list[str]:
    out=[]
    for value in items or ():
        if isinstance(value, str) and value not in out:
            out.append(value)
        if len(out) >= 50:
            break
    return out


def _read_text(path: Path) -> str:
    return decode_text(path.read_bytes())


def _json_rules(path: Path) -> tuple[list[dict], str | None]:
    """Parse both engine rule JSON and the bridge's canonical JSON shape."""
    try:
        text = _read_text(path)
        data = json.loads(text)
    except Exception as exc:
        return [], str(exc)
    if isinstance(data, dict):
        data = data.get("rules")
    if not isinstance(data, list) or not data:
        return [], "规则 JSON 必须是非空数组"
    if not all(isinstance(i, dict) and "content" in i for i in data):
        try:
            rules = parse_rules(path)
            return [dict(title=raw.get("display_title") or rule.title, rule_key=rule.title,
                         content=rule.description, triggers=rule.triggers, enabled=True,
                         origin="upload", logical_source_id=raw.get("logical_source_id"))
                    for raw, rule in zip(data, rules, strict=True)], None
        except Exception as exc:
            return [], str(exc)
    out=[]
    for idx, item in enumerate(data, 1):
        if not isinstance(item, dict):
            return [], f"规则 #{idx} 不是对象"
        title=item.get("title")
        content=item.get("content")
        if not isinstance(title, str) or not title.strip():
            return [], f"规则 #{idx}：title 不能为空"
        if not isinstance(content, str) or not content.strip():
            return [], f"规则 #{idx}（{title}）：content 不能为空"
        triggers=item.get("triggers", item.get("aliases", []))
        if isinstance(triggers, str):
            triggers=[triggers]
        if not isinstance(triggers, list) or any(not isinstance(x, str) for x in triggers):
            return [], f"规则 #{idx}（{title}）：triggers 必须是文本数组"
        key=item.get("rule_key")
        if key is not None and (not isinstance(key, str) or not key.strip()):
            return [], f"规则 #{idx}（{title}）：rule_key 无效"
        # Engine-standard JSON uses an ASCII title as its stable key.  The
        # bridge shape may use Chinese title and provide rule_key separately.
        out.append(dict(title=title.strip(), content=content.strip(),
                        rule_key=(key.strip() if isinstance(key, str) else title.strip()),
                        triggers=list(dict.fromkeys(x.strip() for x in triggers if x.strip())),
                        logical_source_id=item.get("logical_source_id"),
                        enabled=item.get("enabled", True), origin="upload",
                        display_title=item.get("display_title")))
    return out, None


def _csv_descriptions(path: Path, logical_source_id=None) -> tuple[list[dict], list[str], str | None]:
    try:
        parsed=parse_description_file(path)
    except Exception as exc:
        return [], [], str(exc)
    out=[]
    for table, content in parsed.tables.items():
        out.append(dict(logical_source_id=logical_source_id, table_name=table,
                        column_name="", content=content, enabled=True, origin="upload"))
    for note in parsed.columns:
        out.append(dict(logical_source_id=logical_source_id, table_name=note.table,
                        column_name=note.column, content=note.description or "",
                        enabled=True, origin="upload"))
    if not out:
        return [], _clean_warnings(parsed.warnings), "CSV 中没有可提交的描述"
    return out, _clean_warnings(parsed.warnings), None


def _standard(path: Path, kind: str, logical_source_id=None) -> tuple[list[dict], list[str], str | None]:
    if kind == "rules":
        items, error = _json_rules(path)
        for item in items:
            if item.get("logical_source_id") is None:
                item["logical_source_id"] = logical_source_id
        return items, [], error
    items, warnings, error = _csv_descriptions(path, logical_source_id)
    return items, warnings, error


def _extract(path: Path) -> tuple[list[tuple[str, str]], list[str]]:
    suffix=path.suffix.lower()
    if suffix == ".docx" and path.read_bytes()[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        raise AdminError(422, {"error": "encrypted_document", "error_code": "encrypted_document"})
    if suffix in {".docx", ".pdf", ".html", ".htm", ".eml"}:
        try:
            from rubik_engine.documents.parsing import parse_file
            pages=parse_file(path)
        except Exception as exc:
            cause = exc
            while cause is not None:
                if type(cause).__name__ in ("PDFPasswordIncorrect", "PDFEncryptionError"):
                    raise AdminError(422, {"error": "encrypted_document", "error_code": "encrypted_document"}) from exc
                cause = cause.__cause__ or cause.__context__
            raise
        warnings=[w for page in pages for w in getattr(page, "warnings", ())]
        text="\n\n".join(getattr(page, "text", "") or "" for page in pages).strip()
        if not text:
            if any("pdf_no_extractable_text" in w for w in warnings):
                raise AdminError(422, {"error": "pdf_no_extractable_text", "error_code": "pdf_no_extractable_text"})
            raise AdminError(422, {"error": "empty_document", "error_code": "empty_document"})
        if len(text.encode("utf-8")) > 8 * 1024 * 1024:
            raise AdminError(413, {"error": "extracted_text_too_large", "error_code": "extracted_text_too_large"})
        return [(path.name, text)], warnings
    try:
        text=_read_text(path)
    except Exception as exc:
        raise AdminError(422, {"error": "invalid_text", "error_code": "invalid_text", "parse_error": str(exc)}) from exc
    if len(text.encode("utf-8")) > 8 * 1024 * 1024:
        raise AdminError(413, {"error": "extracted_text_too_large", "error_code": "extracted_text_too_large"})
    return [(path.name, text)], []


def _make_client(bridge, chat):
    if not chat or not isinstance(chat, (list, tuple)) or len(chat) != 3 or not all(isinstance(x, str) and x for x in chat):
        raise AdminError(400, {"error": "model_required", "error_code": "model_required"})
    route=bridge.relay.ephemeral_entry(tuple(chat))
    try:
        from rubik_engine.hb.llm import ChatClient, LLMSpec, STANDARD_WIRE
        client=ChatClient(LLMSpec(model=route["model"], base_url=route["base_url"], api_key=route["api_key"]), wire=STANDARD_WIRE)
    except Exception:
        bridge.relay.revoke(route["route"])
        raise
    return client, route["route"]


def _convert_sync(record: dict, bridge, chat, deadline_s: float):
    path=Path(record["path"])
    client = route = None
    event = record["_cancel_event"]

    async def bounded():
        from rubik_engine.knowledge.convert import Progress, convert_upload
        with _LOCK:
            record["_task"] = asyncio.current_task()
            if event.is_set():
                raise asyncio.CancelledError
        async with asyncio.timeout(deadline_s):
            return await convert_upload(record["kind"], files, client, Progress(),
                                        preserve_display_title=record["kind"] == "rules")

    try:
        files, warnings = _extract(path)
        if event.is_set():
            raise asyncio.CancelledError
        client, route = _make_client(bridge, chat)
        record["route"] = route
        converted = asyncio.run(bounded())
        items = []
        with tempfile.TemporaryDirectory(prefix="rubik-preview-") as tmp:
            for name, text in converted.files:
                temp = Path(tmp) / Path(name).name
                temp.write_text(text, encoding="utf-8")
                more, extra, error = _standard(temp, record["kind"], record.get("logical_source_id"))
                if error:
                    raise AdminError(422, {"error_code": "model_output_invalid"})
                items.extend(more)
                warnings.extend(extra)
        result = dict(status="ready", items=items,
                      warnings=_clean_warnings([*warnings, *converted.warnings]))
    except asyncio.CancelledError:
        result = dict(status="cancelled", error_code="cancelled")
    except Exception as exc:
        code = ("conversion_timeout" if isinstance(exc, TimeoutError) else
                exc.payload["error_code"] if isinstance(exc, AdminError) else "conversion_failed")
        result = dict(status="failed", error=code, error_code=code)
    finally:
        if route:
            bridge.relay.revoke(route)
        if client and hasattr(client, "close"):
            client.close()
        with _LOCK:
            record.pop("_task", None)
            record.pop("_bridge", None)
            _TASKS.pop(record["preview_id"], None)
            if not event.is_set():
                record.update(result, finished_at=_now())


def start_preview(root, bridge, kind: str, owner_kind: str, owner_id: str, payload: dict, *, headers=None, chat=None,
                  deadline_s: float = DEFAULT_DEADLINE_S, ttl_s: float = DEFAULT_TTL_S):
    """Create a preview and return its public status payload."""
    if kind not in {"rules", "descriptions"}:
        raise AdminError(400, {"error": "invalid_kind", "error_code": "invalid_kind"})
    path=Path(payload.get("path") or "")
    if not path.is_file():
        raise AdminError(400, {"error": "invalid_path", "error_code": "invalid_path"})
    preview_id="preview_"+uuid4().hex[:20]
    record=dict(preview_id=preview_id, owner_kind=owner_kind, owner_id=owner_id, kind=kind,
                path=str(path), logical_source_id=payload.get("logical_source_id"),
                status="queued", items=[], warnings=[], created_at=_now(),
                expires_at=_now()+float(payload.get("ttl_s", ttl_s)), _bridge=bridge,
                _cancel_event=threading.Event())
    suffix=path.suffix.lower()
    if kind == "rules" and suffix == ".json" or kind == "descriptions" and suffix == ".csv":
        items,warnings,error=_standard(path,kind,record["logical_source_id"])
        if error and not payload.get("force_model_conversion", False):
            record.update(status="needs_model_conversion", error="needs_model_conversion",
                          error_code="needs_model_conversion", parse_error=error,
                          can_convert_with_model=True, warnings=warnings)
        elif error:
            record["status"]="queued"
        else:
            record.update(status="ready",items=items,warnings=warnings,finished_at=_now())
    elif suffix in {".json", ".csv"} and not payload.get("force_model_conversion"):
        record.update(status="needs_model_conversion", error_code="needs_model_conversion",
                      parse_error="格式与知识类型不匹配", can_convert_with_model=True)
    elif suffix not in {".docx", ".pdf", ".html", ".htm", ".eml", ".md", ".txt", ".tsv", ".json", ".csv"}:
        raise AdminError(400, dict(error="unsupported_format", error_code="unsupported_format"))
    from preview_commit import targets
    record["targets"] = targets(bridge, record)
    if record["status"] == "queued":
        if chat is None and headers:
            chat=(headers.get("X-Rubik-URL"),headers.get("X-Rubik-KEY"),headers.get("X-Rubik-MODEL"))
        if not chat or not all(isinstance(x,str) and x for x in chat):
            raise AdminError(400, {"error": "model_required", "error_code": "model_required"})
    with _LOCK:
        for key, old in list(_PREVIEWS.items()):
            if key not in _TASKS and _expired(old):
                del _PREVIEWS[key]
        _PREVIEWS[preview_id] = record
        if record["status"] == "queued":
            worker=threading.Thread(target=_convert_sync,args=(record,bridge,chat,float(deadline_s)),daemon=True)
            _TASKS[preview_id]=worker
            worker.start()
        else:
            record.pop("_bridge", None)
        return public(record)


def _expired(record):
    return _now() > float(record.get("expires_at", 0))


def public(record: dict) -> dict:
    result={k:v for k,v in record.items() if not k.startswith("_") and k not in {"path", "route", "targets"}}
    result["warnings"]=_clean_warnings(result.get("warnings"))
    return result


def _stop_conversion(record):
    record["_cancel_event"].set()
    task = record.get("_task")
    if task:
        try:
            task.get_loop().call_soon_threadsafe(task.cancel)
        except RuntimeError:
            pass  # Event loop already exited.
    return record.get("_bridge"), record.get("route")


def get_preview(preview_id: str):
    bridge = route = None
    with _LOCK:
        record=_PREVIEWS.get(preview_id)
        if not record:
            raise AdminError(404, {"error": "preview_not_found", "error_code": "preview_not_found"})
        if _expired(record) and record.get("status") not in {"committed", "cancelled"}:
            if record["status"] in {"queued", "running"}:
                bridge, route = _stop_conversion(record)
            record.update(status="failed", error="preview_expired", error_code="preview_expired")
        result = public(record)
    if bridge and route:
        bridge.relay.revoke(route)
    return result


def cancel_preview(preview_id: str):
    with _LOCK:
        record=_PREVIEWS.get(preview_id)
        if not record:
            raise AdminError(404, {"error": "preview_not_found", "error_code": "preview_not_found"})
        if record["status"] == "committed":
            raise AdminError(409, dict(error="already_committed", error_code="already_committed"))
        record.update(status="cancelled", error="cancelled", error_code="cancelled", items=[], finished_at=_now())
        bridge, route = _stop_conversion(record)
    if bridge and route:
        bridge.relay.revoke(route)
    return public(record)


