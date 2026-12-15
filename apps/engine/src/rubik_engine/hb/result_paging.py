"""Existing knowledge record/field paging, shared by all model tool results.

UTF-8 envelopes count the actual wire renderer when a measure is supplied.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

MAX_RESPONSE_BYTES = 16 * 1024
DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 200


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _size(value: Any) -> int:
    return len(_json(value).encode("utf-8"))


def _pointer_part(value: Any) -> str:
    return str(value).replace("~", "~0").replace("/", "~1")


def _read_pointer(payload: Any, pointer: str) -> Any:
    if not pointer.startswith("/"):
        raise ValueError("field must be a JSON pointer beginning with /")
    value = payload
    for raw in pointer[1:].split("/"):
        part = raw.replace("~1", "/").replace("~0", "~")
        value = value[int(part)] if isinstance(value, Sequence) and not isinstance(value, str) else value[part]
    # Materialize lazy catalogs only for explicit whole-field reads.
    return list(value) if isinstance(value, Sequence) and not isinstance(value, (str, bytes, list, tuple)) else value


def _next(params: Mapping[str, Any], **changes: Any) -> dict[str, Any]:
    return {**dict(params), **changes}


def _field_page(payload: dict, params: dict, *, max_bytes: int = MAX_RESPONSE_BYTES, measure=None) -> dict:
    pointer = str(params["field"])
    value = _read_pointer(payload, pointer)
    encoding = "text" if isinstance(value, str) else "json"
    text = value if encoding == "text" else _json(value)
    offset = int(params.get("text_offset", 0))
    if offset < 0 or offset > len(text):
        raise ValueError("text_offset is outside this stored field")

    def page(end: int) -> dict:
        more = end < len(text)
        return {"field": pointer, "encoding": encoding, "fragment": text[offset:end],
                "text_offset": offset, "next_text_offset": end if more else None,
                "total_characters": len(text), "complete": not more, "has_more": more,
                "next_args": _next(params, text_offset=end) if more else None,
                "note": "Concatenate fragments in text_offset order; decode JSON only after its final fragment."}

    size = measure or _size
    low, high = offset, len(text)
    if size(page(low)) > max_bytes:
        raise ValueError("continuation arguments exceed the result envelope; use shorter filters")
    while low < high:
        mid = (low + high + 1) // 2
        if size(page(mid)) <= max_bytes:
            low = mid
        else:
            high = mid - 1
    if low == offset and low < len(text):
        raise ValueError("no field content fits; use shorter filters")
    return page(low)


def _field_readers(value: Mapping[str, Any], pointer: str, params: dict) -> list[dict]:
    return [{"field": key, "bytes": _size(item), "read_args": _next(params, field=pointer + "/" + _pointer_part(key), text_offset=0)}
            for key, item in value.items()]


def _page(payload: dict, key: str, params: dict, *, max_bytes: int = MAX_RESPONSE_BYTES, measure=None) -> dict:
    if params.get("field"):
        return _field_page(payload, params, max_bytes=max_bytes, measure=measure)
    size = measure or _size
    offset, limit = int(params.get("offset", 0)), int(params.get("limit", DEFAULT_PAGE_SIZE))
    if offset < 0 or not 1 <= limit <= MAX_PAGE_SIZE:
        raise ValueError("offset must be non-negative and limit between 1 and 200")
    rows = payload[key]
    base = {name: value for name, value in payload.items() if name != key}
    deferred = []
    source_limited = bool(payload.get("possibly_truncated") or (payload.get("metadata") or {}).get("possibly_truncated"))

    def page(selected: list, end: int) -> dict:
        more = end < len(rows)
        return {**base, key: selected, "offset": offset, "returned": len(selected), "total": len(rows),
                "has_more": more, "complete": offset == 0 and not more and not deferred and not source_limited and base.get("retrieval_complete", True),
                **({"deferred_fields": deferred} if deferred else {}),
                "next_args": _next(params, offset=end) if more else None}

    # Keep a long overview from preventing access to every column/table page.
    # Its replacement is an explicit field reference and makes complete=false.
    for field in sorted(base, key=lambda field: _size(base[field]), reverse=True):
        if size(page([], offset)) <= max_bytes:
            break
        reader = {"field": field, "read_args": _next(params, field="/" + _pointer_part(field), text_offset=0)}
        deferred.append(reader)
        base[field] = {"deferred": True, "read_args": reader["read_args"]}
    if size(page([], offset)) > max_bytes:
        raise ValueError("continuation arguments exceed the result envelope; use shorter filters")
    selected = []
    for index in range(offset, min(len(rows), offset + limit)):
        candidate = page([*selected, rows[index]], index + 1)
        if size(candidate) > max_bytes:
            if not selected:
                if not isinstance(rows[index], Mapping):
                    return {"status": "record_too_large", "complete": False, "record_index": index,
                            "field_readers": [{"field": "record", "read_args": _next(params, field=f"/{key}/{index}", text_offset=0)}],
                            "next_record_args": _next(params, offset=index + 1),
                            "note": "Read this whole item through its field reader before advancing."}
                identity = {name: rows[index][name] for name in ("table", "table_name", "name", "object_id") if name in rows[index]}
                return {"status": "record_too_large", "complete": False, "record_index": index,
                        "identity": identity, "field_readers": _field_readers(rows[index], f"/{key}/{index}", params),
                        "common_field_readers": _field_readers(base, "", params),
                        **({"deferred_fields": deferred} if deferred else {}),
                        "next_record_args": _next(params, offset=index + 1),
                        "note": "Read this record through field_readers before advancing. No record has been returned."}
            break
        selected.append(rows[index])
    return page(selected, offset + len(selected))

