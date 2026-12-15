"""Pure OpenAI-wire compatibility decisions shared by product transports.

Only a caller can identify program-owned defaults. This module never infers
ownership from a provider/model name and never judges an assistant's answer.
"""
from __future__ import annotations

import base64
import binascii
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ParameterError:
    parameters: tuple[str, ...]
    message: str = ""
    code: str = ""
    replacements: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CompatDecision:
    payload: dict[str, Any]
    removed: tuple[str, ...] = ()
    replaced: Mapping[str, str] = field(default_factory=dict)


_FIELD = r"[A-Za-z_][A-Za-z0-9_]*"
_CAPS = frozenset({"max_tokens", "max_completion_tokens"})
_PROTECTED = frozenset({"model", "messages", "tools", "stream", "json_schema"})
_UNSUPPORTED_CODES = frozenset({
    "unsupported_parameter", "unsupported_parameters", "unsupported_params",
    "unknown_parameter", "unrecognized_parameter", "unexpected_parameter",
    "parameter_not_supported", "unsupported_value",
})
_NON_COMPAT_CODES = frozenset({
    "context_length_exceeded", "insufficient_quota", "invalid_api_key",
    "authentication_error", "permission_denied", "rate_limit_exceeded",
    "model_not_found", "billing_hard_limit_reached",
})
_ERROR_STATUSES = {
    "overloaded_error": 529, "server_error": 500, "internal_server_error": 500,
    "api_error": 500, "internal": 500, "unavailable": 503, "service_unavailable": 503,
    "rate_limit_error": 429, "rate_limit_exceeded": 429, "resource_exhausted": 429,
    "deadline_exceeded": 504, "invalid_request_error": 400, "invalid_argument": 400,
    "authentication_error": 401, "permission_error": 403, "not_found_error": 404,
}


def provider_error_status(payload: Mapping[str, Any]) -> int | None:
    """Read typed provider status without turning every HTTP-200 error into 400."""
    detail = payload.get("error")
    for record in (detail, payload):
        if not isinstance(record, Mapping):
            continue
        for key in ("status_code", "status", "code", "type"):
            value = record.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and 400 <= value <= 599:
                return value
            if isinstance(value, str):
                token = value.strip().casefold()
                if len(token) == 3 and token.isascii() and token.isdecimal() and 400 <= int(token) <= 599:
                    return int(token)
                if token in _ERROR_STATUSES:
                    return _ERROR_STATUSES[token]
                if token in _UNSUPPORTED_CODES:
                    return 400
    return None


def split_leading_think(text: str) -> tuple[str, str]:
    """Separate complete leading think blocks using the engine splitter rule.

    Inline tags are ordinary answer text. An incomplete block is left intact;
    this completed-response helper neither judges nor invents an answer.
    """
    remaining, prefix, thoughts = text, "", []
    while True:
        stripped = remaining.lstrip()
        if not stripped.startswith("<think>"):
            break
        end = stripped.find("</think>", len("<think>"))
        if end < 0:
            break
        if not thoughts:
            prefix = remaining[:len(remaining) - len(stripped)]
        thoughts.append(stripped[len("<think>"):end])
        remaining = stripped[end + len("</think>"):].lstrip()
    return (prefix + remaining, "".join(thoughts)) if thoughts else (text, "")


def merge_tool_name_fragment(current: str, fragment: str) -> str:
    """Reuse rubik_engine.hb.chat_wire.ToolDeltas.normalize's name rule."""
    if not current or fragment == current:
        return fragment or current
    if fragment.startswith(current):
        return fragment
    return current + fragment


def _parameter(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    # Structured APIs sometimes report a path into response_format. Root-level
    # ownership and schema protection still apply when deciding a retry.
    value = value.strip().strip("'\"")
    if value.startswith("body."):
        value = value[5:]
    if re.fullmatch(rf"{_FIELD}(?:\.{_FIELD})*", value):
        return value.split(".", 1)[0]
    return None


def parse_parameter_error(status_code: int | None, body: Any = None, message: str = "") -> ParameterError | None:
    """Recognize explicit rejected fields, never generic failed requests.

    A transport may classify a typed HTTP-200 error envelope as status 400
    before calling this function. Ordinary HTTP-200 model text is not input.
    """
    if status_code not in (400, 422):
        return None
    error = body.get("error", body) if isinstance(body, Mapping) else body
    record = error if isinstance(error, Mapping) else {}
    code = str(record.get("code") or record.get("type") or "").casefold()
    if code in _NON_COMPAT_CODES:
        return None
    texts = [message] if isinstance(message, str) and message else []
    for value in (record.get("message"), error if isinstance(error, str) else None,
                  body if isinstance(body, str) else None):
        if isinstance(value, str) and value and value not in texts:
            texts.append(value)
    text = "\n".join(texts)
    if code not in _UNSUPPORTED_CODES and re.search(
        r"maximum context length|context (?:length|window).*(?:exceed|limit)|"
        r"insufficient.quota|invalid.api.key|authentication (?:error|fail)|"
        r"rate.limit|billing.hard.limit", text, re.I,
    ):
        return None
    named: set[str] = set()
    if code in _UNSUPPORTED_CODES:
        value = _parameter(record.get("param") or record.get("parameter"))
        if value:
            named.add(value)
    # A LiteLLM support-table error names an exact list. Do not scan its help
    # links or surrounding model names for incidental parameter mentions.
    for match in re.finditer(
        r"(?:does not support parameters|unsupported parameters)\s*:\s*(\[[^\]\r\n]*\])", text, re.I,
    ):
        named.update(re.findall(rf"['\"]({_FIELD})['\"]", match.group(1)))
    for pattern_index, pattern in enumerate((
        rf"(?:unsupported|unrecognized|unknown|unexpected)\s+(?:parameter|argument|field)(?:\s+name)?\s*:?\s*['\"]({_FIELD})['\"]",
        rf"['\"]({_FIELD})['\"]\s+(?:parameter\s+)?(?:is not supported|is unsupported|does not support)",
        rf"\b({_FIELD})\s+(?:parameter|argument|field)\s+(?:is not supported|is unsupported|does not support)",
    )):
        for match in re.finditer(pattern, text, re.I):
            if pattern_index == 1 and re.search(
                r"(?:=|:|\bvalues?|\b(?:being )?set to)\s*$", text[:match.start()], re.I,
            ):
                # In `tool_choice = "required" is not supported`, the quoted
                # identifier is a rejected value, not the parameter's name.
                continue
            named.add(match.group(1))
    # Preserve the established forced-tool-choice rejection wording. The
    # sentence must explicitly reject/support-limit that parameter.
    if any(re.search(pattern, text, re.I) for pattern in (
        r"\btool_choice\b[^\r\n.!?]{0,150}\b(?:not support(?:ed)?|unsupported|does not support|only supports?)\b",
        r"\b(?:unsupported|(?:does )?not support(?:ed)?)\b[^\r\n.!?]{0,90}\btool_choice\b",
    )):
        named.add("tool_choice")
    if not named:
        return None
    replacements: dict[str, str] = {}
    for source in named.intersection(_CAPS):
        target = next(iter(_CAPS - {source}))
        if re.search(rf"\b(?:use|using)\s+['\"]?{target}['\"]?\b", text, re.I):
            replacements[source] = target
    return ParameterError(tuple(sorted(named)), text, code, replacements)


def decide_parameter_retry(
    payload: Mapping[str, Any], error: ParameterError | None, *,
    program_fields: frozenset[str], retried: bool = False,
) -> CompatDecision | None:
    """Return at most one safe mutation of explicitly program-owned fields.

    An output token cap can only change its spelling with the same value. An
    actual JSON schema, model input, tools, or streaming mode stays protected.
    """
    if retried or error is None:
        return None
    changes = set(error.parameters).intersection(program_fields).intersection(payload)
    changes.difference_update(_PROTECTED)
    if payload.get("response_format") != {"type": "json_object"}:
        changes.discard("response_format")
    result = dict(payload)
    removed: list[str] = []
    replaced: dict[str, str] = {}
    for key in sorted(changes):
        if key in _CAPS:
            target = error.replacements.get(key)
            if target not in _CAPS - {key} or target in result:
                continue
            result[target] = result.pop(key)
            replaced[key] = target
        else:
            result.pop(key)
            removed.append(key)
    if not removed and not replaced:
        return None
    return CompatDecision(result, tuple(removed), replaced)


def order_embedding_rows(rows: Any) -> list[dict[str, Any]]:
    """Preserve unindexed rows or require a complete, unique index set."""
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
        raise ValueError("向量服务的 data 必须是列表")
    values: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("向量服务的 data 条目必须是对象")
        values.append(dict(row))
    if not any("index" in row for row in values):
        return values
    indices = []
    for row in values:
        index = row.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("向量服务返回的 index 必须每条都是整数，不能缺失")
        indices.append(index)
    if len(set(indices)) != len(indices):
        raise ValueError("向量服务返回了重复的 index，无法对应输入文本")
    if set(indices) != set(range(len(values))):
        raise ValueError("向量服务返回的 index 未完整覆盖输入范围")
    return sorted(values, key=lambda row: row["index"])


def normalize_embedding_data(
    data: Any, *, expected_count: int | None = None, dimension: int | None = None,
) -> list[list[float]]:
    """Decode standard float32 base64 and reject unusable vector data."""
    if isinstance(data, Mapping):
        data = data.get("data")
    rows = order_embedding_rows(data)
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"向量服务返回数量错误：需要 {expected_count} 条，收到 {len(rows)} 条")
    if dimension is not None and (isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0):
        raise ValueError("向量维度必须是正整数")
    vectors: list[list[float]] = []
    for row in rows:
        value = row.get("embedding")
        if isinstance(value, str):
            try:
                raw = base64.b64decode(value, validate=True)
                if not raw or len(raw) % 4:
                    raise ValueError("invalid float32 byte count")
                value = struct.unpack(f"<{len(raw) // 4}f", raw)
            except (ValueError, binascii.Error, struct.error) as exc:
                raise ValueError("向量服务返回了无效的 base64 float32 向量") from exc
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)) or not value:
            raise ValueError("向量服务没有返回有效的数值向量")
        if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
            raise ValueError("向量服务返回的向量包含非数值元素")
        try:
            vector = [float(item) for item in value]
        except (ValueError, OverflowError) as exc:
            raise ValueError("向量服务返回了无法表示的数值") from exc
        if not all(math.isfinite(item) for item in vector):
            raise ValueError("向量服务返回的向量包含 NaN 或无穷大")
        if dimension is not None and len(vector) != dimension:
            raise ValueError(f"向量服务返回维度错误：需要 {dimension}，收到 {len(vector)}")
        if vectors and len(vector) != len(vectors[0]):
            raise ValueError("向量服务返回的各条向量维度不一致")
        vectors.append(vector)
    return vectors


__all__ = [
    "ParameterError", "CompatDecision", "parse_parameter_error",
    "decide_parameter_retry", "order_embedding_rows", "normalize_embedding_data",
    "provider_error_status",
    "split_leading_think",
    "merge_tool_name_fragment",
]
