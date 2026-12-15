"""模型用量的归一：服务给什么、给不给，都收敛成一种形状。

用量是附带信息，不是执行前提。这里是引擎读用量的唯一入口：
- 主字段 ``prompt_tokens / completion_tokens / total_tokens``（兼容 ``input_tokens / output_tokens`` 别名），缺合计时补算；
- 附加字段 ``cached_tokens``（OpenAI ``prompt_tokens_details.cached_tokens`` / ``input_tokens_details.cached_tokens``、
  DeepSeek ``prompt_cache_hit_tokens``、Anthropic 兼容网关 ``cache_read_input_tokens``、Kimi 顶层 ``cached_tokens``）
  与 ``reasoning_tokens``（``completion_tokens_details`` / ``output_tokens_details`` 里的，或顶层 ``reasoning_tokens``），缺失为 None；
- 三个主字段全部缺失或全为 0 → None，表示「服务没有报告用量」，落库 NULL、事件里 null，前端据此不显示。
"""

from __future__ import annotations

from typing import Any

MAIN_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")
EXTRA_KEYS = ("cached_tokens", "reasoning_tokens")

Usage = dict[str, int | None]


def _int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float) and value >= 0:
        return int(value)
    return None


def _first(raw: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = _int(raw.get(key))
        if value is not None:
            return value
    return None


def _nested(raw: dict[str, Any], group: str, key: str) -> int | None:
    details = raw.get(group)
    return _int(details.get(key)) if isinstance(details, dict) else None


def normalize_usage(raw: Any) -> Usage | None:
    """把端点返回的 usage 归一；没有可用数字时返回 None。"""
    if not isinstance(raw, dict):
        return None
    prompt = _first(raw, "prompt_tokens", "input_tokens")
    completion = _first(raw, "completion_tokens", "output_tokens")
    total = _int(raw.get("total_tokens"))
    if total is None and (prompt is not None or completion is not None):
        total = (prompt or 0) + (completion or 0)
    if not (prompt or completion or total):
        return None
    cached = next((v for v in (_nested(raw, "prompt_tokens_details", "cached_tokens"), _nested(raw, "input_tokens_details", "cached_tokens"),
                               _first(raw, "prompt_cache_hit_tokens", "cache_read_input_tokens", "cached_tokens")) if v is not None), None)
    reasoning = next((v for v in (_nested(raw, "completion_tokens_details", "reasoning_tokens"), _nested(raw, "output_tokens_details", "reasoning_tokens"),
                                  _int(raw.get("reasoning_tokens"))) if v is not None), None)
    return {"prompt_tokens": prompt or 0, "completion_tokens": completion or 0, "total_tokens": total or 0, "cached_tokens": cached, "reasoning_tokens": reasoning}


def add_usage(total: Usage | None, part: Usage | None) -> Usage | None:
    """累加两份归一后的用量；附加字段只在两边都有值时相加，否则保留有值的一边。"""
    if part is None:
        return dict(total) if total is not None else None
    if total is None:
        return dict(part)
    out: Usage = {key: int(total.get(key) or 0) + int(part.get(key) or 0) for key in MAIN_KEYS}
    for key in EXTRA_KEYS:
        a, b = total.get(key), part.get(key)
        out[key] = a + b if a is not None and b is not None else (a if a is not None else b)
    return out
