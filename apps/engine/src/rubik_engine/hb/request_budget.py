"""Question-scoped request budget using a pinned DeepSeek reference tokenizer.

Counts are local reference-template estimates, never provider usage. The 256,000
default is a configured limit, not a discovered model capability. Opted-in
product requests reserve and send a finite output cap; low-level callers keep
their existing policy unless they explicitly opt in. Original input is retained.
"""

from __future__ import annotations

import copy
import json
import re
from bisect import bisect_left, bisect_right
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

REFERENCE_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
REFERENCE_REVISION = "314113f8a7dadb388215396ba5fbee2c610a04d6"
DATA_DIR = Path(__file__).with_name("tokenizer_data")
DEFAULT_PRODUCT_OUTPUT_TOKENS = 8192


@dataclass(frozen=True)
class RequestBudgetPolicy:
    context_window_tokens: int = 256_000
    output_reserve_tokens: int | None = None
    # Only callers with an explicit output-cap policy inject a wire parameter.
    enforce_output_cap: bool = False

    def __post_init__(self) -> None:
        for value in (self.context_window_tokens, self.output_reserve_tokens):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                raise ValueError("模型请求预算必须是正整数")


class ContextBudgetError(Exception):
    code = "budget_counter_unavailable"

    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report

    def public_error(self) -> dict[str, Any]:
        return {"code": self.code, "message": str(self), "budget": self.report}


class ContextBudgetExceeded(ContextBudgetError):
    code = "context_budget_exceeded"

    def public_error(self) -> dict[str, Any]:
        limit = self.report["context_window_tokens"]
        return {"code": self.code,
                "message": f"这道题查到的内容太多，超过了模型一次能接收的长度（上限 {limit} token）。可以把问题拆小一些，或在模型设置里调大上限。",
                "detail": str(self), "budget": self.report}


CURRENT_BUDGET: ContextVar[RequestBudgetPolicy | None] = ContextVar("question_request_budget", default=None)


@contextmanager
def request_budget(policy: RequestBudgetPolicy):
    token = CURRENT_BUDGET.set(policy)
    try:
        yield
    finally:
        CURRENT_BUDGET.reset(token)


@lru_cache(maxsize=1)
def _reference_assets():
    # Load bundled public files directly; no network or checksum verification.
    from tokenizers import Tokenizer

    from .tokenizer_data.encoding import encode_messages

    tokenizer = Tokenizer.from_file(str(DATA_DIR / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer, encode_messages


def estimate_text_tokens(text: str, *, counter: RequestTokenCounter | None = None) -> int:
    """Count text with the bundled reference tokenizer, not provider usage."""
    try:
        tokenizer, _ = _reference_assets()
        return counter.count(tokenizer, text) if counter is not None else len(tokenizer.encode(text, add_special_tokens=False).ids)
    except Exception:
        return len(text.encode("utf-8", errors="surrogatepass"))


def _thinking_options(body: dict[str, Any]) -> tuple[str, str | int | None]:
    thinking = body.get("thinking")
    enabled = body.get("enable_thinking")
    if isinstance(thinking, dict):
        enabled = thinking.get("type") == "enabled"
    elif isinstance(thinking, bool):
        enabled = thinking
    # Unknown provider defaults stay unknown. Chat mode is only the reference
    # rendering choice; the report explicitly disclaims the provider template.
    mode = "thinking" if enabled is True else "chat"
    effort = body.get("reasoning_effort")
    supported = effort in ("low", "high", "max") if isinstance(effort, str) else (
        isinstance(effort, int) and not isinstance(effort, bool) and 1 <= effort <= 100
    )
    return mode, effort if supported else None


class _CountedText:
    """One special-token-delimited span and its reusable, exact token prefix."""

    def __init__(self, tokenizer, text):
        self.text = text
        self.encoding = tokenizer.encode(text, add_special_tokens=False)
        self.count = len(self.encoding.ids)
        self.ends = self.starts = self.token_starts = None

    def replace(self, tokenizer, text):
        # Find the unchanged character prefix in C-level string comparisons.
        low, high = 0, min(len(self.text), len(text))
        while low < high:
            mid = (low + high + 1) // 2
            if self.text[:mid] == text[:mid]:
                low = mid
            else:
                high = mid - 1
        if not low:
            return _CountedText(tokenizer, text)
        if self.starts is None:
            self.starts = [span[0] for _, span in tokenizer.pre_tokenizer.pre_tokenize_str(self.text)]
        # Retain the last pre-tokenizer piece: appending can extend a word,
        # punctuation run, whitespace or number group. BPE cannot cross the
        # earlier pre-tokenizer boundary in this bundled, unnormalised tokenizer.
        index = bisect_left(self.starts, low) - 1
        boundary = self.starts[max(0, index)] if self.starts else 0
        if self.ends is None:
            offsets = self.encoding.offsets
            self.ends = [end for _, end in offsets]
            self.token_starts = [start for start, _ in offsets]
        keep = bisect_right(self.ends, boundary)
        # Added special tokens can cover several pre-tokenizer pieces. Keep
        # their whole span on one side of the boundary as well.
        if keep < self.count and self.token_starts[keep] < boundary:
            boundary = self.token_starts[keep]
            keep = bisect_right(self.ends, boundary)
        suffix = text[boundary:]
        encoding = tokenizer.encode(suffix, add_special_tokens=False)
        updated = object.__new__(_CountedText)
        updated.text, updated.encoding = text, None
        updated.ends = self.ends[:keep] + [boundary + end for _, end in encoding.offsets]
        updated.token_starts = self.token_starts[:keep] + [boundary + start for start, _ in encoding.offsets]
        updated.count = len(updated.ends)
        updated.starts = [start for start in self.starts if start < boundary]
        updated.starts.extend(boundary + span[0] for _, span in tokenizer.pre_tokenizer.pre_tokenize_str(suffix))
        return updated


class RequestTokenCounter:
    """Invocation/client-local cache; no hashes and no shared mutable history.

    Role delimiters are added tokenizer tokens, so counts on either side are
    additive. Equal rendered prefixes reuse their counts; changed JSON tails
    reuse only complete pre-tokenizer pieces and encode the new suffix.
    """

    def __init__(self):
        from .tokenizer_data import encoding

        markers = (encoding.bos_token, encoding.eos_token, encoding.SYSTEM_SP_TOKEN,
                   encoding.USER_SP_TOKEN, encoding.ASSISTANT_SP_TOKEN, encoding.LATEST_REMINDER_SP_TOKEN)
        self._split = re.compile("(" + "|".join(re.escape(marker) for marker in markers) + ")")
        self._parts = []
        self._tokenizer = None

    def count(self, tokenizer, text):
        previous = self._parts if self._tokenizer is tokenizer else []
        parts = []
        for index, value in enumerate(self._split.split(text)):
            old = previous[index] if index < len(previous) else None
            parts.append(old if old is not None and old.text == value else
                         old.replace(tokenizer, value) if old is not None else _CountedText(tokenizer, value))
        self._parts, self._tokenizer = parts, tokenizer
        return sum(part.count for part in parts)


def count_request(body: dict[str, Any], *, counter: RequestTokenCounter | None = None) -> dict[str, Any]:
    """Render the actual wire messages/tools with the pinned reference template.

    If a provider's message shape is incompatible, count a complete JSON text
    serialization with the same tokenizer instead and label that fallback. This
    is an estimate too; the caller can fall back to a conservative byte estimate.
    """
    tokenizer, encode_messages = _reference_assets()
    mode, effort = _thinking_options(body)
    messages = copy.deepcopy(body["messages"])
    method = "reference_deepseek_template_estimate"
    try:
        # The reference renderer emits tools/response_format only on system
        # messages. Some actual wires merge system prose into a user message;
        # attaching controls to that user silently drops every tool schema.
        # Add a carrier only to this counting copy, never to the wire request.
        if (body.get("tools") or body.get("response_format")) and messages and messages[0].get("role") != "system":
            messages.insert(0, {"role": "system", "content": ""})
        if body.get("tools"):
            if not messages:
                raise ValueError("tools without messages")
            # render_message requires this carrier to have the system role.
            messages[0]["tools"] = copy.deepcopy(body["tools"])
        if body.get("response_format"):
            messages[0]["response_format"] = copy.deepcopy(body["response_format"])
        text = encode_messages(messages, thinking_mode=mode, reasoning_effort=effort, drop_thinking=False)
    except (AssertionError, KeyError, TypeError, ValueError, IndexError):
        # Include all body fields, including unfamiliar textual extensions;
        # never discard old turns to make a request fit.
        text = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
        method = "reference_deepseek_body_json_estimate"
    return {
        "input_tokens": counter.count(tokenizer, text) if counter is not None else len(tokenizer.encode(text, add_special_tokens=False).ids),
        "counting_method": method,
        "reference_thinking_mode": mode,
        "reference_reasoning_effort": effort,
        "estimate_only": True,
        "provider_template_verified": False,
        "reference_model": REFERENCE_MODEL,
        "reference_revision": REFERENCE_REVISION,
    }


def _diagnostic(report: dict[str, Any]) -> None:
    from .model_diagnostics import CURRENT

    collector = CURRENT.get()
    if collector is not None:
        collector.record["request"]["budget"] = report


def check_request_budget(spec: Any, body: dict[str, Any], *, counter: RequestTokenCounter | None = None) -> dict[str, Any] | None:
    """Check one actual ChatClient request; inactive outside a question scope."""
    policy = CURRENT_BUDGET.get()
    if policy is None:
        return None
    caps = [body.get(key) for key in ("max_tokens", "max_completion_tokens")]
    explicit = [value for value in caps if isinstance(value, int) and not isinstance(value, bool) and value > 0]
    if policy.enforce_output_cap:
        if explicit:
            reserves = explicit  # Saved administrator caps take precedence.
        else:
            cap = policy.output_reserve_tokens or DEFAULT_PRODUCT_OUTPUT_TOKENS
            body["max_tokens"] = cap
            reserves = [cap]
    else:
        reserves = explicit or [policy.output_reserve_tokens]
    known = [value for value in reserves if isinstance(value, int) and not isinstance(value, bool) and value > 0]
    reserve = max(known, default=0)
    model_limit = getattr(spec, "context_window_tokens", None)
    limit = model_limit if model_limit is not None else policy.context_window_tokens
    report = {
        "served_model": spec.model,
        "context_window_tokens": limit,
        "context_window_source": "model" if model_limit is not None else "user_policy",
        "output_reserve_tokens": reserve,
        "output_reserve_known": bool(known),
        "output_cap_enforced": policy.enforce_output_cap,
    }
    try:
        report.update(count_request(body, counter=counter))
    except Exception:
        # Include the whole wire body and per-message template overhead. Never
        # expose its contents, or the tokenizer failure, in the report.
        serialized = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
        report.update(input_tokens=len(serialized.encode("utf-8", errors="surrogatepass")),
                      counting_method="utf8_wire_bytes_estimate", estimate_only=True,
                      provider_template_verified=False)
    report["total_estimated_tokens"] = report["input_tokens"] + reserve
    _diagnostic(report)
    if report["total_estimated_tokens"] > limit:
        error = ContextBudgetExceeded(
            f"本次请求按参考分词估计需要 {report['input_tokens']} 个输入 token，加上 {reserve} 个已知输出预留，"
            f"超过当前 {limit} token 预算，未发送这份请求。",
            report,
        )
        raise error
    return report
