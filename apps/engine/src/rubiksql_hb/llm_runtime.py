"""HeavenBase-backed chat and embedding transport for RubikSQL."""

from __future__ import annotations

import atexit
import asyncio
import contextlib
import contextvars
from collections.abc import Iterator
import random
import re
from dataclasses import dataclass
import os
import threading
from typing import Any, Literal

import heavenbase as hb
from heavenbase.utils import dumps_json, raise_mismatch
# Deliberate private import: the dmerge overwrite sentinel has no public alias in
# HeavenBase 0.1.2.2. Importing the constant (instead of hardcoding "__HB_OVERWRITE__")
# makes an upstream rename fail here at import time rather than silently reopening the
# machine-config leak the sentinel closes.
from heavenbase.utils.config.data import _OVERWRITE as _HB_OVERWRITE
# Deliberate private import (same rationale as _OVERWRITE above): per-authority client
# disposal is the exact teardown the watchdog needs and has no public alias in 0.1.2.3.
from heavenbase.llm.gateways._protocols import dispose_llm_clients
import httpx

from .sdk_compat import install_heavenbase_compatibility, llm_parameter_scope


TRANSPORT_PROTOCOL = "hb_llm_v1"

LLMRole = Literal["candidate", "judge"]

_MAX_RETRIES = 2
_RETRY_OWNER = contextvars.ContextVar("rubiksql_model_retry_owner", default=False)


@contextlib.contextmanager
def single_model_attempt() -> Iterator[None]:
    """Disable SDK retries while a publication job owns the cumulative budget.

    Yields:
        None: Newly built chat/embedding clients perform one transport attempt.

    Notes:
        This context is process/task-local and does not mutate machine settings.
        Enter before creating a model client; existing clients retain their policy.
    """
    token = _RETRY_OWNER.set(True)
    try:
        yield
    finally:
        _RETRY_OWNER.reset(token)

_JUDGE_TIMEOUT = httpx.Timeout(600.0, connect=5.0)
#: Embedding calls are small and fast, but they shipped with NO client timeout at all -
#: and on the OpenRouter branches a single black-holed socket held HeavenBase's
#: workspace lifecycle lock and froze an entire knowledge build for 63 minutes
#: (Magolor/HeavenBase#93). DashScope has been kinder, but a WAN call with no timeout
#: is a freeze waiting for its day on any provider.
_EMBED_TIMEOUT = httpx.Timeout(60.0, connect=10.0)
# Single owner of the embedding identity (embedding.py re-exports these). The model and
# the dimension are NOT knobs: they define the vector space every workspace was built in,
# and the wire request reads exactly these two values — an edit anywhere else is inert.
EMBEDDING_DIM = 1024
EMBEDDING_MODEL = "text-embedding-v3"

_ROUTES = {
    "claude": {
        "credential_env": "ANTHROPIC_API_KEY",
        "base_url": "https://api.anthropic.com",
        "backend": "anthropic",
        "gateway": "anthropic",
        "endpoint": "anthropic",
    },
    "qwen": {
        "credential_env": "DASHSCOPE_API_KEY",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "backend": "dashscope",
        "gateway": "openai",
        "endpoint": "openai",
    },
    "deepseek": {
        "credential_env": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com",
        "backend": "deepseek",
        "gateway": "openai",
        "endpoint": "openai",
    },
    "zhipu": {
        "credential_env": "ZHIPUAI_API_KEY",
        "base_url": "https://open.bigmodel.cn/api/paas/v4/",
        "backend": "openai",
        "gateway": "openai",
        "endpoint": "openai",
    },
    "dmxapi": {
        "credential_env": "DMXAPI_API_KEY",
        "base_url": "https://www.dmxapi.cn/v1",
        "backend": "openai",
        "gateway": "openai",
        "endpoint": "openai",
    },
}


@dataclass(slots=True)
class _RuntimeScope:
    """Own HeavenBase authority and route engines for one execution loop."""

    context: hb.Context
    engines: dict[tuple[str, ...], hb.LLMEngine]


_SCOPES: dict[
    tuple[int, asyncio.AbstractEventLoop | None],
    _RuntimeScope,
] = {}
_EMBEDDING_SCOPE: _RuntimeScope | None = None
_SCOPES_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class ModelTurn:
    """Store one provider-neutral assistant turn.

    Args:
        text (str): Visible assistant text without separate reasoning content.
        think (str): Provider reasoning text when exposed separately.
        tool_calls (list[dict[str, Any]]): OpenAI-shaped native tool calls.
        message (dict[str, Any]): Replay-safe assistant message.
        usage (dict[str, Any]): Normalized provider usage counters.
    """

    text: str
    think: str
    tool_calls: list[dict[str, Any]]
    message: dict[str, Any]
    usage: dict[str, Any]


def _credential(route: dict[str, str]) -> str:
    env_name = route["credential_env"]
    value = os.environ.get(env_name, "")
    if not value:
        raise RuntimeError(f"{env_name} not set in environment / .env")
    return value


def _scope_key() -> tuple[int, asyncio.AbstractEventLoop | None]:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    return threading.get_ident(), loop


def _runtime_scope() -> _RuntimeScope:
    key = _scope_key()
    with _SCOPES_LOCK:
        scope = _SCOPES.get(key)
        if scope is None:
            scope = _RuntimeScope(hb.Context.load(), {})
            _SCOPES[key] = scope
        return scope


def _embedding_runtime_scope() -> _RuntimeScope:
    global _EMBEDDING_SCOPE
    with _SCOPES_LOCK:
        if _EMBEDDING_SCOPE is None:
            _EMBEDDING_SCOPE = _RuntimeScope(hb.Context.load(), {})
        return _EMBEDDING_SCOPE


def _close_current_llm_runtime() -> None:
    """Close the HeavenBase authority owned by the current thread/event loop."""
    with _SCOPES_LOCK:
        scope = _SCOPES.pop(_scope_key(), None)
    if scope is not None:
        scope.context.close()


async def _aclose_current_llm_runtime() -> None:
    """Close the current async authority and let scheduled SDK closes finish."""
    before = set(asyncio.all_tasks())
    _close_current_llm_runtime()
    current = asyncio.current_task()
    spawned = [
        task
        for task in asyncio.all_tasks()
        if task not in before and task is not current
    ]
    if spawned:
        await asyncio.gather(*spawned, return_exceptions=True)


@atexit.register
def _close_all_llm_runtimes() -> None:
    """Best-effort cleanup for sync worker scopes not owned by an MCP loop."""
    global _EMBEDDING_SCOPE
    with _SCOPES_LOCK:
        scopes = list(_SCOPES.values())
        _SCOPES.clear()
        if _EMBEDDING_SCOPE is not None:
            scopes.append(_EMBEDDING_SCOPE)
            _EMBEDDING_SCOPE = None
    for scope in scopes:
        scope.context.close()


def _engine_overlay(
    route_name: str,
    model_id: str,
    gateway: str,
    backend: str,
    api_key: str,
    base_url: str,
) -> dict[str, Any]:
    """Build the full-authority engine config for one route.

    The overlay is dmerged OVER the machine-level ``heavenbase.llm`` subtree, and the
    engine's args chain starts from the merged root's ``default_args``/``args``. A plain
    empty dict cannot mask machine keys (dmerge keeps them), so both root channels are
    pinned with the dmerge overwrite sentinel: whatever another project wrote under
    ``~/.heavenbase`` (``top_p``, ``think``, …) must never ride into RubikSQL payloads —
    that is exactly the silent provider-payload drift the migration plan lists as a stop
    condition.

    Args:
        route_name (str): RubikSQL public route name, e.g. ``"qwen"``.
        model_id (str): Provider-side model identifier.
        gateway (str): HeavenBase gateway name.
        backend (str): HeavenBase backend name.
        api_key (str): Non-empty provider credential.
        base_url (str): Provider endpoint base URL.

    Returns:
        dict[str, Any]: Config overlay for ``hb.LLMEngine``.
    """
    provider_id = f"rubiksql-{route_name}"
    model_key = f"rubiksql-{route_name}-model"
    preset_id = f"rubiksql-{route_name}"
    # One sentinel pair per node the engine's args chain reads (root, endpoint, gateway,
    # provider, model, provider record, preset): machine drift at ANY of them — shared
    # bundled ids like gateways.openai included, and colliding definitions of our own
    # rubiksql-* ids — must not reach the wire. The only intentionally-lost packaged
    # value is gateways.anthropic.default_args.max_tokens=1024, which build_llm
    # overrides with an explicit 4096 on every claude request anyway.
    _masked = {"default_args": {_HB_OVERWRITE: True}, "args": {_HB_OVERWRITE: True}}
    return {
        "default_preset": preset_id,
        **_masked,
        "endpoints": {
            "openai": dict(_masked),
            "anthropic": dict(_masked),
        },
        "gateways": {
            gateway: dict(_masked),
        },
        "presets": {
            preset_id: {
                "provider": provider_id,
                "gateway": gateway,
                "model": model_key,
                **_masked,
            },
        },
        "models": {
            model_key: {
                "default_provider": provider_id,
                **_masked,
                "providers": {
                    provider_id: {
                        "model_id": model_id,
                        **_masked,
                    },
                },
            },
        },
        "providers": {
            provider_id: {
                "api_key": api_key,
                "base_url": base_url,
                "backend": backend,
                "gateway": gateway,
                "allow_unknown_models": True,
                "require_api_key": True,
                **_masked,
            },
        },
    }


def _project_engine(
    route_name: str,
    model_id: str,
    gateway: str,
    backend: str,
    api_key: str,
    base_url: str,
    *,
    scope: _RuntimeScope | None = None,
) -> hb.LLMEngine:
    """Build or reuse one scope-local engine without inherited model defaults."""
    scope = scope or _runtime_scope()
    key = (
        route_name,
        model_id,
        gateway,
        backend,
        api_key,
        base_url,
    )
    with _SCOPES_LOCK:
        cached = scope.engines.get(key)
        if cached is not None:
            return cached

        engine = hb.LLMEngine(
            config=_engine_overlay(
                route_name,
                model_id,
                gateway,
                backend,
                api_key,
                base_url,
            ),
            context=scope.context,
        )
        scope.engines[key] = engine
        return engine


def _project_llm(
    *,
    route_name: str,
    model_id: str,
    gateway: str,
    endpoint: str,
    backend: str,
    api_key: str,
    base_url: str,
    args: dict[str, Any],
    scope: _RuntimeScope | None = None,
) -> hb.LLM:
    """Build one request runtime on a scope-cached project engine."""
    install_heavenbase_compatibility()
    engine = _project_engine(
        route_name,
        model_id,
        gateway,
        backend,
        api_key,
        base_url,
        scope=scope,
    )
    preset_id = f"rubiksql-{route_name}"
    config_args = dict(args)
    runtime_timeout = config_args.get("timeout")
    if isinstance(runtime_timeout, httpx.Timeout):
        # OmegaConf accepts only primitive config values. Resolve the canonical
        # route first, then attach the SDK Timeout as a runtime-only spec arg.
        config_args["timeout"] = None
    llm = hb.LLM(
        preset=preset_id,
        endpoint=endpoint,
        engine=engine,
        cache=False,
        args=config_args,
    )
    if isinstance(runtime_timeout, httpx.Timeout):
        llm.spec = llm.spec.with_args({"timeout": runtime_timeout})
    return llm


def build_llm(
    provider: str,
    model: str,
    *,
    role: LLMRole,
    temperature: float | None = None,
    seed: int | None = None,
) -> hb.LLM:
    """Resolve one supported RubikSQL chat route through HeavenBase.

    Args:
        provider (str): Public RubikSQL provider name.
        model (str): Provider-native model identifier.
        role (LLMRole): Request role. Supported values:
            - `candidate`: Candidate SQL agent with a 180-second default timeout.
            - `judge`: Judge or reviewer with the former SDK default pinned to
              5-second connect and 600-second read/write/pool timeouts.
        temperature (float | None): Optional sampling temperature.
        seed (int | None): Optional provider seed.

    Returns:
        hb.LLM: Configured HeavenBase LLM with its text cache disabled.

    Raises:
        RuntimeError: The selected route credential is missing.
        ValueError: The provider, role, or model is unsupported.
    """
    provider = raise_mismatch(_ROUTES, provider, name="RubikSQL provider")
    role = raise_mismatch(("candidate", "judge"), role, name="LLM role")
    if "gemini" in model.casefold():
        raise ValueError(
            "Gemini models are not supported by the RubikSQL hb.LLM migration route"
        )
    if provider == "claude" and (temperature is not None or seed is not None):
        raise ValueError(
            "provider='claude' does not support seed/temperature; drop them or "
            "use an OpenAI-compatible provider"
        )

    route = _ROUTES[provider]
    base_url = route["base_url"]
    if provider == "claude":
        base_url = os.environ.get("ANTHROPIC_BASE_URL", base_url) or base_url
    args: dict[str, Any] = {
        "temperature": temperature,
        "seed": seed,
        "stream_chat": (
            provider == "dmxapi"
            and model.casefold().startswith("claude")
            and "thinking" in model.casefold()
        ),
        "max_retries": 0 if _RETRY_OWNER.get() else _MAX_RETRIES,
        "timeout": (
            float(os.environ.get("RUBIKSQL_LLM_TIMEOUT_SEC", "180") or "180")
            if role == "candidate"
            else _JUDGE_TIMEOUT
        ),
    }
    if provider == "claude":
        args["max_tokens"] = 4096
    elif provider == "deepseek" and role == "candidate":
        args["extra_body"] = {"thinking": {"type": "disabled"}}
    elif role == "judge" and (
        "pro" in model.casefold() or "reasoner" in model.casefold()
    ):
        # Keep the old provider-native HTTP fields. HeavenBase's semantic
        # reasoning_effort compiler would rewrite this to reasoning.enabled,
        # which is a different DeepSeek payload.
        args["extra_body"] = {
            "thinking": {"type": "enabled"},
            "reasoning_effort": "max",
        }

    llm = _project_llm(
        route_name=f"{provider}-{role}",
        model_id=model,
        gateway=route["gateway"],
        endpoint=route["endpoint"],
        backend=route["backend"],
        api_key=_credential(route),
        base_url=base_url,
        args=args,
        scope=None,
    )
    # Explicit Python temperature/seed remain caller-owned; only this builder's
    # fixed cap and reasoning defaults can take the single compatibility retry.
    llm._rubiksql_program_fields = frozenset(
        {"max_tokens"} if "max_tokens" in args else ()
    ) | frozenset(args.get("extra_body", {}))
    llm._rubiksql_parameter_sources = {key: "build_llm_default" for key in llm._rubiksql_program_fields}
    llm.compatibility_diagnostics = []
    return llm


def build_embedding_llm(base_url: str, api_key: str) -> hb.LLM:
    """Build the fixed DashScope embedding route through HeavenBase.

    Args:
        base_url (str): DashScope-compatible endpoint selected by RubikSQL.
        api_key (str): Non-empty DashScope credential.

    Returns:
        hb.LLM: Fixed `text-embedding-v3` runtime with caching disabled.

    Raises:
        RuntimeError: `api_key` is empty.
    """
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY env var not set")
    return _project_llm(
        route_name="embedding",
        model_id=EMBEDDING_MODEL,
        gateway="openai",
        endpoint="openai",
        backend="dashscope",
        api_key=api_key,
        base_url=base_url,
        args={
            "dim": EMBEDDING_DIM,
            "temperature": None,
            "seed": None,
            "stream_chat": False,
            "max_retries": 0 if _RETRY_OWNER.get() else _MAX_RETRIES,
            "timeout": _EMBED_TIMEOUT,
        },
        scope=_embedding_runtime_scope(),
    )


def _tool_call(
    value: dict[str, Any],
    *,
    fill_empty_arguments: bool,
) -> dict[str, Any]:
    function = value.get("function") if isinstance(value.get("function"), dict) else {}
    arguments = function.get("arguments", value.get("arguments", ""))
    if isinstance(arguments, (dict, list)):
        arguments = dumps_json(arguments, indent=None)
    argument_text = "" if arguments is None else str(arguments)
    if fill_empty_arguments and not argument_text:
        argument_text = "{}"
    return {
        "id": str(value.get("id") or ""),
        "type": str(value.get("type") or "function"),
        "function": {
            "name": str(function.get("name") or value.get("name") or ""),
            "arguments": argument_text,
        },
    }


def _turn(
    text: str,
    think: str,
    tool_calls: list[dict[str, Any]],
    usage: dict[str, Any],
    *,
    fill_empty_arguments: bool = False,
) -> ModelTurn:
    calls = [
        _tool_call(call, fill_empty_arguments=fill_empty_arguments)
        for call in tool_calls
    ]
    message: dict[str, Any] = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = calls
    return ModelTurn(
        text=text,
        think=think,
        tool_calls=calls,
        message=message,
        usage=dict(usage),
    )


def merge_usage(current: dict[str, Any], delta: dict[str, Any]) -> None:
    """Fold one turn's usage counters into a running total, in place.

    Numeric counters add up; non-numeric metadata (model names, cache flags)
    keeps its first observed value. Callers accumulate across the turns of one
    agent run so the total is directly comparable across providers.

    Args:
        current (dict[str, Any]): Running totals, mutated in place.
        delta (dict[str, Any]): One turn's normalized usage counters.
    """
    for key, value in delta.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            current[key] = current.get(key, 0) + value
        elif key not in current:
            current[key] = value


async def _astream_turn(
    llm: hb.LLM,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    system: str | None,
) -> ModelTurn:
    text = ""
    think = ""
    usage: dict[str, Any] = {}
    slots: dict[int, dict[str, Any]] = {}
    remap: dict[int, int] = {}
    fields = ["text", "think", "tool_calls", "usage"]
    stream = llm.astream(
        messages,
        include=fields,
        reduce=False,
        system=system,
        tools=tools,
    )
    async for chunk in stream:
        text += str(chunk.get("text") or "")
        think += str(chunk.get("think") or "")
        merge_usage(usage, dict(chunk.get("usage") or {}))
        for position, raw_call in enumerate(chunk.get("tool_calls") or []):
            call = dict(raw_call)
            source_index = int(call.get("index", position))
            slot_index = remap.get(source_index, source_index)
            call_id = str(call.get("id") or "")
            if (
                call_id
                and slot_index in slots
                and slots[slot_index]["id"]
                and slots[slot_index]["id"] != call_id
            ):
                slot_index = max(slots, default=-1) + 1
                remap[source_index] = slot_index
            slot = slots.setdefault(
                slot_index,
                {
                    "id": "",
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                },
            )
            if call_id:
                slot["id"] = call_id
            if call.get("type"):
                slot["type"] = str(call["type"])
            function = (
                call.get("function")
                if isinstance(call.get("function"), dict)
                else {}
            )
            slot["function"]["name"] += str(function.get("name") or "")
            slot["function"]["arguments"] += str(function.get("arguments") or "")
    return _turn(
        text,
        think,
        [slots[index] for index in sorted(slots)],
        usage,
        fill_empty_arguments=True,
    )


#: Wall-clock deadline for ONE chat turn. The transport's own timeouts cannot be
#: trusted - run 9's sweep froze for 41 minutes in a zombie socket the configured
#: timeouts never fired on (the same tunnel pathology the embedding watchdog was
#: built for), and the per-question inner cancel could not unwind it either. The
#: judge gate queues OUTSIDE this call, so no legitimate rate-limit wait is under
#: this clock. 630s, not 300: the judge transport is configured with a 600s read
#: timeout (_JUDGE_TIMEOUT) and a deadline below it turns that configuration into
#: dead code while guillotining legal long-thinking turns (audited 08-27 - run 10
#: cut three whole candidate rounds on the historically slowest questions). 630
#: still sits far under the per-question guillotine, so one dead socket costs a
#: retry instead of the question.
_CHAT_DEADLINE_S = float(os.environ.get("RUBIKSQL_CHAT_DEADLINE_SEC", "630") or "630")

#: Extra in-turn attempts when the provider answers 429 - the tier refills within a
#: minute, so a rate limit is latency, not failure (see achat_turn's retry loop).
_RATE_LIMIT_RETRIES = int(os.environ.get("RUBIKSQL_RATELIMIT_RETRIES", "3") or "3")


#: Hook vote.py installs so judge turns are charged against the lane's sliding
#: window PER REQUEST (the 08-27 audit: a session admission hid its 1-3 actual
#: requests plus every 429 retry from the pacer). None means no pacing.
_JUDGE_TURN_PACER = None


def _is_judge_llm(llm: "hb.LLM") -> bool:
    """Whether this runtime is the judge lane (identified by its 600s transport)."""
    return llm.spec.args.get("timeout") is _JUDGE_TIMEOUT


def _is_rate_limited(exc: BaseException) -> bool:
    """Whether an exception is the provider's rate-limit answer, whatever the SDK wrapped it in.

    Deliberately narrower than `"429" in text`: a context-overflow message quoting
    "143429 tokens" or a JSON decode error at "column 429" must not buy 150 seconds
    of pointless backoff (audited 08-27). The status number counts only when the
    text presents it AS a status.
    """
    text = str(exc).lower()
    return ("rate limit" in text
            or re.search(r"\berror code:?\s*429\b|\bstatus(?:\s+code)?:?\s*429\b"
                         r"|\b429 too many\b", text) is not None)


async def achat_turn(
    llm: hb.LLM,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    system: str | None = None,
) -> ModelTurn:
    """Run one normalized HeavenBase chat turn without executing tools.

    The turn runs under :data:`_CHAT_DEADLINE_S` of wall clock. On expiry the
    current scope's HeavenBase authority is torn down - the wedged client dies
    with its pool, exactly like the embedding watchdog - and a plain
    ``TimeoutError`` reaches the caller's existing retry ladder, which rebuilds
    a fresh runtime on the next attempt.

    Args:
        llm (hb.LLM): Runtime produced by `build_llm`.
        messages (list[dict[str, Any]]): Conversation history.
        tools (list[dict[str, Any]] | None): Non-executable provider tool schemas.
        system (str | None): Optional Anthropic system prompt.

    Returns:
        ModelTurn: Replay-safe assistant text, reasoning, tools, and usage.
    """
    # Tool replies keep their byte envelope. Non-tool inputs retain their
    # baseline inline text until the existing model-context policy needs paging.
    from .nl2sql import _bound_legacy_messages, _inline_model_input, _MODEL_RESULT_PAGES

    context_window_tokens = getattr(llm.spec, "context_window_tokens", None)
    messages = _bound_legacy_messages(messages, context_window_tokens=context_window_tokens)
    if system is not None:
        system = _inline_model_input("assembled_system_context", system, context_window_tokens=context_window_tokens)
    pages = _MODEL_RESULT_PAGES.get()
    if tools and (pages is None or not pages._allowed):
        # The baseline first request has no reader until an actual saved input
        # or tool result exists. The loop may retain its local dispatch schema.
        tools = [tool for tool in tools
                 if (tool.get("function") or tool).get("name") != "read_tool_result"]

    async def _one_turn_impl() -> ModelTurn:
        if bool(llm.spec.args.get("stream_chat")):
            return await _astream_turn(
                llm,
                messages,
                tools=tools,
                system=system,
            )
        fields = ["text", "think", "tool_calls", "usage"]
        response = await llm.achat(
            messages,
            include=fields,
            reduce=False,
            system=system,
            tools=tools,
        )
        return _turn(
            str(response.get("text") or ""),
            str(response.get("think") or ""),
            list(response.get("tool_calls") or []),
            dict(response.get("usage") or {}),
        )

    async def _one_turn() -> ModelTurn:
        with llm_parameter_scope(llm):
            return await _one_turn_impl()

    rate_limited = 0
    while True:
        pacer = _JUDGE_TURN_PACER
        if pacer is not None and _is_judge_llm(llm):
            # Every judge REQUEST pays the lane window - first sends and 429 retries
            # alike - on an executor thread so the shared loop keeps serving.
            await asyncio.get_running_loop().run_in_executor(None, pacer)
        try:
            return await asyncio.wait_for(_one_turn(), _CHAT_DEADLINE_S)
        except asyncio.TimeoutError:
            # Targeted teardown (08-27 audit): dispose only THIS scope's cached SDK
            # clients - the wedged socket dies with its pool - while the Context
            # (workspaces, MCP session, engines) stays alive. The old whole-scope
            # close made one zombie socket cost every sibling on the shared loop its
            # entire runtime; now it costs them at most a lazy transport rebuild.
            with _SCOPES_LOCK:
                scope = _SCOPES.get(_scope_key())
            if scope is not None:
                with contextlib.suppress(Exception):
                    dispose_llm_clients(scope.context)
            raise TimeoutError(
                f"chat turn exceeded {_CHAT_DEADLINE_S:.0f}s wall clock; the scope's "
                "transport clients were disposed so the retry starts on fresh sockets"
            ) from None
        except Exception as exc:  # noqa: BLE001 - only the rate-limit shape is retried
            # A 429 that survives the SDK's own retries used to kill the whole
            # question attempt (run 10: 29 three-strike failures across both slots,
            # every one a provider rate limit) - yet the tier refills within a
            # minute, so it is latency, not failure. Waiting out the bucket here
            # costs at most ~2.5 minutes against the question's 30-minute budget;
            # every other exception shape propagates untouched.
            if _is_rate_limited(exc) and rate_limited < _RATE_LIMIT_RETRIES:
                rate_limited += 1
                # Jittered: deterministic 25/50/75 made every co-throttled session
                # wake in lockstep and re-drain the bucket together (audited 08-27).
                await asyncio.sleep(min(25.0 * rate_limited, 75.0)
                                    * random.uniform(0.75, 1.25))
                continue
            raise


__all__ = [
    "EMBEDDING_DIM",
    "EMBEDDING_MODEL",
    "LLMRole",
    "ModelTurn",
    "TRANSPORT_PROTOCOL",
    "achat_turn",
    "build_embedding_llm",
    "build_llm",
    "merge_usage",
]
