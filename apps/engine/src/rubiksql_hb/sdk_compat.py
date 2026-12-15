"""Project-owned adapters around SDK resources, including HeavenBase clients.

The adapter retains SDK timeouts, normal retries, response objects and stream
ownership. Only one explicit program-parameter correction may resend a call;
once a stream has yielded a chunk it cannot restart. Vendor files stay intact.
"""
from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
import importlib
import json
import logging
import threading
from collections.abc import Mapping
from typing import Any

from .openai_compat import decide_parameter_retry, normalize_embedding_data, parse_parameter_error, provider_error_status, split_leading_think, merge_tool_name_fragment


_PROGRAM_FIELDS: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar("rubiksql_sdk_program_fields", default=frozenset())
_DIAGNOSTICS: contextvars.ContextVar[list[dict[str, Any]] | None] = contextvars.ContextVar("rubiksql_sdk_compat_diagnostics", default=None)
_SOURCES: contextvars.ContextVar[Mapping[str, str]] = contextvars.ContextVar("rubiksql_sdk_parameter_sources", default={})
_INSTALL_LOCK = threading.RLock()
_LOGGER = logging.getLogger(__name__)


@contextlib.contextmanager
def program_parameter_scope(fields: Any = (), *, diagnostics: list[dict[str, Any]] | None = None,
                            sources: Mapping[str, str] | None = None):
    """Supply proven program defaults for this call, never infer from names."""
    token = _PROGRAM_FIELDS.set(frozenset(fields))
    diagnostics_token = _DIAGNOSTICS.set(diagnostics)
    sources_token = _SOURCES.set(sources or {key: "program_default" for key in fields})
    try:
        yield
    finally:
        _PROGRAM_FIELDS.reset(token)
        _DIAGNOSTICS.reset(diagnostics_token)
        _SOURCES.reset(sources_token)


@contextlib.contextmanager
def llm_parameter_scope(llm: Any):
    with program_parameter_scope(getattr(llm, "_rubiksql_program_fields", ()),
                                 diagnostics=getattr(llm, "compatibility_diagnostics", None),
                                 sources=getattr(llm, "_rubiksql_parameter_sources", None)):
        yield


def _data(value: Any) -> Any:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "model_dump"):
        # Pydantic may fill an absent provider index with None. Missing keys
        # must remain absent so the all-unindexed positional contract survives.
        return value.model_dump(exclude_unset=True)
    if hasattr(value, "__dict__"):
        return dict(vars(value))
    return value


class ProviderResponseError(ValueError):
    """An explicit provider error returned under a successful HTTP status."""

    def __init__(self, body: Mapping[str, Any]):
        error = body.get("error")
        message = error.get("message") if isinstance(error, Mapping) else error
        self.body = dict(body)
        self.status_code = provider_error_status(body)
        status = f"（status {self.status_code}）" if self.status_code is not None else ""
        super().__init__(f"模型服务返回错误{status}：{message or '没有有效的服务响应'}")


def _check_error(value: Any) -> Any:
    data = _data(value)
    if isinstance(data, Mapping) and isinstance(data.get("error"), (Mapping, str)) and data["error"]:
        raise ProviderResponseError(data)
    return value


def _retry_kwargs(kwargs: Mapping[str, Any], error: BaseException, fields: frozenset[str], retried: bool,
                  diagnostics: list[dict[str, Any]] | None = None,
                  sources: Mapping[str, str] | None = None,
                  sdk_implicit_encoding: bool = False) -> dict[str, Any] | None:
    body = getattr(error, "body", None)
    if body is None:
        response = getattr(error, "response", None)
        if response is not None:
            with contextlib.suppress(ValueError, TypeError):
                body = response.json()
    status = getattr(error, "status_code", None)
    if status is None and isinstance(body, Mapping):
        # The SDK can turn a typed SSE error into APIError without retaining
        # HTTP status. This is an error body, never assistant content.
        status = provider_error_status(body)
    parsed = parse_parameter_error(status, body, str(error))
    if parsed is not None:
        # Keep the original exception class/status for existing retry owners.
        # Only safe field names travel to the product's error projection.
        with contextlib.suppress(AttributeError, TypeError):
            error.rejected_parameter_keys = parsed.parameters
            error.admin_parameter_keys = tuple(key for key in parsed.parameters if key not in fields)
    extra = kwargs.get("extra_body")
    wire = {key: value for key, value in kwargs.items() if key != "extra_body"}
    if isinstance(extra, Mapping):
        wire.update(extra)
    if sdk_implicit_encoding:
        wire.setdefault("encoding_format", "base64")
    decision = decide_parameter_retry(wire, parsed, program_fields=fields, retried=retried)
    if decision is None:
        return None
    event = {"event": "model_parameter_compatibility", "attempt": 2, "retry_of_attempt": 1,
             "removed": list(decision.removed), "replaced": dict(decision.replaced),
             "sources": {key: (sources or {}).get(key, "program_default")
                         for key in (*decision.removed, *decision.replaced)}}
    _LOGGER.warning("model_parameter_compatibility %s", json.dumps(event, ensure_ascii=False, sort_keys=True))
    if diagnostics is not None:
        diagnostics.append(event)
    result = dict(kwargs)
    changed_extra = dict(extra) if isinstance(extra, Mapping) else None
    for key in (*decision.removed, *decision.replaced):
        if key == "encoding_format" and sdk_implicit_encoding and key not in result and (changed_extra is None or key not in changed_extra):
            # SDK Embeddings.create inserts base64 after an omitted argument.
            # Its maintained extra_body merge removes Omit values *after* that
            # insertion, so this suppresses only its rejected default on retry.
            from openai._types import omit

            if changed_extra is None:
                changed_extra = {}
            changed_extra[key] = omit
            continue
        if changed_extra is not None and key in changed_extra:
            value = changed_extra.pop(key)
            if key in decision.replaced:
                changed_extra[decision.replaced[key]] = value
        else:
            value = result.pop(key)
            if key in decision.replaced:
                result[decision.replaced[key]] = value
    if changed_extra is not None:
        result["extra_body"] = changed_extra
    return result


def _updated(value: Any, changes: Mapping[str, Any]) -> Any:
    if isinstance(value, Mapping):
        return {**value, **changes}
    if hasattr(value, "model_copy"):
        return value.model_copy(update=dict(changes))
    result = copy.copy(value)
    for key, item in changes.items():
        setattr(result, key, item)
    return result


def _chat_response(value: Any) -> Any:
    """Normalize complete message content while retaining SDK object shapes."""
    _check_error(value)
    choices = value.get("choices") if isinstance(value, Mapping) else getattr(value, "choices", None)
    if not isinstance(choices, (list, tuple)):
        return value
    updated_choices, changed = [], False
    for choice in choices:
        message = choice.get("message") if isinstance(choice, Mapping) else getattr(choice, "message", None)
        fields = _data(message)
        if isinstance(fields, Mapping) and isinstance(fields.get("content"), str):
            content, think = split_leading_think(fields["content"])
            if content != fields["content"]:
                prior = next((fields[key] for key in ("reasoning_content", "reasoning", "thinking", "reasoning_text")
                              if isinstance(fields.get(key), str) and fields[key]), "")
                reasoning = prior + ("\n" if prior and think else "") + think
                message = _updated(message, {"content": content, "reasoning_content": reasoning})
                choice = _updated(choice, {"message": message})
                changed = True
        updated_choices.append(choice)
    return _updated(value, {"choices": updated_choices}) if changed else value


def _embedding_response(value: Any, kwargs: Mapping[str, Any], *, check_dimension: bool = True) -> Any:
    _check_error(value)
    data = _data(value)
    if not isinstance(data, Mapping):
        raise ValueError("向量服务没有返回有效的响应对象")
    rows = data.get("data")
    if isinstance(rows, (list, tuple)):
        rows = [_data(row) for row in rows]
    inputs = kwargs.get("input")
    count = 1 if isinstance(inputs, str) else len(inputs) if isinstance(inputs, (list, tuple)) else None
    if isinstance(inputs, (list, tuple)) and inputs and all(isinstance(item, int) for item in inputs):
        count = 1  # OpenAI also supports one token-id sequence.
    vectors = normalize_embedding_data(rows, expected_count=count,
                                       dimension=kwargs.get("dimensions") if check_dimension else None)
    original_rows = value.get("data") if isinstance(value, Mapping) else getattr(value, "data", None)
    order = list(range(len(rows)))
    if any("index" in row for row in rows):
        order.sort(key=lambda index: rows[index]["index"])
    updated_rows = [_updated(original_rows[index], {"embedding": vector, "index": position})
                    for position, (index, vector) in enumerate(zip(order, vectors))]
    return _updated(value, {"data": updated_rows})


def _whole_completion_chunks(value: Any):
    """Allow an endpoint's complete JSON response to satisfy a stream call."""
    value = _chat_response(value)
    if not isinstance(value, Mapping) or not isinstance(value.get("choices"), list):
        raise ValueError("模型服务的流式响应没有返回兼容的 choices")
    choices = []
    for position, choice in enumerate(value["choices"]):
        if not isinstance(choice, Mapping):
            raise ValueError("模型服务的 choices 条目不是对象")
        delta = choice.get("delta", choice.get("message", {}))
        choices.append({**choice, "index": choice.get("index", position), "delta": delta})
    yield {**value, "object": "chat.completion.chunk", "choices": choices}


class _SyncStream:
    def __init__(self, stream: Any, original: Any, kwargs: dict[str, Any], fields: frozenset[str], retried: bool):
        self._stream, self._original, self._kwargs = stream, original, kwargs
        self._fields, self._retried = fields, retried
        self._diagnostics, self._sources = _DIAGNOSTICS.get(), _SOURCES.get()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def __enter__(self):
        self._stream.__enter__()
        return self

    def __exit__(self, *args: Any):
        return self._stream.__exit__(*args)

    def close(self):
        return self._stream.close()

    def __iter__(self):
        try:
            yield from self._iterate()
        finally:
            self.close()

    def _iterate(self):
        emitted = False
        while True:
            try:
                response = getattr(self._stream, "response", None)
                mime = str(getattr(response, "headers", {}).get("content-type", "")).lower()
                if "json" in mime:
                    response.read()
                    items = _whole_completion_chunks(response.json())
                else:
                    items = iter(self._stream)
                for item in items:
                    _check_error(item)
                    emitted = True
                    yield item
                return
            except Exception as error:
                corrected = None if emitted else _retry_kwargs(self._kwargs, error, self._fields, self._retried,
                                                               self._diagnostics, self._sources)
                if corrected is None:
                    raise
                self.close()
                self._retried = True
                self._kwargs = corrected
                self._stream = self._original(**corrected)


class _AsyncStream:
    def __init__(self, stream: Any, original: Any, kwargs: dict[str, Any], fields: frozenset[str], retried: bool):
        self._stream, self._original, self._kwargs = stream, original, kwargs
        self._fields, self._retried = fields, retried
        self._diagnostics, self._sources = _DIAGNOSTICS.get(), _SOURCES.get()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    async def __aenter__(self):
        await self._stream.__aenter__()
        return self

    async def __aexit__(self, *args: Any):
        return await self._stream.__aexit__(*args)

    async def close(self):
        return await self._stream.close()

    async def __aiter__(self):
        try:
            async for item in self._iterate():
                yield item
        finally:
            await self.close()

    async def _iterate(self):
        emitted = False
        while True:
            try:
                response = getattr(self._stream, "response", None)
                mime = str(getattr(response, "headers", {}).get("content-type", "")).lower()
                if "json" in mime:
                    await response.aread()
                    for item in _whole_completion_chunks(response.json()):
                        emitted = True
                        yield item
                else:
                    async for item in self._stream:
                        _check_error(item)
                        emitted = True
                        yield item
                return
            except Exception as error:
                corrected = None if emitted else _retry_kwargs(self._kwargs, error, self._fields, self._retried,
                                                               self._diagnostics, self._sources)
                if corrected is None:
                    raise
                await self.close()
                self._retried = True
                self._kwargs = corrected
                self._stream = await self._original(**corrected)


def _guard_embedding_post_parser(resource: Any, *, async_mode: bool) -> None:
    """Keep explicit HTTP-200 errors ahead of the SDK's vector parser.

    Embeddings.create passes a post_parser through this resource's _post.
    Successful parsed objects still go to that original parser exactly once.
    """
    original = getattr(resource, "_post", None)
    if not callable(original) or getattr(original, "_rubiksql_embedding_error_guard", False):
        return

    def guarded_options(kwargs: Mapping[str, Any]) -> dict[str, Any]:
        options = kwargs.get("options")
        parser = options.get("post_parser") if isinstance(options, Mapping) else None
        if not callable(parser):
            return dict(kwargs)

        @functools.wraps(parser)
        def checked(parsed: Any) -> Any:
            return parser(_check_error(parsed))

        return {**kwargs, "options": {**options, "post_parser": checked}}

    if async_mode:
        @functools.wraps(original)
        async def post(*args: Any, **kwargs: Any):
            return await original(*args, **guarded_options(kwargs))
    else:
        @functools.wraps(original)
        def post(*args: Any, **kwargs: Any):
            return original(*args, **guarded_options(kwargs))
    post._rubiksql_embedding_error_guard = True
    resource._post = post


def wrap_openai_client(client: Any, *, async_mode: bool = False, check_embedding_dimension: bool = True) -> Any:
    """Adapt an SDK client in place, retaining close/context-manager behavior."""
    resources = []
    chat = getattr(client, "chat", None)
    if chat is not None and getattr(chat, "completions", None) is not None:
        resources.append((chat.completions, False))
    if getattr(client, "embeddings", None) is not None:
        resources.append((client.embeddings, True))
    for resource, embedding in resources:
        if embedding:
            _guard_embedding_post_parser(resource, async_mode=async_mode)
        original = resource.create
        if getattr(original, "_rubiksql_sdk_compat", False):
            continue
        if async_mode:
            @functools.wraps(original)
            async def create(*args: Any, __original=original, __embedding=embedding,
                             __check_dimension=check_embedding_dimension, **kwargs: Any):
                fields, retried = _PROGRAM_FIELDS.get(), False
                diagnostics, sources = _DIAGNOSTICS.get(), _SOURCES.get()
                extra = kwargs.get("extra_body")
                implicit_encoding = __embedding and "encoding_format" not in kwargs and not (isinstance(extra, Mapping) and "encoding_format" in extra)
                if implicit_encoding:
                    fields = fields | {"encoding_format"}
                    sources = {**sources, "encoding_format": "sdk_default"}
                while True:
                    try:
                        value = await __original(*args, **kwargs)
                        if kwargs.get("stream"):
                            return _AsyncStream(value, __original, kwargs, fields, retried)
                        return _embedding_response(value, kwargs, check_dimension=__check_dimension) if __embedding else _chat_response(value)
                    except Exception as error:
                        corrected = _retry_kwargs(kwargs, error, fields, retried, diagnostics, sources, implicit_encoding)
                        if corrected is None:
                            raise
                        kwargs, retried = corrected, True
        else:
            @functools.wraps(original)
            def create(*args: Any, __original=original, __embedding=embedding,
                       __check_dimension=check_embedding_dimension, **kwargs: Any):
                fields, retried = _PROGRAM_FIELDS.get(), False
                diagnostics, sources = _DIAGNOSTICS.get(), _SOURCES.get()
                extra = kwargs.get("extra_body")
                implicit_encoding = __embedding and "encoding_format" not in kwargs and not (isinstance(extra, Mapping) and "encoding_format" in extra)
                if implicit_encoding:
                    fields = fields | {"encoding_format"}
                    sources = {**sources, "encoding_format": "sdk_default"}
                while True:
                    try:
                        value = __original(*args, **kwargs)
                        if kwargs.get("stream"):
                            return _SyncStream(value, __original, kwargs, fields, retried)
                        return _embedding_response(value, kwargs, check_dimension=__check_dimension) if __embedding else _chat_response(value)
                    except Exception as error:
                        corrected = _retry_kwargs(kwargs, error, fields, retried, diagnostics, sources, implicit_encoding)
                        if corrected is None:
                            raise
                        kwargs, retried = corrected, True
        create._rubiksql_sdk_compat = True
        resource.create = create
    return client


def install_heavenbase_compatibility() -> None:
    """Wrap project-process HB SDK factories; do not replace vendor gateways."""
    with _INSTALL_LOCK:
        protocols = importlib.import_module("heavenbase.llm.gateways._protocols")
        modules = [protocols]
        for gateway in ("openai", "bifrost", "portkey"):
            modules.append(importlib.import_module(f"heavenbase.llm.gateways.{gateway}.runtime"))
        for name, async_mode in (("_openai_client", False), ("_openai_async_client", True)):
            for module in modules:
                original = getattr(module, name, None)
                if original is None or getattr(original, "_rubiksql_sdk_factory", False):
                    continue
                @functools.wraps(original)
                def factory(*args: Any, __original=original, __async=async_mode, **kwargs: Any):
                    client, runtime = __original(*args, **kwargs)
                    return wrap_openai_client(client, async_mode=__async), runtime
                factory._rubiksql_sdk_factory = True
                setattr(module, name, factory)
        # SDK chunks already carry correct deltas. HB 0.1.2.3's internal
        # gatherer appends arguments but overwrites names, losing fragmented
        # names. Adapt only its OpenAI response-folding input; outward SDK/HB
        # deltas, raw metadata and transport/stream lifetimes remain unchanged.
        base = importlib.import_module("heavenbase.llm.base")
        original_gather = base.LLM._gather_responses
        if not getattr(original_gather, "_rubiksql_tool_name_compat", False):
            @functools.wraps(original_gather)
            def gather(llm: Any, prepared: Any, responses: Any, *args: Any, **kwargs: Any):
                if getattr(getattr(llm, "spec", None), "endpoint", None) != "openai":
                    return original_gather(llm, prepared, responses, *args, **kwargs)

                def adapted():
                    names: dict[int, tuple[str, str]] = {}
                    for delta in responses:
                        calls = getattr(delta, "tool_calls", None)
                        if not calls:
                            yield delta
                            continue
                        rewritten = []
                        for position, call in enumerate(calls):
                            index = call.get("index", position)
                            function = call.get("function")
                            if (isinstance(index, bool) or not isinstance(index, int) or index < 0
                                    or not isinstance(function, Mapping) or not isinstance(function.get("name"), str)
                                    or not function["name"]):
                                rewritten.append(call)
                                continue
                            prior_id, prior_name = names.get(index, ("", ""))
                            call_id = str(call.get("id") or "")
                            if call_id and prior_id and call_id != prior_id:
                                prior_name = ""
                            complete_name = merge_tool_name_fragment(prior_name, function["name"])
                            names[index] = (call_id or prior_id, complete_name)
                            rewritten.append({**call, "function": {**function, "name": complete_name}})
                        yield _updated(delta, {"tool_calls": rewritten})

                return original_gather(llm, prepared, adapted(), *args, **kwargs)

            gather._rubiksql_tool_name_compat = True
            base.LLM._gather_responses = gather


__all__ = ["ProviderResponseError", "install_heavenbase_compatibility", "wrap_openai_client",
           "program_parameter_scope", "llm_parameter_scope"]
