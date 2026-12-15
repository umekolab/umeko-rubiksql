"""对话模型的线上请求：直接发 HTTP，不经 HB / OpenAI SDK；调用格式靠实测选出并记住。

不走 SDK 的原因（与检索模型同一类问题，见 ``embedding_wire``）：
- 可选字段被客户网关拒绝时状态码不可信：``stream_options`` 被报成 500「异常: null」，按 400 / 422 回退救不了；
- 流式请求被回成普通 JSON（网关不支持流式、或外面再包一层 ``{code, msg, data}``）时，SDK 静默得到空流，
  HTTP 200 里带错误体也一样——问答只会看到「模型没有调用工具」，真实原因丢了；
- 响应的边角各家不同：工具名每片重复、参数按累计值或 JSON 对象给、思考写在 ``<think>`` 标签里、
  没配工具解析器的 vLLM 把工具调用写成正文里的 ``<tool_call>``。

一种调用格式（``ChatWire``）决定四件事：流式与否、流式时带不带 ``stream_options``、``system`` 用原生角色还是并进首条用户消息、
工具用原生 ``tools`` 还是写进提示词（Qwen / Hermes 的 ``<tool_call>`` 约定）。测试连接时按偏好先试标准格式，
不行再把其余格式并行各试一次；选中的格式存进 ``chat_models.wire_json``，运行期照着发。
响应侧的规整（标签拆分、工具分片规整、宽松解析）与格式无关，所有格式都做。
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Iterable
from contextlib import aclosing
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit
from urllib.request import proxy_bypass_environment  # type: ignore[attr-defined]  # 存在但 typeshed 未声明

from ..utils.timing import Stopwatch
from .embedding_wire import error_text
from .model_diagnostics import CURRENT
from .compatibility import parameter_sources, parameter_retry, retry_body
from rubiksql_hb.openai_compat import provider_error_status

# Per-call state, never shared across concurrent uses of a cached transport.
_RESPONSE_STARTED: ContextVar[list[bool] | None] = ContextVar("chat_response_started", default=None)
_PARAMETER_ATTEMPT: ContextVar[dict | None] = ContextVar("chat_parameter_attempt", default=None)


def _mark_response_started() -> None:
    state = _RESPONSE_STARTED.get()
    if state is not None:
        state[0] = True


def rejected_engine_parameters(exc: BaseException, spec: Any, body: dict) -> list[str]:
    """Compatibility export retained for existing callers and diagnostics."""
    decision = parameter_retry(exc, spec, body)
    return sorted((*decision.removed, *decision.replaced)) if decision is not None else []

#: 一次探测最多等这么久（思考模型首字可能很慢）；最坏两轮探测，web 等测试结果 180 秒。运行期请求仍用模型配置的超时
PROBE_TIMEOUT_S = 75.0
PROBE_SYSTEM = "你是连通测试助手。"
PROBE_USER = "请调用 ping 工具，参数 ok=true。"
PROBE_TOOLS = [{"type": "function", "function": {"name": "ping", "description": "连通测试工具，收到后立即调用它",
                                                  "parameters": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}}}]

#: Qwen2.5 / Qwen3 / Hermes 聊天模板里的工具约定：这些模型按它训练过，服务端不接受 tools 字段时照样会用
TOOLS_PROMPT = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>"""

_THINK_KEYS = ("reasoning_content", "reasoning", "thinking", "reasoning_text")
_COMPLETION_KEYS = ("data", "result", "output", "response", "body", "payload")


@dataclass(frozen=True)
class ChatWire:
    stream: bool
    #: 流式时带 ``stream_options={"include_usage": true}``（OpenAI 兼容端点只有带它才在最后一片给用量）
    stream_usage: bool
    #: native：``system`` 角色；merge：并进第一条用户消息（部分模型模板不认 system）
    system: str
    #: native：请求体 ``tools``；prompt：写进系统提示、从正文解析 ``<tool_call>``
    tools: str

    def label(self) -> str:
        parts = ["流式" + ("（带 stream_options）" if self.stream_usage else "（不带 stream_options）") if self.stream else "非流式"]
        parts.append("system 角色" if self.system == "native" else "system 并入首条用户消息")
        parts.append("原生 tools" if self.tools == "native" else "工具写进提示词")
        return " · ".join(parts)

    def to_json(self) -> dict[str, Any]:
        return {"stream": self.stream, "stream_usage": self.stream_usage, "system": self.system, "tools": self.tools}

    @classmethod
    def from_json(cls, data: Any) -> ChatWire | None:
        if not isinstance(data, dict):
            return None
        stream, usage, system, tools = data.get("stream"), data.get("stream_usage"), data.get("system"), data.get("tools")
        if not isinstance(stream, bool) or not isinstance(usage, bool) or system not in ("native", "merge") or tools not in ("native", "prompt") or (usage and not stream):
            return None
        return cls(stream, usage, system, tools)


def candidate_wires() -> list[ChatWire]:
    """按偏好从高到低：原生工具 > 流式 > 原生 system > 带 stream_options。第一个就是标准 OpenAI 兼容格式。"""
    shapes = [(True, True), (True, False), (False, False)]
    return [ChatWire(stream, usage, system, tools) for tools in ("native", "prompt") for stream, usage in shapes for system in ("native", "merge")]


STANDARD_WIRE = candidate_wires()[0]


class ChatRequestError(RuntimeError):
    """一次对话请求失败。带 ``status_code`` / ``response``，重试分类（profile_requests.retry_delay）据此判断是否暂时性。"""

    def __init__(self, message: str, *, status_code: int | None = None, response: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = response


class ChatProviderError(ChatRequestError):
    """An explicit upstream error, independently of the HTTP transport status."""

    kind = "provider"

    def __init__(self, message: str, *, status_code: int | None, body: Any) -> None:
        super().__init__(message, status_code=status_code)
        self.body = body


class ChatStreamError(ChatRequestError):
    """The response ended before its protocol completion marker."""

    kind = "connection"


class ChatConnectionError(ChatRequestError):
    """No HTTP response: the transport's connection attempts are already exhausted."""

    connection_exhausted = True
    kind = "connection"


# ---------- 请求 ----------
def _tool_call_text(call: dict[str, Any]) -> str:
    fn = call.get("function") or {}
    raw = fn.get("arguments")
    try:
        args = json.loads(raw) if isinstance(raw, str) and raw.strip() else (raw or {})
    except json.JSONDecodeError:
        args = raw
    return "<tool_call>\n" + json.dumps({"name": fn.get("name", ""), "arguments": args}, ensure_ascii=False) + "\n</tool_call>"


def _prompt_tool_history(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """提示词工具模式下改写历史：助手的 tool_calls 写回正文，连续的 tool 结果并成一条用户消息（Qwen 模板同样这么做）。"""
    out: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role == "assistant" and message.get("tool_calls"):
            text = "\n".join([str(message.get("content") or "").strip(), *(_tool_call_text(c) for c in message["tool_calls"])]).strip()
            out.append({"role": "assistant", "content": text})
        elif role == "tool":
            block = f"<tool_response>\n{message.get('content') or ''}\n</tool_response>"
            if out and out[-1].get("_tool_responses"):
                out[-1]["content"] += "\n" + block
            else:
                out.append({"role": "user", "content": block, "_tool_responses": True})
        else:
            out.append(dict(message))
    for message in out:
        message.pop("_tool_responses", None)
    return out


def build_body(model: str, wire: ChatWire, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None, system: str | None,
               extra_body: dict[str, Any] | None) -> dict[str, Any]:
    history = [dict(m) for m in messages]
    system_text = system or ""
    if tools and wire.tools == "prompt":
        listed = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
        system_text = (system_text + "\n\n" if system_text else "") + TOOLS_PROMPT.format(tools=listed)
        history = _prompt_tool_history(history)
    if system_text:
        if wire.system == "native":
            history = [{"role": "system", "content": system_text}, *history]
        else:
            first = next((i for i, m in enumerate(history) if m.get("role") == "user"), None)
            if first is None:
                history = [{"role": "user", "content": system_text}, *history]
            else:
                history[first] = {**history[first], "content": f"{system_text}\n\n{history[first].get('content') or ''}"}
    body: dict[str, Any] = {"model": model, "messages": history, "stream": wire.stream}
    if wire.stream and wire.stream_usage:
        body["stream_options"] = {"include_usage": True}
    if tools and wire.tools == "native":
        body["tools"] = tools
    # 管理员填的附加请求参数原样进请求体（开思考之类），但不覆盖协议字段
    for key, value in (extra_body or {}).items():
        if key == "stream_options":
            body[key] = value
        else:
            body.setdefault(key, value)
    return body


# ---------- 响应解析 ----------
def find_completion(payload: Any, depth: int = 0) -> dict[str, Any] | None:
    """带 ``choices`` 的那一层：标准响应就是自己，网关外包 ``{code, msg, data: {...}}`` 时往里找。"""
    if not isinstance(payload, dict) or depth > 4:
        return None
    if isinstance(payload.get("choices"), list):
        return payload
    for key in _COMPLETION_KEYS:
        found = find_completion(payload.get(key), depth + 1)
        if found is not None:
            return found
    return None


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):  # 部分网关把 content 给成 [{type: text, text}]
        return "".join(str(p.get("text") or "") for p in value if isinstance(p, dict) and p.get("type", "text") in ("text", "output_text"))
    return ""


@dataclass
class Piece:
    """一个分片里的原始成分（规整前）。"""

    text: str = ""
    think: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: Any = None
    finish_reason: str | None = None


def _error_status(value: Any) -> int | None:
    return provider_error_status({"status": value})


def provider_error(payload: Any, raw: str = "", depth: int = 0) -> ChatProviderError | None:
    """Recognize explicit errors in the same wrappers accepted for completions."""
    if not isinstance(payload, dict) or depth > 4:
        return None
    error = payload.get("error")
    code, kind = payload.get("code"), payload.get("type")
    explicit = (error not in (None, "", {}) or kind == "error"
                or _error_status(kind) is not None
                or any(_error_status(payload.get(key)) is not None for key in ("status_code", "status", "code"))
                or code not in (None, 0, "0", 200, "200", "OK", "ok", "success")
                and any(k in payload for k in ("message", "msg")))
    if explicit:
        status = provider_error_status(payload)
        return ChatProviderError(f"模型服务返回错误：{error_text(payload, raw)}", status_code=status, body=payload)
    for key in _COMPLETION_KEYS:
        found = provider_error(payload.get(key), raw, depth + 1)
        if found is not None:
            return found
    return None


def payload_piece(payload: Any, raw: str = "") -> Piece | None:
    """一个分片或一个完整响应 → Piece；是错误体就抛 ChatRequestError，认不出回答返回 None（由调用方决定算不算错）。"""
    error = provider_error(payload, raw)
    if error is not None:
        raise error
    completion = find_completion(payload)
    if completion is None:
        # 有的服务把最后的用量单独成片、不带 choices
        return Piece(usage=payload["usage"]) if isinstance(payload, dict) and isinstance(payload.get("usage"), dict) else None
    piece = Piece(usage=completion.get("usage"))
    choice = completion["choices"][0] if completion["choices"] else None
    if isinstance(choice, dict):
        piece.finish_reason = choice.get("finish_reason") if isinstance(choice.get("finish_reason"), str) else None
        delta, message = choice.get("delta"), choice.get("message")
        body: dict[str, Any] = delta if isinstance(delta, dict) else message if isinstance(message, dict) else {}
        piece.text = _content_text(body.get("content"))
        piece.think = next((v for k in _THINK_KEYS if isinstance(v := body.get(k), str) and v), "")
        calls = body.get("tool_calls")
        if isinstance(calls, list):
            piece.tool_calls = [c for c in calls if isinstance(c, dict)]
        elif isinstance(body.get("function_call"), dict):  # 旧版 function calling
            piece.tool_calls = [{"index": 0, "function": body["function_call"]}]
    return piece


async def sse_payloads(lines: AsyncIterator[str]) -> AsyncIterator[tuple[Any, str]]:
    """Decode SSE and drain the response; EOF alone is not protocol completion."""
    buffer: list[str] = []
    event = ""
    completed = False
    failure: ChatRequestError | None = None

    def take() -> tuple[Any, str] | None:
        nonlocal event, completed, failure
        data = "\n".join(buffer).strip()
        buffer.clear()
        name, event = event, ""
        if not data:
            return None
        if data == "[DONE]":
            completed = True
            return None
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            if name == "error":
                payload = {"error": data}
            else:
                failure = failure or ChatStreamError(f"流式分片不是合法 JSON：{data[:200]}")
                return None
        if name == "error" and not (isinstance(payload, dict) and payload.get("error")):
            payload = {"type": "error", "error": payload}
        completion = find_completion(payload)
        choices = completion.get("choices", []) if completion is not None else []
        completed = completed or any(isinstance(c, dict) and c.get("finish_reason") is not None for c in choices)
        error = provider_error(payload, data)
        if error is not None:
            completed = True
            failure = failure or error
        # Keep draining, then raise while the physical HTTP lease is still open.
        # Neither the consumer nor adaptive admission may credit this as success.
        return None if failure is not None else (payload, data)

    async for line in lines:
        line = line.rstrip("\r")
        if not line:
            item = take()
            if item is not None:
                yield item
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            buffer.append(line[5:].lstrip(" "))
    item = take()
    if item is not None:
        yield item
    if failure is not None:
        raise failure
    if not completed:
        raise ChatStreamError("流式响应在完成标记之前结束")


# ---------- 响应规整 ----------
class TagSplitter:
    """把正文里的 ``<think>…</think>``（只认开头的）与 ``<tool_call>…</tool_call>`` 拆出来；标签可能被切在两个分片之间。"""

    THINK_OPEN, THINK_CLOSE, CALL_OPEN, CALL_CLOSE = "<think>", "</think>", "<tool_call>", "</tool_call>"

    def __init__(self) -> None:
        self.buffer = ""
        self.mode = "text"
        self.visible = False
        self.after_think = False
        self.calls = 0

    def _tags(self) -> tuple[str, ...]:
        if self.mode == "think":
            return (self.THINK_CLOSE,)
        if self.mode == "call":
            return (self.CALL_CLOSE,)
        return (self.CALL_OPEN,) if self.visible else (self.THINK_OPEN, self.CALL_OPEN)

    def _held(self) -> int:
        """缓冲尾部可能是某个标签的开头：留着等下一片。"""
        tail = 0
        for tag in self._tags():
            for size in range(min(len(tag) - 1, len(self.buffer)), 0, -1):
                if self.buffer.endswith(tag[:size]):
                    tail = max(tail, size)
                    break
        return tail

    def _text(self, out: Piece, text: str) -> None:
        if self.after_think:
            text = text.lstrip()
            self.after_think = not text
        if text:
            out.text += text
            self.visible = self.visible or bool(text.strip())

    def feed(self, text: str, out: Piece) -> None:
        self.buffer += text
        while True:
            hits = [(self.buffer.find(tag), tag) for tag in self._tags()]
            hits = [(i, tag) for i, tag in hits if i >= 0]
            if not hits:
                break
            index, tag = min(hits)
            before, self.buffer = self.buffer[:index], self.buffer[index + len(tag):]
            if self.mode == "text":
                if tag == self.THINK_OPEN and before.strip():
                    self._text(out, before + tag)
                    continue
                self._text(out, before)
                self.mode = "think" if tag == self.THINK_OPEN else "call"
            elif self.mode == "think":
                out.think += before
                self.mode, self.after_think = "text", True
            else:
                self._call(before, out)
                self.mode = "text"
        if self.mode == "call":
            return
        keep = self._held()
        ready, self.buffer = (self.buffer[:-keep], self.buffer[-keep:]) if keep else (self.buffer, "")
        if self.mode == "think":
            out.think += ready
        else:
            self._text(out, ready)

    def _call(self, payload: str, out: Piece) -> None:
        try:
            value = json.loads(payload.strip())
        except json.JSONDecodeError:
            value = None
        if not isinstance(value, dict) or not isinstance(value.get("name"), str):
            self._text(out, self.CALL_OPEN + payload + self.CALL_CLOSE)
            return
        args = value.get("arguments", value.get("parameters", {}))
        # 与结构化工具调用错开下标，不会并进同一个槽位
        out.tool_calls.append({"index": 10_000 + self.calls, "id": "", "type": "function",
                               "function": {"name": value["name"], "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
        self.calls += 1

    def flush(self, out: Piece) -> None:
        rest, self.buffer = self.buffer, ""
        if self.mode == "call":
            self._call(rest, out) if rest.strip().startswith("{") else self._text(out, self.CALL_OPEN + rest)
        elif self.mode == "think":
            out.think += rest
        else:
            self._text(out, rest)
        self.mode = "text"


class ToolDeltas:
    """把各家的工具调用分片规整成「名字只出现一次、参数是增量字符串」。

    见过的变形：每片都重复完整工具名；参数每片给累计值、或最后一片再给一遍完整值；参数给成 JSON 对象。
    """

    def __init__(self) -> None:
        self.seen: dict[int, dict[str, str]] = {}

    def normalize(self, calls: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for position, raw in enumerate(calls):
            try:
                index = int(raw.get("index", position))
            except (TypeError, ValueError):
                index = position
            function = raw.get("function")
            fn: dict[str, Any] = function if isinstance(function, dict) else {}
            call_id = str(raw.get("id") or "")
            state = self.seen.get(index)
            if state is None or (call_id and state["id"] and call_id != state["id"]):
                state = self.seen[index] = {"id": call_id, "name": "", "args": ""}
            state["id"] = state["id"] or call_id
            name = str(fn.get("name") or "")
            if name and state["name"]:
                if name == state["name"]:
                    name = ""
                elif name.startswith(state["name"]):
                    name, state["name"] = name[len(state["name"]):], name
                else:
                    state["name"] += name
            else:
                state["name"] += name
            args = fn.get("arguments")
            args = json.dumps(args, ensure_ascii=False) if isinstance(args, dict | list) else "" if args is None else str(args)
            done = state["args"]
            if args and len(done) >= 2 and args == done:
                args = ""
            elif args and len(done) >= 2 and args.startswith(done):
                args, state["args"] = args[len(done):], args
            else:
                state["args"] += args
            out.append({**raw, "index": index, "function": {"name": name, "arguments": args}})
        return out


def _has_model_content(piece: Piece) -> bool:
    if piece.text or piece.think:
        return True
    for call in piece.tool_calls:
        function = call.get("function") or {}
        if call.get("id") or function.get("name") or function.get("arguments"):
            return True
    return False


# ---------- 传输 ----------
class ChatTransport:
    """按某种调用格式发一次请求，逐个产出规整后的 Piece。``gateway == "mock"`` 时改调 HB 的 mock（测试注入的 ``mock_chat``）。"""

    def __init__(self, spec: Any) -> None:
        self.spec = spec
        from .http_connections import AsyncClients
        self._clients = AsyncClients(spec)

    @property
    def adaptive_limiter(self):
        from ..llm.adaptive import get_limiter
        return get_limiter(self.spec.base_url, self.spec.model, kind="chat")

    def _proxy(self) -> str | None:
        proxy = self.spec.http_proxy
        host = urlsplit(self.spec.base_url).hostname or ""
        return None if proxy and proxy_bypass_environment(host) else proxy

    async def _payloads(self, body: dict[str, Any], timeout_s: float) -> AsyncIterator[tuple[Any, str, bool]]:
        from ..llm.request_facts import RequestFact
        from ..llm.adaptive import request_progress_scope
        from ..llm.waits import note_model_content
        observation = RequestFact.current(body.get("model"), self.spec.api_key) if self.spec.gateway != "mock" else None
        admin, engine = parameter_sources(self.spec, body)
        parameter_attempt = _PARAMETER_ATTEMPT.get() or {}
        if observation is not None:
            observation.record.update(admin_parameter_keys=sorted(admin), engine_parameters=engine,
                                      parameter_compatibility=dict(parameter_attempt))
            observation.record.update(physical_attempt=parameter_attempt.get("attempt", 1),
                                      retry_of=parameter_attempt.get("retry_of"))
            parameter_attempt["request_fact_id"] = observation.record["id"]
        if observation is not None:
            await observation.wait_capacity()
        error = None
        try:
            async with request_progress_scope():
                async with aclosing(self._payloads_impl(body, timeout_s, observation)) as payloads:
                    async for payload, raw, whole in payloads:
                        _mark_response_started()
                        # Observe provider content before tag/tool normalization
                        # can buffer it. Headers, usage and SSE comments do not
                        # constitute model generation.
                        piece = payload_piece(payload, raw)
                        if piece is not None and _has_model_content(piece):
                            note_model_content()
                        if observation is not None:
                            observation.payload(payload, find_completion(payload))
                        yield payload, raw, whole
        except BaseException as exc:
            error = exc
            started = _RESPONSE_STARTED.get()
            if observation is not None and parameter_attempt.get("attempt") == 1 and started is not None and not started[0]:
                rejected = rejected_engine_parameters(exc, self.spec, body)
                if rejected:
                    observation.record["parameter_compatibility"].update(rejected_engine_parameters=rejected, will_retry=True)
                    observation.record.update(retry_reason="unsupported_engine_parameters:" + ",".join(rejected), retry_wait_seconds=0)
            raise
        finally:
            if observation is not None:
                observation.finish(error)
                await observation.wait_capacity()

    async def _payloads_impl(self, body: dict[str, Any], timeout_s: float, observation=None) -> AsyncIterator[tuple[Any, str, bool]]:
        if self.spec.gateway == "mock":
            from .context import ensure_context

            ensure_context()
            from heavenbase.llm.mock import mock_chat_complete

            options = {k: v for k, v in body.items() if k not in ("model", "messages", "stream")}
            result = mock_chat_complete(self.spec, body["messages"], stream=body["stream"], **self.spec.mock, **options)
            items = result if isinstance(result, Iterable) and not isinstance(result, dict | str) else [result]
            for item in items:
                await asyncio.sleep(0)
                yield item, "", not body["stream"]
            return
        import httpx

        headers = {"Content-Type": "application/json", "Accept": "text/event-stream, application/json"}
        if self.spec.api_key:
            headers["Authorization"] = f"Bearer {self.spec.api_key}"
        url = self.spec.base_url.rstrip("/") + ("" if self.spec.base_url.rstrip("/").endswith("/chat/completions") else "/chat/completions")
        # The outer event-driven watchdog measures parsed content silence.
        # A socket read timer would reset on keepalives and hide a stalled model.
        timeout = httpx.Timeout(None)
        from .http_connections import ResponseHeaderTimeout, stream_async
        try:
            async with self._clients.borrow({"proxy": self._proxy(), "follow_redirects": True, "timeout": None}) as client:
                request = client.build_request("POST", url, json=body, headers=headers, timeout=timeout)
                request.extensions["rubik_total_s"] = timeout_s
                request.extensions["rubik_chat"] = True
                diagnostic = CURRENT.get()
                if diagnostic is not None:
                    diagnostic.raw_request(request)
                async with stream_async(client, request, observation=observation, limiter=self.adaptive_limiter,
                                        request_body=body) as response:
                    if observation is not None:
                        observation.response(response)
                    if diagnostic is not None:
                        diagnostic.response(response.status_code, response.headers.get("content-type", ""))
                        diagnostic.raw_response(response)
                    if not 200 <= response.status_code < 300:
                        raw = (await response.aread()).decode("utf-8", "replace")
                        if diagnostic is not None:
                            diagnostic.raw_text(raw)
                        raise ChatRequestError(f"HTTP {response.status_code}：{error_text(_json(raw), raw)}", status_code=response.status_code, response=response)
                    if "event-stream" in response.headers.get("content-type", ""):
                        def capture_stream(piece):
                            _mark_response_started()
                            if diagnostic is not None:
                                diagnostic.raw_text(piece)
                        lines = raw_response_lines(response, capture_stream)
                        async for payload, raw in sse_payloads(lines):
                            from ..llm.adaptive import measured_footprint_bytes
                            lease = response.extensions.get("rubik_adaptive_lease")
                            if lease is not None:
                                lease.observe_response(response.num_bytes_downloaded, headers=response.headers,
                                                       footprint_bytes=lease.request_bytes + measured_footprint_bytes(payload, raw))
                                piece = payload_piece(payload, raw)
                                if body.get("stream") and piece is not None and (piece.text or piece.think or piece.tool_calls):
                                    tool_chars = sum(
                                        len(str(call.get("function", {}).get(field) or ""))
                                        for call in piece.tool_calls for field in ("name", "arguments")
                                    )
                                    lease.observe_stream_data(len(piece.text) + len(piece.think) + tool_chars)
                            yield payload, raw, False
                        return
                    raw = (await response.aread()).decode("utf-8", "replace")
                    if diagnostic is not None:
                        diagnostic.raw_text(raw)
                    # 不是 SSE：多数是普通 JSON（服务不支持流式、或网关外包了一层）；也有 SSE 却标错 Content-Type 的
                    payload = _json(raw)
                    if payload is not None:
                        error = provider_error(payload, raw)
                        if error is not None:
                            raise error
                        yield payload, raw, True
                        return
                    # A mislabeled SSE body has still delivered raw stream data.
                    _mark_response_started()
                    found = False
                    async for item, text in sse_payloads(_lines(raw)):
                        found = True
                        yield item, text, False
                    if not found:
                        raise ChatRequestError(f"响应既不是 JSON 也不是 SSE：{error_text(None, raw)}")
        except ResponseHeaderTimeout as exc:
            error = ChatRequestError(str(exc))
            error.kind = "timeout"
            error.timeout_kind = "first_header"
            raise error from exc
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise ChatConnectionError(f"无法连接：{type(exc).__name__}: {exc}") from exc
        except httpx.TimeoutException as exc:
            raise ChatRequestError(f"请求超时（{timeout_s:g} 秒）") from exc
        except httpx.HTTPError as exc:
            raise ChatRequestError(f"无法连接：{type(exc).__name__}: {exc}") from exc
    async def pieces(self, body: dict[str, Any], *, timeout_s: float | None = None) -> AsyncIterator[Piece]:
        """Retry one explicitly rejected engine default before any stream data."""
        from ..llm.request_facts import request_logical_scope

        current = body
        removed: list[str] = []
        replaced: dict[str, str] = {}
        previous_id = None
        with request_logical_scope():
            for attempt in range(2):
                started = [False]
                state = _RESPONSE_STARTED.set(started)
                detail = {"attempt": attempt + 1, "removed_engine_parameters": removed,
                          "replaced_engine_parameters": replaced, "retry_of": previous_id}
                marker = _PARAMETER_ATTEMPT.set(detail)
                diagnostic = CURRENT.get()
                if diagnostic is not None:
                    diagnostic.parameter_attempt(self.spec, current, detail)
                try:
                    async with aclosing(self._pieces_once(current, timeout_s=timeout_s)) as pieces:
                        async for piece in pieces:
                            started[0] = True
                            yield piece
                    return
                except ChatRequestError as exc:
                    decision = parameter_retry(exc, self.spec, current, retried=attempt > 0 or started[0])
                    if decision is None:
                        if attempt > 0:
                            exc.parameter_compatibility_handled = True
                        raise
                    # Copy only this call's body. Messages, tools and nested schemas
                    # retain their original values and identities.
                    removed, replaced = list(decision.removed), dict(decision.replaced)
                    previous_id = detail.get("request_fact_id")
                    current = retry_body(current, decision)
                    if diagnostic is not None:
                        diagnostic.record["parameter_compatibility"].update(
                            rejected_engine_parameters=sorted((*removed, *replaced)),
                            replaced_engine_parameters=replaced, will_retry=True, http_status=exc.status_code)
                        wire_record = diagnostic.record["request"]["wire"]
                        diagnostic.next_attempt(exc)
                        diagnostic.record["request"]["wire"] = wire_record
                finally:
                    _PARAMETER_ATTEMPT.reset(marker)
                    _RESPONSE_STARTED.reset(state)

    async def _pieces_once(self, body: dict[str, Any], *, timeout_s: float | None = None) -> AsyncIterator[Piece]:
        splitter, tools = TagSplitter(), ToolDeltas()
        received = False
        unknown: tuple[Any, str] | None = None
        # 解析失败或调用被取消时，在当前任务里关闭 HTTP 流，避免留给事件循环退出时清理。
        async with aclosing(self._payloads(body, timeout_s or self.spec.timeout_s)) as payloads:
            async for payload, raw, whole in payloads:
                diagnostic = CURRENT.get()
                if diagnostic is not None:
                    diagnostic.record["response"]["sse"] |= not whole
                    diagnostic.payload(payload, find_completion(payload))
                piece = payload_piece(payload, raw)
                if piece is None:
                    if diagnostic is not None:
                        diagnostic.unparsed(payload)
                    # 完整响应认不出回答就是错误（例如 HTTP 200 里的 {"code": 7, "msg": …}）；流里的个别怪分片先跳过
                    if whole:
                        raise ChatRequestError(f"响应里没有回答：{error_text(payload, raw)}")
                    unknown = unknown or (payload, raw)
                    continue
                received = True
                out = Piece(think=piece.think, usage=piece.usage, finish_reason=getattr(piece, "finish_reason", None))
                if piece.text:
                    splitter.feed(piece.text, out)
                out.tool_calls = tools.normalize([*piece.tool_calls, *out.tool_calls])
                if diagnostic is not None:
                    diagnostic.piece(out)
                yield out
        if not received:
            raise ChatRequestError(f"响应里没有回答：{error_text(*unknown)}" if unknown else "流式响应里没有任何分片")
        tail = Piece()
        splitter.flush(tail)
        if tail.text or tail.think or tail.tool_calls:
            tail.tool_calls = tools.normalize(tail.tool_calls)
            diagnostic = CURRENT.get()
            if diagnostic is not None:
                diagnostic.piece(tail)
            yield tail


async def raw_response_lines(response: Any, capture: Any) -> AsyncIterator[str]:
    """Use httpx's own line decoder while capturing decoded chunks before newline normalization."""
    from httpx._decoders import LineDecoder

    decoder = LineDecoder()
    async for piece in response.aiter_text():
        capture(piece)
        for line in decoder.decode(piece):
            yield line
    for line in decoder.flush():
        yield line


def _json(raw: str) -> Any:
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return None


async def _lines(raw: str) -> AsyncIterator[str]:
    for line in raw.splitlines():
        yield line


# ---------- 探测 ----------
@dataclass
class ChatAttempt:
    wire: ChatWire
    state: str = "pending"
    ok: bool = False
    called_tool: bool = False
    reports_usage: bool = False
    status: int | None = None
    elapsed_ms: int = 0
    error: str | None = None
    exc: BaseException | None = None

    def public(self) -> dict[str, Any]:
        return {"label": self.wire.label(), "wire": self.wire.to_json(), "state": self.state, "ok": self.ok, "called_tool": self.called_tool,
                "reports_usage": self.reports_usage, "status": self.status, "elapsed_ms": self.elapsed_ms, "error": self.error}


@dataclass
class ChatDiscovery:
    attempts: list[ChatAttempt]
    elapsed_ms: int
    #: 调用了测试工具、偏好最高的格式；没有就取有回答的里偏好最高的（文本任务仍能用，问答不行）
    wire: ChatWire | None
    supports_tools: bool
    reports_usage: bool

    def error(self) -> str | None:
        if self.supports_tools:
            return None
        if self.wire is not None:
            return "模型服务已响应，但没有调用测试工具：该模型可能不支持工具调用（tool calling）"
        done = [a for a in self.attempts if a.state == "done"]
        if not done:
            return "没有完成任何一次请求"
        primary = done[0]
        distinct = list(dict.fromkeys(a.error for a in done if a.error))
        more = f"；其他方式的报错还有：{'；'.join(distinct[1:3])}" if len(distinct) > 1 else ""
        statuses = {a.status for a in done}
        hint = "。请检查 API Key 与访问权限" if statuses <= {401, 403} else "。请检查 Base URL 的路径（例如是否需要 /v1）与模型名" if statuses == {404} else ""
        return f"试了 {len(done)} 种调用方式都没有拿到回答。标准方式（{primary.wire.label()}）：{primary.error}{more}{hint}"

    def cause(self) -> BaseException | None:
        return next((a.exc for a in self.attempts if a.state == "done" and a.exc is not None), None)


async def _attempt(transport: ChatTransport, wire: ChatWire, timeout_s: float) -> ChatAttempt:
    attempt = ChatAttempt(wire)
    watch = Stopwatch()
    body = build_body(transport.spec.model, wire, [{"role": "user", "content": PROBE_USER}], tools=PROBE_TOOLS, system=PROBE_SYSTEM, extra_body=transport.spec.extra_body)
    try:
        async for piece in transport.pieces(body, timeout_s=timeout_s):
            attempt.called_tool = attempt.called_tool or any(c["function"]["name"] for c in piece.tool_calls)
            attempt.reports_usage = attempt.reports_usage or bool(_usage_numbers(piece.usage))
    except Exception as exc:  # noqa: BLE001 —— 任何失败都只是这一种方式不行
        from ..llm.request_facts import note_retry
        from ..runs.facts import CURRENT as FACT_CURRENT
        note_retry(FACT_CURRENT.get(), reason=f"兼容格式尝试失败：{exc}", wait=0)
        attempt.error = str(exc) or type(exc).__name__
        attempt.status = getattr(exc, "status_code", None)
        attempt.exc = exc
    else:
        attempt.ok = True
    attempt.elapsed_ms = watch.ms
    attempt.state = "done"
    return attempt


def _usage_numbers(raw: Any) -> bool:
    from .usage import normalize_usage

    return normalize_usage(raw) is not None


async def discover(transport: ChatTransport, *, timeout_s: float | None = None) -> ChatDiscovery:
    """Probe the unchanged candidate set under one logical request identity."""
    from ..llm.request_facts import request_logical_scope
    from ..llm.adaptive import request_progress_scope
    with request_logical_scope():
        async with request_progress_scope():
            return await _discover(transport, timeout_s=timeout_s)


async def _discover(transport: ChatTransport, *, timeout_s: float | None = None) -> ChatDiscovery:
    """Prefer completed tool-capable attempts; drain every request already started."""
    wires = candidate_wires()
    attempts = [ChatAttempt(w) for w in wires]
    timeout = min(timeout_s or transport.spec.timeout_s, PROBE_TIMEOUT_S)
    watch = Stopwatch()
    attempts[0] = await _attempt(transport, wires[0], timeout)
    if not (attempts[0].ok and attempts[0].called_tool) and not isinstance(attempts[0].exc, ChatConnectionError):
        # Keep the existing candidate set/concurrency and preference. A winner
        # does not cancel another request that may still be generating.
        attempts[1:] = await asyncio.gather(*(_attempt(transport, w, timeout) for w in wires[1:]))
    good = next((a for a in attempts if a.ok and a.called_tool), None)
    chosen = good or next((a for a in attempts if a.ok), None)
    return ChatDiscovery(attempts=attempts, elapsed_ms=watch.ms, wire=chosen.wire if chosen else None,
                         supports_tools=good is not None, reports_usage=bool(chosen and chosen.reports_usage))
