"""检索模型的线上请求：直接发 HTTP，不经 HB / OpenAI SDK；调用格式靠实测选出，而不是按状态码猜。

不走 SDK 的原因：
- SDK 在调用方没给 ``encoding_format`` 时强行加上 ``"base64"``，不认这个字段的网关（常见于客户自建的 Java 转发层）直接 500；
- SDK 只认标准的 ``{"data": [{"embedding": [...]}]}``，网关外面再包一层 ``{"code", "msg", "data"}`` 就解析失败；
- 各家对 ``dimensions`` / ``input`` 形态的支持不同，拒绝时给的状态码也不可信：该给 400 的给 500，甚至 200 里带错误体。

所以测试时把几种调用方式（``EmbeddingWire``）并行各发一次，谁真的拿回条数、维度都合规的向量就用谁；
选中的格式存进 ``embedding_models.wire``，运行期照着发。各种调用方式得到的是同一个模型的向量：
带不带 ``dimensions`` 只在服务按它截断时有区别，而那时维度对不上、根本不会被选中。
"""

from __future__ import annotations

import inspect
import json
import math
import re
from array import array
from base64 import b64decode
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit
from urllib.request import proxy_bypass_environment  # type: ignore[attr-defined]  # 存在但 typeshed 未声明

from ..utils.timing import Stopwatch
from rubiksql_hb.openai_compat import order_embedding_rows
from .compatibility import RequestBody, parameter_retry, parameter_sources, retry_body

# Discovery already tries the alternate wire formats. Keep those observations
# literal, so a rejected format cannot be saved as a successful configuration.
_PROBING: ContextVar[bool] = ContextVar("embedding_wire_probe", default=False)

#: 一次探测最多等这么久；运行期请求仍用模型配置的超时
PROBE_TIMEOUT_S = 60.0
#: 探测文本：batch 发两条，才能看出「收下数组却只回第一条」的网关
PROBE_TEXTS = ("连接测试", "检索模型连通性检查")

INPUT_MODES = ("batch", "list", "string")
_INPUT_LABELS = {"batch": "input 为数组（一次多条）", "list": "input 为单元素数组（一次一条）", "string": "input 为字符串（一次一条）"}

#: 响应里可能装着向量的键：标准 OpenAI 是 data[].embedding；网关常见再包一层 data / result / output
_CONTAINER_KEYS = ("data", "embeddings", "result", "results", "output", "vectors", "items", "body", "response", "payload")
_VECTOR_KEYS = ("embedding", "embeddings", "vector", "values", "dense", "dense_vecs")
_ERROR_KEYS = ("error", "message", "msg", "detail", "error_msg", "errorMessage", "errMsg", "reason")


@dataclass(frozen=True)
class EmbeddingWire:
    """一种调用格式。``path`` 接在 base_url 后面；为空表示 base_url 本身就是完整端点。"""

    path: str
    input: str
    dimensions: bool
    encoding_format: str | None

    @property
    def batch(self) -> bool:
        return self.input == "batch"

    def url(self, base_url: str) -> str:
        return base_url.rstrip("/") + self.path

    def body(self, model: str, texts: Sequence[str], dimension: int) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model, "input": texts[0] if self.input == "string" else list(texts)}
        if self.dimensions:
            body["dimensions"] = dimension
        if self.encoding_format:
            body["encoding_format"] = self.encoding_format
        return body

    def label(self) -> str:
        parts = [f"POST {self.path or '（Base URL 本身）'}", _INPUT_LABELS[self.input], "带 dimensions" if self.dimensions else "不带 dimensions"]
        parts.append(f"encoding_format={self.encoding_format}" if self.encoding_format else "不带 encoding_format")
        return " · ".join(parts)

    def to_json(self) -> dict[str, Any]:
        return {"path": self.path, "input": self.input, "dimensions": self.dimensions, "encoding_format": self.encoding_format}

    @classmethod
    def from_json(cls, data: Any) -> EmbeddingWire | None:
        """库里存的格式；形状不对（旧版本、手改）就当没有，运行期会重新探测。"""
        if not isinstance(data, dict):
            return None
        path, mode, dims, fmt = data.get("path"), data.get("input"), data.get("dimensions"), data.get("encoding_format")
        if not isinstance(path, str) or (path and not path.startswith("/")) or mode not in INPUT_MODES or not isinstance(dims, bool) or fmt not in (None, "float"):
            return None
        return cls(path, mode, dims, fmt)


def candidate_wires(base_url: str) -> list[EmbeddingWire]:
    """所有要试的调用格式，按偏好从高到低。

    偏好依次看：路径（照填写的来，其次补 /v1）→ input 形态（能批量最好）→ 带 dimensions（显式钉住维度）
    → 不带 encoding_format（字段越少，越不容易撞上网关的严格校验）。
    """
    base = base_url.rstrip("/")
    if re.search(r"/embeddings?$", base):
        paths = [""]
    elif re.search(r"/v\d+[a-z0-9]*$", base, re.IGNORECASE):
        paths = ["/embeddings"]
    else:
        paths = ["/embeddings", "/v1/embeddings"]
    return [EmbeddingWire(path, mode, dims, fmt) for path in paths for mode in INPUT_MODES for dims in (True, False) for fmt in (None, "float")]


class EmbeddingRequestError(RuntimeError):
    """一次向量请求失败。带 ``status_code`` / ``response``，重试分类（profile_requests.retry_delay）据此判断是否暂时性。"""

    def __init__(self, message: str, *, status_code: int | None = None, response: Any = None, kind: str | None = None,
                 actual_dimension: int | None = None, requested_dimension: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = response
        self.kind = kind
        self.actual_dimension = actual_dimension
        self.requested_dimension = requested_dimension


# ---------- 响应解析：不假设标准形状 ----------
def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _decode_base64(text: str) -> list[float] | None:
    """OpenAI 的 base64 向量：小端 float32 拼接。"""
    try:
        raw = b64decode(text, validate=True)
    except (ValueError, TypeError):
        return None
    if not raw or len(raw) % 4:
        return None
    values = array("f")
    values.frombytes(raw)
    return values.tolist()


def _one_vector(value: Any) -> list[float] | None:
    if isinstance(value, str):
        return _decode_base64(value)
    if isinstance(value, list) and value:
        if all(_number(x) for x in value):
            return [float(x) for x in value]
        if len(value) == 1:
            return _one_vector(value[0])
    return None


def extract_vectors(payload: Any, depth: int = 0) -> list[list[float]] | None:
    """从任意 JSON 里找出向量列表；找不到返回 None。

    认得：标准 ``data[].embedding``（float 或 base64，按 index 排序）、``embeddings: [[...]]``、
    单条 ``embedding: [...]``、以及外面再包几层 ``data`` / ``result`` / ``output`` 的网关响应。
    """
    if depth > 5:
        return None
    if isinstance(payload, list) and payload:
        if all(_number(x) for x in payload):
            return [[float(x) for x in payload]]
        if all(isinstance(x, list) for x in payload):
            vectors = [_one_vector(x) for x in payload]
            return vectors if all(v is not None for v in vectors) else None  # type: ignore[return-value]
        if all(isinstance(x, str) for x in payload):
            vectors = [_decode_base64(x) for x in payload]
            return vectors if all(v is not None for v in vectors) else None  # type: ignore[return-value]
        if all(isinstance(x, dict) for x in payload):
            rows: list[tuple[int, list[float]]] = []
            try:
                ordered = order_embedding_rows(payload)
            except ValueError as exc:
                raise EmbeddingRequestError(str(exc), kind="invalid_index") from exc
            for position, item in enumerate(ordered):
                vector = next((v for key in _VECTOR_KEYS if key in item and (v := _one_vector(item[key])) is not None), None)
                if vector is None:
                    return None
                index = item.get("index")
                rows.append((index if isinstance(index, int) and not isinstance(index, bool) else position, vector))
            return [vector for _, vector in sorted(rows, key=lambda row: row[0])]
        return None
    if isinstance(payload, dict):
        for key in _VECTOR_KEYS:
            if key in payload:
                found = extract_vectors(payload[key], depth + 1)
                if found:
                    return found
        for key in _CONTAINER_KEYS:
            if key in payload:
                found = extract_vectors(payload[key], depth + 1)
                if found:
                    return found
    return None


def error_text(payload: Any, raw: str) -> str:
    """把各种错误体收成一句话：OpenAI ``error.message``、网关 ``code`` + ``msg``、FastAPI ``detail``，都没有就截原文。"""
    if isinstance(payload, dict):
        parts: list[str] = []
        code = payload.get("code")
        if code not in (None, "", 0, 200, "0", "200"):
            parts.append(f"code={code}")
        for key in _ERROR_KEYS:
            value = payload.get(key)
            if isinstance(value, dict):
                value = value.get("message") or value.get("msg") or json.dumps(value, ensure_ascii=False)
            if value not in (None, "", [], {}):
                parts.append(str(value) if not isinstance(value, list) else json.dumps(value, ensure_ascii=False))
                break
        if parts:
            return "，".join(parts)[:300]
    text = " ".join(raw.split())
    return text[:300] if text else "响应为空"


def check_vectors(vectors: list[list[float]] | None, count: int, payload: Any, raw: str) -> list[list[float]]:
    if vectors is None:
        raise EmbeddingRequestError(f"响应里没有向量：{error_text(payload, raw)}", kind="not_vector")
    if len(vectors) != count:
        raise EmbeddingRequestError(f"请求 {count} 条，响应里有 {len(vectors)} 条向量", kind="not_vector")
    sizes = {len(v) for v in vectors}
    if len(sizes) != 1:
        raise EmbeddingRequestError(f"同一批向量长度不一致：{sorted(sizes)}", kind="not_vector")
    for vector in vectors:
        if not all(math.isfinite(x) for x in vector):
            raise EmbeddingRequestError("向量里有非有限值（NaN / Inf）", kind="invalid_numbers")
        if not any(vector):
            raise EmbeddingRequestError("返回的是全零向量", kind="invalid_numbers")
    return vectors


# ---------- 传输 ----------
class EmbeddingTransport:
    """按某种调用格式发一次请求。连接池按 client 复用；``gateway == "mock"`` 时改调测试注入的 ``mock_embed``。"""

    def __init__(self, spec: Any) -> None:
        self.spec = spec
        self.pause = None
        from .http_connections import AsyncClients, SyncClients
        self._async_clients = AsyncClients(spec)
        self._sync_clients = SyncClients(spec)

    @property
    def adaptive_limiter(self):
        from ..llm.adaptive import get_limiter
        return get_limiter(self.spec.base_url, self.spec.model, kind="embedding")

    def _http_options(self):
        proxy = self.spec.http_proxy
        host = urlsplit(self.spec.base_url).hostname or ""
        if proxy and proxy_bypass_environment(host):
            proxy = None
        # Both clients inherit hb/tls.py's verify policy and SSL_CERT_FILE;
        # trust_env retains httpx's existing default for NO_PROXY and CA bundles.
        return {"proxy": proxy, "follow_redirects": True, "timeout": None}

    def _paused_post(self, url, body, headers, timeout, observation=None):
        """Run one cancellable HTTP request; the caller's sync thread is drained."""
        import asyncio
        import httpx
        from ..knowledge.pause import BuildInterrupted

        pause = self.pause
        pause.check()

        async def request():
            from .http_connections import send_async
            async with self._async_clients.borrow(self._http_options()) as client:
                pause.check()
                request = client.build_request("POST", url, json=body, headers=headers, timeout=timeout)
                from ..llm.waits import remaining_s
                request.extensions["rubik_total_s"] = remaining_s()
                task = asyncio.create_task(send_async(client, request, observation=observation, limiter=self.adaptive_limiter,
                                                      request_body=body))
                try:
                    while not task.done():
                        if pause.requested and pause.remaining_grace() <= 0:
                            task.cancel()
                            await asyncio.gather(task, return_exceptions=True)
                            raise BuildInterrupted()
                        await asyncio.wait({task}, timeout=0.1)
                    return task.result()
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)

        return asyncio.run(request())

    def send(self, wire: EmbeddingWire, texts: Sequence[str], dimension: int, *, timeout_s: float | None = None) -> tuple[list[list[float]], int | None]:
        """返回 (向量, HTTP 状态码)。任何不合规（非 2xx、没有向量、条数不对、全零）都抛 EmbeddingRequestError。"""
        from ..llm.request_facts import EmbeddingRequestFact
        from ..llm.request_facts import request_logical_scope
        from ..llm.waits import request_deadline

        body = RequestBody(wire.body(self.spec.model, texts, dimension), engine_parameters={
            key: "embedding_protocol" for key in ("dimensions", "encoding_format")})
        previous_id, changes = None, {}
        # One logical deadline covers both physical attempts, just as for chat.
        with request_logical_scope(), request_deadline(timeout_s or self.spec.timeout_s):
            for attempt in range(2):
                observation = (EmbeddingRequestFact.current(self.spec.model, self.spec.api_key,
                               batch_size=len(texts), dimension=dimension, wire=wire.to_json())
                               if self.spec.gateway != "mock" else None)
                if observation is not None:
                    admin, engine = parameter_sources(self.spec, body)
                    observation.record.update(admin_parameter_keys=sorted(admin), engine_parameters=engine,
                                              physical_attempt=attempt + 1, retry_of=previous_id,
                                              parameter_compatibility={"attempt": attempt + 1, **changes})
                error = None
                try:
                    return self._send_impl(wire, texts, dimension, timeout_s=timeout_s,
                                           observation=observation, body=body)
                except EmbeddingRequestError as exc:
                    error = exc
                    decision = parameter_retry(exc, self.spec, body, retried=attempt > 0 or _PROBING.get())
                    if decision is None:
                        raise
                    changes = {"removed_engine_parameters": list(decision.removed),
                               "replaced_engine_parameters": dict(decision.replaced)}
                    if observation is not None:
                        previous_id = observation.record["id"]
                        observation.record["parameter_compatibility"].update(
                            rejected_engine_parameters=sorted((*decision.removed, *decision.replaced)), will_retry=True)
                        observation.record.update(retry_reason="unsupported_engine_parameters:" +
                                                  ",".join((*decision.removed, *decision.replaced)), retry_wait_seconds=0)
                    body = retry_body(body, decision)
                except BaseException as exc:
                    error = exc
                    raise
                finally:
                    if observation is not None:
                        observation.finish(error)

    def _send_impl(self, wire: EmbeddingWire, texts: Sequence[str], dimension: int, *, timeout_s=None, observation=None, body=None):
        body = wire.body(self.spec.model, texts, dimension) if body is None else body
        if self.pause is not None:
            self.pause.check()
        if self.spec.gateway == "mock":
            return self._mock(wire, body, len(texts)), 200
        import httpx

        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.spec.api_key:
            headers["Authorization"] = f"Bearer {self.spec.api_key}"
        from ..llm.waits import remaining_s
        timeout = remaining_s(timeout_s or self.spec.timeout_s)
        try:
            budget = httpx.Timeout(timeout, connect=min(timeout, 15.0))
            if self.pause is not None:
                response = self._paused_post(wire.url(self.spec.base_url), body, headers, budget, observation)
            else:
                from .http_connections import send_sync
                with self._sync_clients.borrow(self._http_options()) as client:
                    request = client.build_request("POST", wire.url(self.spec.base_url), json=body, headers=headers, timeout=budget)
                    request.extensions["rubik_total_s"] = timeout
                    response = send_sync(client, request, limiter=self.adaptive_limiter, request_body=body, observation=observation)
        except (httpx.TimeoutException, TimeoutError) as exc:
            if isinstance(exc, httpx.ConnectTimeout):
                message = f"连接模型服务超时（{budget.connect:g} 秒）"
            elif isinstance(exc, httpx.ReadTimeout):
                message = f"请求超时（{budget.read:g} 秒）"
            elif isinstance(exc, httpx.WriteTimeout):
                message = f"发送模型请求超时（{budget.write:g} 秒）"
            elif isinstance(exc, httpx.PoolTimeout):
                message = f"等待模型连接超时（{budget.pool:g} 秒）"
            else:
                message = f"模型通信超时（{timeout:g} 秒）"
            raise EmbeddingRequestError(message, kind="timeout") from exc
        except (httpx.NetworkError, httpx.ProxyError) as exc:
            raise EmbeddingRequestError(f"无法连接：{type(exc).__name__}: {exc}", kind="connection") from exc
        except httpx.HTTPError as exc:
            raise EmbeddingRequestError(f"无法连接：{type(exc).__name__}: {exc}") from exc
        if observation is not None:
            observation.response(response)
        raw = response.text
        try:
            payload: Any = response.json()
        except ValueError:
            payload = None
        if not 200 <= response.status_code < 300:
            if observation is not None:
                observation.payload(payload, None)
            raise EmbeddingRequestError(f"HTTP {response.status_code}：{error_text(payload, raw)}", status_code=response.status_code, response=response)
        # The same explicit error envelopes used by chat also apply here.
        # A data array must not hide an error carried by an HTTP-200 response.
        from .chat_wire import provider_error
        failure = provider_error(payload, raw)
        if failure is not None:
            if observation is not None:
                observation.payload(payload, None)
            raise EmbeddingRequestError(str(failure), status_code=failure.status_code,
                                        response=response, kind="provider") from failure
        vectors = extract_vectors(payload)
        if observation is not None:
            observation.payload(payload, vectors)
        return check_vectors(vectors, len(texts), payload, raw), response.status_code

    def _mock(self, wire: EmbeddingWire, body: dict[str, Any], count: int) -> list[list[float]]:
        fn: Callable[..., Any] | None = self.spec.mock.get("mock_embed")
        options = {k: v for k, v in body.items() if k not in ("model", "input")}
        if fn is None:
            texts = [body["input"]] if isinstance(body["input"], str) else body["input"]
            payload: Any = {"data": [{"index": i, "embedding": [float(max(1, len(t))), float(i), 1.0]} for i, t in enumerate(texts)]}
        else:
            kwargs = {"inputs": body["input"], "url": wire.url(self.spec.base_url), "kind": "embed", **options}
            args = ()
            try:
                signature = inspect.signature(fn)
            except (TypeError, ValueError):
                signature = None
            if signature is not None:
                try:
                    signature.bind(**kwargs)
                except TypeError:
                    # Legacy fixtures name the text argument freely. Choose the
                    # calling convention before invoking; a callback's own
                    # TypeError must not cause it to run a second time.
                    args = (kwargs.pop("inputs"),)
                    signature.bind(*args, **kwargs)
            payload = fn(*args, **kwargs)
        return check_vectors(extract_vectors(payload), count, payload, json.dumps(payload, ensure_ascii=False, default=str)[:300])

    def close(self) -> None:
        self._sync_clients.close_when_idle()


# ---------- 探测 ----------
@dataclass
class Attempt:
    wire: EmbeddingWire
    #: done：拿到了结论；pending：更优的方式已经成功，没等它
    state: str = "pending"
    ok: bool = False
    status: int | None = None
    dimension: int | None = None
    elapsed_ms: int = 0
    error: str | None = None
    exc: BaseException | None = None

    def public(self) -> dict[str, Any]:
        return {"label": self.wire.label(), "wire": self.wire.to_json(), "state": self.state, "ok": self.ok, "status": self.status,
                "dimension": self.dimension, "elapsed_ms": self.elapsed_ms, "error": self.error}


@dataclass
class Discovery:
    dimension: int
    attempts: list[Attempt]
    elapsed_ms: int
    #: 维度一致、偏好最高的调用格式；没有就是 None
    wire: EmbeddingWire | None

    @property
    def returned(self) -> list[Attempt]:
        return [a for a in self.attempts if a.ok]

    @property
    def actual_dimension(self) -> int | None:
        if self.wire is not None:
            return self.dimension
        return self.returned[0].dimension if self.returned else None

    def error(self) -> str | None:
        if self.wire is not None:
            return None
        if self.returned:
            sizes = sorted({a.dimension for a in self.returned if a.dimension is not None})
            shown = " / ".join(str(s) for s in sizes)
            hint = f"请把向量维度改为 {sizes[0]}" if len(sizes) == 1 else "请把向量维度改为其中之一"
            ignored = any(a.wire.dimensions for a in self.returned)
            why = "服务不支持或忽略了 dimensions 参数，" if ignored else ""
            return f"请求 {self.dimension} 维，服务实际返回 {shown} 维：{why}{hint}"
        done = [a for a in self.attempts if a.state == "done"]
        primary = done[0] if done else None
        distinct = list(dict.fromkeys(a.error for a in done if a.error))
        head = f"试了 {len(done)} 种调用方式都没有拿到向量"
        if primary is None:
            return head
        more = f"；其他方式的报错还有：{'；'.join(distinct[1:3])}" if len(distinct) > 1 else ""
        return f"{head}。标准方式（{primary.wire.label()}）：{primary.error}{more}{_hint(done)}"

    def cause(self) -> BaseException | None:
        """标准方式的原始异常：运行期据此判断「连不上 / 5xx」是否暂时性、值得重试。"""
        return next((a.exc for a in self.attempts if a.state == "done" and a.exc is not None), None)


def _hint(done: list[Attempt]) -> str:
    """所有方式都失败时，按最一致的现象给一条排查方向；现象不一致就不猜。"""
    statuses = {a.status for a in done}
    if statuses <= {401, 403}:
        return "。请检查 API Key 与访问权限"
    if statuses == {404}:
        return "。请检查 Base URL 的路径（例如是否需要 /v1）"
    if all(isinstance(a.exc, EmbeddingRequestError) and isinstance(a.exc.__cause__, Exception) and a.status is None for a in done):
        return "。请检查服务地址、端口与网络是否可达"
    return ""


def _attempt(transport: EmbeddingTransport, wire: EmbeddingWire, dimension: int, timeout_s: float) -> Attempt:
    attempt = Attempt(wire)
    texts = list(PROBE_TEXTS) if wire.batch else [PROBE_TEXTS[0]]
    watch = Stopwatch()
    probing = _PROBING.set(True)
    try:
        vectors, attempt.status = transport.send(wire, texts, dimension, timeout_s=timeout_s)
    except Exception as exc:  # noqa: BLE001 —— 任何失败都只是这一种方式不行
        attempt.error = str(exc) or type(exc).__name__
        attempt.status = getattr(exc, "status_code", None)
        attempt.exc = exc
    else:
        attempt.ok = True
        attempt.dimension = len(vectors[0])
    finally:
        _PROBING.reset(probing)
    attempt.elapsed_ms = watch.ms
    attempt.state = "done"
    return attempt


def discover(transport: EmbeddingTransport, dimension: int, *, timeout_s: float | None = None) -> Discovery:
    """Probe the unchanged candidate set under one logical request identity."""
    from ..llm.request_facts import request_logical_scope
    from ..llm.waits import request_deadline
    with request_logical_scope(), request_deadline(timeout_s or transport.spec.timeout_s):
        return _discover(transport, dimension, timeout_s=timeout_s)


def _discover(transport: EmbeddingTransport, dimension: int, *, timeout_s: float | None = None) -> Discovery:
    """所有候选格式并行各发一次；偏好最高的「维度一致」格式一确定（比它更优先的都已有结论）就返回，不等其余请求。"""
    wires = candidate_wires(transport.spec.base_url)
    attempts = [Attempt(w) for w in wires]
    timeout = min(timeout_s or transport.spec.timeout_s, PROBE_TIMEOUT_S)
    watch = Stopwatch()
    pool = ThreadPoolExecutor(max_workers=len(wires), thread_name_prefix="embedding-probe")
    pending = {pool.submit(copy_context().run, _attempt, transport, wire, dimension, timeout): i for i, wire in enumerate(wires)}
    chosen: int | None = None
    try:
        while pending:
            from ..llm.waits import remaining_s
            done, _ = wait(pending, timeout=remaining_s(), return_when=FIRST_COMPLETED)
            if not done:
                raise EmbeddingRequestError("检索模型不可用：格式探测总等待超时", kind="timeout") from TimeoutError("embedding discovery deadline exceeded")
            for future in done:
                attempts[pending.pop(future)] = future.result()
            matched = [i for i, a in enumerate(attempts) if a.ok and a.dimension == dimension]
            if matched and all(attempts[j].state == "done" for j in range(matched[0])):
                chosen = matched[0]
                break
    finally:
        # 没等的请求留在后台线程里自然结束；它们的结果不再影响选择
        pool.shutdown(wait=False, cancel_futures=True)
    return Discovery(dimension=dimension, attempts=attempts, elapsed_ms=watch.ms, wire=wires[chosen] if chosen is not None else None)
