"""Safe physical HTTP observations for answer, build and connection-test sinks."""
from __future__ import annotations

import time
from time import monotonic
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from urllib.parse import urlsplit

from ..ids import new_id

LAST = ContextVar("last_model_request_fact", default=None)
LOGICAL = ContextVar("logical_model_request", default=None)
_EMIT = ContextVar("request_fact_emit", default=None)


def emit_scoped_fact(kind, data):
    """Send safe operation facts to the current request scope, when present."""
    callback = _EMIT.get()
    if callback is not None:
        try:
            callback(kind, dict(data))
        except Exception:
            pass  # Facts cannot change the observed operation's result.


@contextmanager
def request_fact_scope(emit):
    """Also send request facts to ``emit(kind, data)`` in this context.

    The callback is captured when a request starts, including requests that
    finish after a probe has returned. Callers that submit work to a thread
    pool must copy the context into that task. Nested scopes restore the outer
    callback. The existing answer fact recorder continues to receive facts.
    """
    token = _EMIT.set(emit)
    last = LAST.set(None)
    try:
        yield
    finally:
        LAST.reset(last)
        _EMIT.reset(token)


@contextmanager
def request_logical_scope():
    """Give compatibility probes one identity without replacing a caller's id."""
    token = LOGICAL.set(LOGICAL.get() or new_id())
    try:
        yield
    finally:
        LOGICAL.reset(token)


def endpoint_identity(url):
    """Expose host, port and path only, without userinfo, query or fragment."""
    parsed = urlsplit(str(url))
    host = parsed.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    try:
        port = parsed.port
    except ValueError:
        port = None
    return host + (f":{port}" if port else "") + (parsed.path or "/")


def _iso():
    return datetime.now(UTC).isoformat()


def _tokens(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


class RequestFact:
    def __init__(self, facts, model, secrets=()):
        self.facts = facts
        self.scope_emit = _EMIT.get()
        self.secrets = secrets
        self.started = self.first = self.first_delta = self.reasoning = self.reasoning_end = None
        self.wait_started = None
        self.recognized = False
        self.record = dict(id=new_id(), logical_id=LOGICAL.get() or new_id(), timing_version=2, step=getattr(facts, "step", None), phase=getattr(facts, "phase", None), model=model, requested_model=model, model_reported=False, endpoint=None,
                           sent_at=None, first_token_at=None, ended_at=None,
                           ttft_seconds=None, generation_seconds=None, input_tokens=None,
                           output_tokens=None, output_tokens_per_second=None, http_status=None,
                           request_id=None, retry_reason=None, retry_wait_seconds=None,
                           elapsed_seconds=None, first_delta_at=None, ttfr_seconds=None,
                           reasoning_started_at=None, reasoning_seconds=None, reasoning_tokens=None,
                           output_duration_seconds=None, no_output_wait_seconds=None,
                           completed=False, physical_attempt=1, retry_of=None,
                           queued_at=None, slot_wait_seconds=0.0, total_elapsed_seconds=None)
        from .waits import current_request_class
        self.record["request_class"] = current_request_class()

    @classmethod
    def current(cls, model, secret=""):
        from ..runs.facts import CURRENT
        facts = CURRENT.get()
        return cls(facts, model, (secret,)) if facts is not None or _EMIT.get() is not None else None

    def connection_retry(self, error):
        from ..sources.redact import redact
        self.record.update(retry_reason=redact(str(error), self.secrets), retry_wait_seconds=0)
        self.finish(error)
        logical_id = self.record["logical_id"]
        scope_emit = self.scope_emit
        previous_id, attempt = self.record["id"], self.record["physical_attempt"]
        self.__init__(self.facts, self.record["requested_model"], self.secrets)
        self.record.update(logical_id=logical_id, physical_attempt=attempt + 1, retry_of=previous_id)
        self.scope_emit = scope_emit

    async def wait_capacity(self):
        """A scoped storage sink may pause the next physical request without dropping facts."""
        wait = getattr(self.scope_emit, "wait_capacity", None)
        if wait is not None:
            from .waits import local_model_wait
            with local_model_wait():
                await wait()

    def waiting(self, request):
        self.wait_started = monotonic()
        self.record.update(endpoint=endpoint_identity(request.url), queued_at=_iso())
        LAST.set(self)

    def admitted(self):
        if self.wait_started is not None:
            self.record["slot_wait_seconds"] = max(0.0, monotonic() - self.wait_started)

    def sent(self, request):
        self.record.update(endpoint=endpoint_identity(request.url), sent_at=_iso())
        if request_id := request.headers.get("x-request-id"):
            self.record["gateway_request_id"] = request_id
        self.started = time.perf_counter()
        LAST.set(self)

    def response(self, response):
        self.record.update(http_status=response.status_code,
                           request_id=response.headers.get("x-request-id") or response.headers.get("request-id"))

    def payload(self, payload, completion):
        reported = completion.get("model") if isinstance(completion, dict) else None
        reported = reported or (payload.get("model") if isinstance(payload, dict) else None)
        if isinstance(reported, str) and reported.strip():
            self.record.update(model=reported.strip(), model_reported=True)
        if isinstance(payload, dict) and not self.record["request_id"]:
            value = payload.get("id")
            if isinstance(value, str):
                self.record["request_id"] = value
        usage = completion.get("usage") if isinstance(completion, dict) else payload.get("usage") if isinstance(payload, dict) else None
        if isinstance(usage, dict):
            # Only provider-reported totals. Never estimate or sum partial chunks.
            for target, keys in (("input_tokens", ("prompt_tokens", "input_tokens")),
                                 ("output_tokens", ("completion_tokens", "output_tokens"))):
                for key in keys:
                    value = _tokens(usage.get(key))
                    if value is not None:
                        self.record[target] = value
                        break
            for details in (usage.get("completion_tokens_details"), usage.get("output_tokens_details"), usage):
                if isinstance(details, dict) and _tokens(details.get("reasoning_tokens")) is not None:
                    self.record["reasoning_tokens"] = details["reasoning_tokens"]
                    break
        if not isinstance(completion, dict):
            return
        if not self.record["request_id"] and isinstance(completion.get("id"), str):
            self.record["request_id"] = completion["id"]
        choices = completion.get("choices") or []
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            body = choice.get("delta") if isinstance(choice.get("delta"), dict) else choice.get("message")
            if not isinstance(body, dict):
                continue
            self.recognized = True
            reasoning = body.get("reasoning_content") or body.get("reasoning")
            output = body.get("content") or body.get("tool_calls") or body.get("function_call")
            if not (reasoning or output):
                continue  # A role-only delta has not started the response.
            now = time.perf_counter()
            if self.first_delta is None:
                self.first_delta = now
                self.record.update(first_delta_at=_iso(), ttfr_seconds=max(0, now - self.started))
            if reasoning and self.reasoning is None:
                self.reasoning = now
                self.record["reasoning_started_at"] = _iso()
            if output and self.reasoning is not None and self.reasoning_end is None:
                self.reasoning_end = now
            # Keep the original visible content/tool first-token observation.
            if self.first is None and output:
                self.first = now
                self.record.update(first_token_at=_iso(), ttft_seconds=max(0, self.first - self.started))

    def finish(self, error=None):
        from .waits import current_progress
        tracker = current_progress()
        if tracker is not None:
            self.record.update(wait_policy="content_stall", content_stall_seconds=tracker.stall_s,
                               absolute_cap_seconds=tracker.cap_s)
            if tracker.scope is not None and tracker.scope.expired():
                self.record["timeout_kind"] = tracker.timeout_kind
        if timeout_kind := getattr(error, "timeout_kind", None):
            self.record["timeout_kind"] = timeout_kind
        if self.started is None:
            if self.wait_started is None:
                return
            # A queued attempt can exhaust its total budget before any HTTP send.
            self.admitted()
            self.record.update(ended_at=_iso(), elapsed_seconds=self.record["slot_wait_seconds"],
                               total_elapsed_seconds=self.record["slot_wait_seconds"],
                               error=type(error).__name__ if error is not None else "admission_failed")
            self.emit()
            return
        ended = time.perf_counter()
        self.record["ended_at"] = _iso()
        self.record["elapsed_seconds"] = max(0, ended - self.started)
        self.record["total_elapsed_seconds"] = self.record["slot_wait_seconds"] + self.record["elapsed_seconds"]
        self.record["completed"] = error is None and self.recognized and 200 <= (self.record["http_status"] or 0) < 300
        if self.first is not None:
            self.record["generation_seconds"] = max(0, ended - self.first)
        if self.first_delta is not None:
            seconds = max(0, ended - self.first_delta)
            self.record["output_duration_seconds"] = seconds
            output = self.record["output_tokens"]
            self.record["output_tokens_per_second"] = output / seconds if output is not None and seconds > 0 else None
        if self.reasoning is not None:
            self.record["reasoning_seconds"] = max(0, (self.reasoning_end if self.reasoning_end is not None else ended) - self.reasoning)
        if error is not None:
            # Exception text may contain URLs, credentials and provider bodies.
            self.record["error"] = type(error).__name__
        if not self.record["completed"] and self.first is None:
            self.record["no_output_wait_seconds"] = self.record["elapsed_seconds"]
        self.emit()

    def emit(self):
        self._emit("model_request")

    def _emit(self, kind):
        if self.facts is not None:
            self.facts.record(kind, **self.record)
        if self.scope_emit is not None:
            # Observation must not change request success, retries or output.
            try:
                self.scope_emit(f"fact.{kind}", dict(self.record))
            except Exception:  # noqa: BLE001 -- an optional observer is passive
                pass


class EmbeddingRequestFact(RequestFact):
    """One physical embedding send; no input text, vector values or secrets."""

    def __init__(self, facts, model, secrets=(), *, batch_size=None, dimension=None, wire=None):
        super().__init__(facts, model, secrets)
        self.record.update(batch_size=batch_size, expected_dimension=dimension,
                           requested_dimension=dimension, actual_dimension=None,
                           wire=wire, response_received_at=None, response_seconds=None)

    @classmethod
    def current(cls, model, secret="", **metadata):
        from ..runs.facts import CURRENT
        facts = CURRENT.get()
        return cls(facts, model, (secret,), **metadata) if facts is not None or _EMIT.get() is not None else None

    def connection_retry(self, error):
        metadata = {key: self.record[key] for key in
                    ("batch_size", "expected_dimension", "requested_dimension", "wire")}
        super().connection_retry(error)
        self.record.update(metadata)

    def response(self, response):
        super().response(response)
        self.record.update(response_received_at=_iso(),
                           response_seconds=max(0, time.perf_counter() - self.started))

    def payload(self, payload, vectors):
        # Only explicit provider metadata is used; absent usage stays null.
        current = payload
        for _ in range(6):
            if not isinstance(current, dict):
                break
            reported = current.get("model")
            if isinstance(reported, str) and reported.strip():
                self.record.update(model=reported.strip(), model_reported=True)
            if not self.record["request_id"]:
                identity = current.get("request_id") or current.get("id")
                if isinstance(identity, str):
                    self.record["request_id"] = identity
            usage = current.get("usage")
            if isinstance(usage, dict):
                self.record["input_tokens"] = _tokens(usage.get("prompt_tokens", usage.get("input_tokens")))
            current = next((current[key] for key in ("data", "result", "output", "body", "response", "payload")
                            if isinstance(current.get(key), dict)), None)
        if vectors:
            sizes = {len(vector) for vector in vectors}
            self.record["actual_dimension"] = next(iter(sizes)) if len(sizes) == 1 else None

    def finish(self, error=None):
        if error is None and self.record["actual_dimension"] != self.record["expected_dimension"]:
            # The transport still returns the original vectors; callers retain
            # their existing dimension validation and exception behavior.
            self.record["error"] = "dimension_mismatch"
        elif error is not None:
            self.record["error_kind"] = getattr(error, "kind", None)
        self.recognized = self.record["actual_dimension"] is not None and "error" not in self.record
        super().finish(error)
        # Embeddings are non-streaming; token timings are not observable.

    def emit(self):
        self.record["no_output_wait_seconds"] = None
        self._emit("embedding_request")


def note_retry(facts, reason=None, wait=None):
    request = LAST.get()
    if request is None or request.facts is not facts or request.scope_emit is not _EMIT.get():
        return
    if reason is not None:
        from ..sources.redact import redact
        request.record["retry_reason"] = redact(str(reason), request.secrets)
    if wait is not None:
        request.record["retry_wait_seconds"] = max(0, wait)
    request.emit()
