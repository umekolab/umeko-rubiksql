"""Complete chain-only requests with the normal answer's transient retry policy.

Only a naturally failed request is retried. A live stream is never timed out or
cut here; the client's configured transport and content waits remain in force.
Private thinking is observed as a boolean, never copied into a prompt or log.
"""
from __future__ import annotations

import asyncio
from contextlib import aclosing
import re

from ..knowledge.profile_requests import retry_delay
from ..llm.request_facts import request_fact_scope

_REQUEST_FIELDS = ("reported_model", "input_tokens", "output_tokens", "http_status", "request_id", "reasoning_tokens")


def safe_request_error(exc: BaseException) -> dict:
    """Keep a short gateway error code/class, not arbitrary response bodies."""
    response = getattr(exc, "response", None)
    result = {"error": type(exc).__name__}
    status = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
    if isinstance(status, int):
        result["http_status"] = status
    headers = getattr(response, "headers", {}) or {}
    for key in ("x-request-id", "request-id", "x-trace-id"):
        value = headers.get(key)
        if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:/-]{1,192}", value):
            result["response_request_id"] = value
            break
    try:
        content = getattr(response, "content", b"")
        payload = response.json() if 0 < len(content) <= 4096 else None
        error = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(error, dict):
            for source, target in (("message", "gateway_error_class"), ("code", "gateway_error_code")):
                value = error.get(source)
                if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,96}", value):
                    result[target] = value
    except Exception:
        pass
    return result


async def collect_chain_response(client, messages, *, system, metadata: dict, observe, physical_attempts: list,
                                 retry_transient: bool = True) -> str:
    """Return only a complete response, discarding text from failed attempts.

    Retry classification, count and delay cap are the actual normal-answer
    policy, rather than a second independent concurrency or timeout setting.
    Callers can retain their existing transient-failure lifecycle while still
    restarting streams after the configured wrapper has selected a backup.
    """
    from .loop import MODEL_RETRIES, MODEL_RETRY_MAX_WAIT_S
    from ..llm.waits import reasoning_model_wait

    attempt = 0
    while True:
        physical_attempt = len(physical_attempts) + 1
        for key in _REQUEST_FIELDS:
            metadata.pop(key, None)
        metadata.update(model_reported=False, think_stream_seen=False)
        text, chunk_count = "", 0
        try:
            with request_fact_scope(observe), reasoning_model_wait():
                async with aclosing(client.stream(messages, tools=None, system=system)) as chunks:
                    async for chunk in chunks:
                        text += chunk.text
                        chunk_count += 1
                        metadata["think_stream_seen"] |= bool(getattr(chunk, "think", ""))
        except Exception as exc:
            if getattr(exc, "fallback_retry", False):
                # The configured wrapper already selected a retry/backup.
                # Normal answering restarts this stream without spending a
                # generic transport retry or reclassifying the failed model.
                delay = getattr(exc, "delay_s", 0.0)
                retry = True
            else:
                delay = retry_delay(exc, attempt + 1)
                retry = retry_transient and delay is not None and attempt < MODEL_RETRIES and not getattr(exc, "fallback_exhausted", False)
                attempt += 1
            physical_attempts.append({"physical_attempt": physical_attempt, **metadata, **safe_request_error(exc),
                                      "status": "transport_error", "received_chunks": chunk_count,
                                      "partial_text_discarded": bool(text), "will_retry": retry,
                                      "retry_wait_s": min(delay, MODEL_RETRY_MAX_WAIT_S) if retry else None})
            if not retry:
                raise
            await asyncio.sleep(min(delay, MODEL_RETRY_MAX_WAIT_S))
            continue
        physical_attempts.append({"physical_attempt": physical_attempt, **metadata, "status": "complete", "received_chunks": chunk_count})
        return text


def retryable_failure(exc: BaseException) -> bool:
    """Classify transport failures without exposing provider messages."""
    import httpx
    from ..llm.fallback import AllChatModelsFailed

    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, AllChatModelsFailed):
            return exc.has_temporary_failure
        status = getattr(exc, "status_code", None)
        if status is None:
            status = getattr(getattr(exc, "response", None), "status_code", None)
        if isinstance(status, int):
            return status == 429 or 500 <= status <= 599
        if (getattr(exc, "kind", None) in {"timeout", "connection", "provider"}
                or isinstance(exc, (TimeoutError, ConnectionError, httpx.TransportError))
                or type(exc).__name__ in {"APITimeoutError", "APIConnectionError"}):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def sql_condition_scopes(sql: str) -> dict:
    """Recorded WHERE and projection-only CASE conditions of one saved SQL."""
    import sqlglot
    from sqlglot import exp
    try:
        tree = sqlglot.parse_one(sql)
    except (sqlglot.errors.SqlglotError, ValueError, TypeError):
        return {"query_where": None, "projections": [], "scope_available": False}
    where = tree.args.get("where")
    projections = []
    for output in tree.expressions if isinstance(tree, exp.Select) else []:
        body = output.this if isinstance(output, exp.Alias) else output
        conditions = [item.this.sql() for case in body.find_all(exp.Case) for item in case.args.get("ifs", [])]
        projections.append({"output_label": output.alias_or_name, "expression": body.sql(), "projection_only_conditions": conditions})
    return {"query_where": where.this.sql() if where else None, "projections": projections, "scope_available": True}
