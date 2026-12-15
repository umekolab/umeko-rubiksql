"""Diagnostic ChatClient preserves saved timeout, thinking and wire settings."""
from __future__ import annotations

import time
from contextlib import aclosing

from ..hb.llm import ChatClient
from ..ids import new_id
from ..llm.public_errors import model_error_message
from ..llm.request_facts import endpoint_identity, request_fact_scope
from ..storage.db import now_iso


def explanation_error(exc):
    return model_error_message(exc, unknown_message="诊断解释暂时不可用")


def standalone_client(models, model_id, timeout=None):
    raw = models._raw_chat_client(model_id)
    return ChatClient(raw.spec, wire=raw.wire)


def _recorded_model_failure(model, facts):
    """Only explicit provider failures for this configured endpoint count.

    A historical run can contain both a failed primary and a successful fallback
    with the same requested model name. Match the endpoint as well, and do not
    assume ordering or infer failure from an unfinished/unknown status.
    """
    failed = succeeded = False
    endpoint = endpoint_identity(model.base_url).rstrip("/")
    for row in facts.get("model_requests") or []:
        if not isinstance(row, dict):
            continue
        physical = row.get("physical_requests")
        for request in physical if isinstance(physical, list) and physical else [row]:
            if not isinstance(request, dict):
                continue
            recorded_endpoint = request.get("endpoint")
            same_endpoint = isinstance(recorded_endpoint, str) and (recorded_endpoint.rstrip("/") == endpoint or recorded_endpoint.startswith(endpoint + "/"))
            if not same_endpoint or request.get("requested_model", request.get("model")) != model.model:
                continue
            status = request.get("http_status")
            failed |= bool(request.get("error")) or (isinstance(status, int) and status >= 400)
            succeeded |= request.get("completed") is True and not request.get("error") and (status is None or isinstance(status, int) and status < 400)
    return failed and not succeeded


def diagnosis_client(models, facts, requests, persist=None, on_fallback=None):
    """Use today's default and its configured fallbacks, never the run's model.

    Each real selected client keeps its own request timing/model identity. The
    existing fallback policy handles transport failures and cooldowns; no model
    discovery requests, time limit or settings changes are added.
    """
    from ..errors import ValidationError
    from ..llm.fallback import ChatFallbackClient

    model = models.default_chat()
    if model is None:
        raise ValidationError("未配置默认聊天模型")
    def factory(model_id):
        return TimedClient(standalone_client(models, model_id), model_id, "diagnosis_agent", requests, persist)
    fallback_ids = getattr(model, "fallback_ids", []) if getattr(model, "fallback_enabled", False) else []
    if not fallback_ids:
        return factory(model.id)
    client = ChatFallbackClient(model.id, fallback_ids, factory, cooldown=getattr(models, "_fallback_cooldown", None))
    if on_fallback:
        client.set_on_fallback(on_fallback)
    if _recorded_model_failure(model, facts):
        # The failed historical endpoint is skipped for this diagnosis only;
        # do not mark a global cooldown from an old run or edit model settings.
        client._select(model.id, "本次诊断记录中该模型的请求失败", cooldown=False)
    return client


class TimedClient:
    def __init__(self, client, model_id, purpose, requests, persist=None):
        self.client, self.model_id, self.purpose, self.requests = client, model_id, purpose, requests
        self.persist = persist

    async def stream(self, messages, *, tools, system, tool_choice=None):
        spec = self.client.spec
        record = {"id": new_id(), "purpose": self.purpose, "model": spec.model, "requested_model": spec.model,
                  "model_id": self.model_id, "endpoint": endpoint_identity(spec.base_url), "sent_at": now_iso(),
                  "first_token_at": None, "ttft_seconds": None, "input_tokens": None, "output_tokens": None,
                  "error": None, "model_reported": False}
        self.requests.append(record)
        if tool_choice is not None:
            record["tool_choice"] = tool_choice
        start = time.perf_counter()
        def observe(kind, data):
            if kind != "fact.model_request":
                return
            # Reuse the transport's existing physical-request observation. This
            # includes response model and status before ChatChunk normalization.
            record.setdefault("physical_requests", []).append(dict(data))
            for key in ("model", "model_reported", "http_status", "request_id"):
                if key in data:
                    record[key] = data[key]
        try:
            with request_fact_scope(observe):
                options = {"tool_choice": tool_choice} if tool_choice is not None else {}
                async with aclosing(self.client.stream(messages, tools=tools, system=system, **options)) as stream:
                    async for chunk in stream:
                        if (chunk.text or chunk.think or chunk.tool_calls) and record["first_token_at"] is None:
                            record.update(first_token_at=now_iso(), ttft_seconds=time.perf_counter() - start)
                        if chunk.usage:
                            record.update(input_tokens=chunk.usage.get("prompt_tokens"), output_tokens=chunk.usage.get("completion_tokens"))
                        yield chunk
            record["completed"] = True
        except BaseException as exc:
            record.update(error=type(exc).__name__, completed=False)
            raise
        finally:
            record.update(ended_at=now_iso(), elapsed_seconds=time.perf_counter() - start)
            transport = self.client._transport
            if getattr(transport, "http_status", None) is not None:
                record["http_status"] = transport.http_status
            if getattr(transport, "reported_model", None):
                record.update(model=transport.reported_model, model_reported=True)
            if self.persist:
                self.persist(record)


async def explain(svc, run_id, body):
    from ..diagnosis_agent import explain as agent_explain
    return await agent_explain(svc, body, run_id)
