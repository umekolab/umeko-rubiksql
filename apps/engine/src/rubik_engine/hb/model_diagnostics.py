"""Opt-in model shape counters and separately stored raw HTTP diagnostics."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from contextvars import ContextVar
from typing import Any

from ..storage.db import now_iso

CURRENT: ContextVar[Collector | None] = ContextVar("model_diagnostics", default=None)


class Collector:
    def __init__(self, run_id: str, step: int, retry: int) -> None:
        self.record: dict[str, Any] = {
            "run_id": run_id, "step": step, "retry": retry, "created_at": now_iso(),
            "request": {"wire": None, "served_model": None, "tools_sent": 0, "extra_body_keys": [], "messages": 0},
            "response": {"http_status": None, "content_type": None, "sse": False, "payloads": 0,
                         "unparsed_payloads": 0, "unparsed_top_keys": [], "payload_top_keys": {},
                         "choice_keys": {}, "body_keys": {}, "think_open_tag": False,
                         "think_close_tag": False, "finish_reasons": [], "usage_keys": []},
            "pipeline": {"think_chars": 0, "text_chars": 0, "tool_call_chunks": 0, "reasoning_events": 0},
            "error": None,
        }
        self._content_tail = ""
        self.raw: dict[str, Any] = {
            "method": "", "url": "", "request_headers": [], "request_body": b"",
            "response_status": None, "response_headers": [], "response_text": "",
        }
        self._raw_pieces: list[str] = []
        self._finish: Callable[[Collector], None] | None = None
        self._next_retry: Callable[[], int] | None = None

    def next_attempt(self, exc: BaseException | None = None) -> None:
        """Keep each physical fallback/retry request separately, including its failed response."""
        if self._finish is None or self._next_retry is None:
            return
        if exc is not None:
            self.record["error"] = type(exc).__name__
        finish, next_retry = self._finish, self._next_retry
        finish(self)
        self.__init__(self.record["run_id"], self.record["step"], next_retry())
        self._finish, self._next_retry = finish, next_retry

    def raw_request(self, request: Any) -> None:
        headers = [(name, "Bearer ***" if name.lower() == "authorization" else value)
                   for name, value in request.headers.multi_items()]
        self.raw.update(method=request.method, url=str(request.url), request_headers=headers, request_body=request.content)

    def raw_response(self, response: Any) -> None:
        self.raw.update(response_status=response.status_code, response_headers=response.headers.multi_items())

    def raw_text(self, piece: str) -> None:
        self._raw_pieces.append(piece)

    def request(self, wire: Any, body: dict, extra_body: dict | None) -> None:
        self.record["request"].update(wire=wire.to_json(), served_model=body.get("model"),
                                      tools_sent=len(body.get("tools") or []),
                                      extra_body_keys=sorted((extra_body or {}).keys()),
                                      messages=len(body.get("messages") or []))

    def response(self, status: int, content_type: str) -> None:
        # MIME tokens are useful; arbitrary parameters can carry URLs or secrets.
        media_type = content_type.split(";", 1)[0].strip()
        safe = bool(re.fullmatch(r"[A-Za-z0-9!#$&^_.+-]+/[A-Za-z0-9!#$&^_.+-]+", media_type))
        self.record["response"].update(http_status=status, sse="event-stream" in content_type, content_type=content_type if safe and
            re.fullmatch(r"[A-Za-z0-9!#$&^_.+\-/ ]+(?:;\s*charset=[A-Za-z0-9_-]+)?", content_type) else (media_type if safe else None))

    def parameter_attempt(self, spec: Any, body: dict, detail: dict) -> None:
        from .chat_wire import parameter_sources

        admin, engine = parameter_sources(spec, body)
        self.record["parameter_compatibility"] = {**detail, "admin_parameter_keys": sorted(admin),
                                                  "engine_parameters": engine}
        self.record["request"].update(served_model=body.get("model"), tools_sent=len(body.get("tools") or []),
                                      extra_body_keys=sorted((spec.extra_body or {}).keys()),
                                      messages=len(body.get("messages") or []))

    @staticmethod
    def _keys(counts: dict, value: dict) -> None:
        for key in value:
            counts[key] = counts.get(key, 0) + 1

    def payload(self, payload: Any, completion: dict | None) -> None:
        response = self.record["response"]
        response["payloads"] += 1
        if isinstance(payload, dict):
            self._keys(response["payload_top_keys"], payload)
        if completion is None:
            if isinstance(payload, dict) and isinstance(payload.get("usage"), dict):
                response["usage_keys"] = sorted(payload["usage"])
            return
        if isinstance(completion.get("usage"), dict):
            response["usage_keys"] = sorted(completion["usage"])
        choices = completion.get("choices") or []
        choice = choices[0] if choices else None
        if not isinstance(choice, dict):
            return
        self._keys(response["choice_keys"], choice)
        reason = choice.get("finish_reason")
        if isinstance(reason, str) and reason and reason not in response["finish_reasons"]:
            response["finish_reasons"].append(reason)
        body = choice.get("delta") if isinstance(choice.get("delta"), dict) else choice.get("message")
        if not isinstance(body, dict):
            return
        for key, value in body.items():
            stats = response["body_keys"].setdefault(key, {"nonempty": 0, "chars": 0})
            if value not in (None, "", [], {}):
                stats["nonempty"] += 1
                stats["chars"] += len(value) if isinstance(value, str) else len(json.dumps(value, ensure_ascii=False))
            if key == "content" and isinstance(value, str):
                joined = self._content_tail + value
                response["think_open_tag"] |= "<think>" in joined
                response["think_close_tag"] |= "</think>" in joined
                self._content_tail = joined[-7:]

    def unparsed(self, payload: Any) -> None:
        response = self.record["response"]
        response["unparsed_payloads"] += 1
        if isinstance(payload, dict):
            response["unparsed_top_keys"] = sorted(set(response["unparsed_top_keys"]) | payload.keys())

    def piece(self, piece: Any) -> None:
        pipeline = self.record["pipeline"]
        pipeline["think_chars"] += len(piece.think)
        pipeline["text_chars"] += len(piece.text)
        pipeline["tool_call_chunks"] += int(bool(piece.tool_calls))


class DiagnosticClient:
    """Wrap only enabled run calls, leaving ChatClient's public stream contract intact."""
    def __init__(self, client: Any, run_id: str, save: Callable[[dict], None] | None,
                 save_raw: Callable[[dict], None] | None = None) -> None:
        self.client, self.run_id, self.save = client, run_id, save
        self.save_raw = save_raw
        self.last_step = 0
        self._retries: dict[int, int] = {}

    def _next_retry(self, step: int, minimum: int = 0) -> int:
        value = max(minimum, self._retries.get(step, -1) + 1)
        self._retries[step] = value
        return value

    def _finish(self, collector: Collector) -> None:
        collector._content_tail = ""
        if self.save is not None:
            self.save(collector.record)
        if self.save_raw is not None and collector.raw["method"]:
            collector.raw["response_text"] = "".join(collector._raw_pieces)
            self.save_raw({**collector.raw, **{key: collector.record[key] for key in ("run_id", "step", "retry", "created_at")}})

    def stream(self, messages: list, *, tools: list | None, system: str | None) -> AsyncIterator[Any]:
        self.last_step += 1
        return self.attempt(messages, tools=tools, system=system, step=self.last_step, retry=0)

    async def attempt(self, messages: list, *, tools: list | None, system: str | None, step: int, retry: int) -> AsyncIterator[Any]:
        self.last_step = max(self.last_step, step)
        collector = Collector(self.run_id, step, self._next_retry(step, retry))
        collector._finish = self._finish
        collector._next_retry = lambda: self._next_retry(step)
        token = CURRENT.set(collector)
        try:
            async with aclosing(self.client.stream(messages, tools=tools, system=system)) as stream:
                async for chunk in stream:
                    yield chunk
        except BaseException as exc:
            code = getattr(exc, "code", None)
            collector.record["error"] = code if isinstance(code, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", code) else type(exc).__name__
            raise
        finally:
            CURRENT.reset(token)
            # Raw text stays separate from shape records and their existing logs.
            self._finish(collector)
