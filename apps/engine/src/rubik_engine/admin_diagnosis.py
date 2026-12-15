"""Persistent, secret-free observations of administrator tests (including drafts)."""
from __future__ import annotations

import inspect
import asyncio
import logging
import threading
import time
from contextvars import ContextVar
from functools import wraps
from urllib.parse import urlsplit

from .errors import NotFound
from .ids import new_id
from .llm.request_facts import endpoint_identity, request_fact_scope
from .sources.redact import redact
from .storage.db import dumps, loads, now_iso

_CURRENT = ContextVar("admin_test_diagnosis", default=None)
log = logging.getLogger(__name__)
_PRIVATE = {"config", "connection", "headers", "request_headers", "response_headers", "body", "request_body", "response_body", "extra_body", "messages", "prompt", "input", "inputs", "text", "content", "token", "access_token", "credentials", "dsn", "ca_pem", "private_key"}


def _secret_keys() -> frozenset[str]:
    """数据源注册表声明为秘密的全部连接键（api_key、client_key_pem、krb_keytab、token…）。"""
    from .sources import kinds

    return frozenset(f.key for kd in kinds.REGISTRY.values() for f in kd.fields if f.secret)


def safe_value(value, secrets=()):
    """Only diagnostic data, never request/form bodies or authentication fields."""
    if isinstance(value, dict):
        secret_keys = _secret_keys()
        return {str(k): safe_value(v, secrets) for k, v in value.items()
                if str(k).lower() not in _PRIVATE and str(k) not in secret_keys
                and not any(s in str(k).lower() for s in ("password", "passwd", "secret", "api_key", "authorization", "cookie", "keytab"))}
    if isinstance(value, (list, tuple)):
        return [safe_value(v, secrets) for v in value]
    return redact(value, secrets) if isinstance(value, str) else value


def error_category(error, result=None):
    result = result or {}
    if result.get("stage") == "config":
        return "configuration"
    if result.get("requested_dimension") is not None and result.get("actual_dimension") is not None and result["requested_dimension"] != result["actual_dimension"]:
        return "dimension_mismatch"
    text = str(error or "").lower()
    for category, terms in (
        ("authentication", ("authentication", "password", "access denied", "unauthorized", "401", "403", "口令", "认证", "ora-01017")),
        ("tls", ("certificate", "ssl", "tls", "证书")),
        ("dns", ("getaddrinfo", "name or service not known", "nodename", "解析")),
        ("timeout", ("timeout", "timed out", "超时")),
        ("connection", ("connection", "connect", "refused", "unreachable", "no route", "连接")),
        ("service", ("500", "502", "503", "504")),
    ):
        if any(term in text for term in terms):
            return category
    if result.get("supports_tools") is False and not result.get("ok"):
        return "tool_support"
    return "test_failed" if error or not result.get("ok", True) else None


def configure_test(endpoint, *, secrets=(), expected_dimension=None, model=None):
    current = _CURRENT.get()
    if current is not None:
        current.endpoint = endpoint_identity(endpoint)
        current.secrets = tuple(v for v in secrets if isinstance(v, str) and v)
        current.expected_dimension = expected_dimension
        current.model = model


class TestObservation:
    def __init__(self, db, kind, subject_id=None, *, source_id=None):
        self.db, self.kind, self.subject_id, self.source_id = db, kind, subject_id, source_id
        self.id, self.started_at, self.start = new_id(), now_iso(), time.perf_counter()
        self.endpoint, self.secrets, self.expected_dimension, self.model = None, (), None, None
        self.requests = []
        self.lock = threading.RLock()
        self.persisted_facts = None

    def emit(self, kind, data):
        try:
            self._emit(kind, data)
        except Exception as exc:
            # Observation failure cannot turn a physical request into a failure.
            log.warning("admin diagnosis observation unavailable: %s", type(exc).__name__)

    def _emit(self, kind, data):
        if kind in {"fact.model_request", "fact.embedding_request"}:
            with self.lock:
                record = {**data, "kind": "embedding" if kind == "fact.embedding_request" else "chat"}
                existing = next((index for index, item in enumerate(self.requests)
                                 if record.get("id") and item.get("id") == record["id"]), None)
                if existing is None:
                    self.requests.append(record)
                else:
                    self.requests[existing] = {**self.requests[existing], **record}
                if self.persisted_facts is not None:
                    # Concurrent discovery candidates may naturally finish after the
                    # original test returns. Preserve that boundary, without waiting
                    # for or cancelling them, and append to the same diagnosis.
                    self.persisted_facts["model_requests"] = safe_value(self.requests, self.secrets)
                    from .jobs.diagnosis import add_request_baselines
                    add_request_baselines(self.db, self.persisted_facts["model_requests"])
                    note = "部分并行探测请求在测试返回后结束；请求结束时间与测试结束时间分别保留"
                    if note not in self.persisted_facts["not_recorded"]:
                        self.persisted_facts["not_recorded"].append(note)
                    self.db.execute("UPDATE admin_diagnoses SET facts_json=? WHERE id=?", (dumps(self.persisted_facts), self.id))

    def finish(self, result):
        try:
            with self.lock:
                return self._finish(result)
        except Exception as exc:
            log.warning("admin diagnosis persistence unavailable: %s", type(exc).__name__)
            return result  # Preserve the original test response when observation fails.

    def _finish(self, result):
        ended_at, total = now_iso(), time.perf_counter() - self.start
        error = redact(str(result["error"]), self.secrets) if result.get("error") else None
        category = error_category(error, result)
        steps = []
        for i, step in enumerate(result.get("steps") or result.get("attempts") or []):
            measured = step.get("timing_recorded", True)
            ms = step.get("ms", step.get("elapsed_ms")) if measured else None
            status = step.get("status") if isinstance(step.get("status"), str) else None
            status = status or step.get("state") or ("done" if step.get("ok") else "failed")
            # Legacy probes mark a finished attempt as done even when it failed.
            # A discovery candidate never sent after a connection failure is not
            # an outstanding request and has no measured duration.
            step_error = step.get("error")
            if step_error or step.get("ok") is False and status in {"done", "completed", "success", "ok"}:
                status = "failed"
            if status in {"pending", "queued", "waiting"} and not result.get("ok") and category in {"connection", "dns", "timeout"}:
                status, ms, measured = "skipped_connection_failure", None, False
            key = step.get("key")
            key = key if isinstance(key, str) else f"attempt-{i + 1}"
            steps.append({"id": f"{self.id}-step-{i + 1}", "key": key,
                          "label": step.get("label") or step.get("name") or f"测试步骤 {i + 1}", "status": status,
                          "started_at": step.get("started_at"), "ended_at": step.get("ended_at"),
                          "seconds": ms / 1000 if isinstance(ms, (int, float)) else None,
                          "category": error_category(step.get("error") or step.get("detail"), {"ok": status in {"ok", "done", "success"}}),
                          "table": None, "error": step.get("error") or (step.get("detail") if status in {"error", "failed"} else None),
                          "timing_recorded": bool(measured and ms is not None)})
        # Whole test wall time is measured independently; physical attempt times can overlap.
        facts = {"id": self.id, "kind": self.kind, "subject_id": self.subject_id, "source_id": self.source_id,
                 "status": "done" if result.get("ok") else "failed", "started_at": self.started_at, "ended_at": ended_at,
                 "total_seconds": total, "active_seconds": total, "paused_seconds": 0, "steps": steps,
                 "model_requests": self.requests, "tables": [], "events": [], "reuse": {}, "baseline": None,
                 "not_recorded": ["测试步骤没有独立记录起止时间", "没有可比较的历史基线"],
                 "endpoint": self.endpoint, "model": self.model, "error": error, "error_category": category,
                 "tool_support": result.get("supports_tools"), "usage_reporting": result.get("reports_usage"),
                 "expected_dimension": result.get("requested_dimension", self.expected_dimension), "actual_dimension": result.get("actual_dimension")}
        if self.kind == "connection":
            config_only = result.get("stage") == "config"
            facts["steps"].insert(0, {"id": f"{self.id}-connection", "key": "config" if config_only else "connect_introspect", "label": "参数检查" if config_only else "连接与表范围检查（整体）",
                                     "status": facts["status"], "started_at": self.started_at, "ended_at": ended_at,
                                     "seconds": total, "category": category, "table": None, "error": error, "timing_recorded": True})
            facts["not_recorded"].append("驱动未独立分离 DNS、TLS、认证耗时时不能判断各自耗时")
        facts = safe_value(facts, self.secrets)
        if facts["model_requests"]:
            from .jobs.diagnosis import add_request_baselines
            add_request_baselines(self.db, facts["model_requests"])
        self.db.execute("INSERT INTO admin_diagnoses(id,kind,subject_id,source_id,started_at,ended_at,facts_json) VALUES (?,?,?,?,?,?,?)",
                        (self.id, self.kind, self.subject_id, self.source_id, self.started_at, ended_at, dumps(facts)))
        self.persisted_facts = facts
        return {**result, "diagnosis_id": self.id}


def observed_test(kind):
    """Wrap the original test once; discovery, retries and save decisions stay inside it."""
    def decorate(method):
        if inspect.iscoroutinefunction(method):
            @wraps(method)
            async def wrapped(self, model_id, override):
                from .concurrency.pools import save_in_pool
                from .runs.event_delivery import BufferedEventEmitter, event_buffer_bytes
                observation = TestObservation(self.db, kind, model_id)
                delivery = BufferedEventEmitter(None, observation.id, offload=True,
                    buffer_bytes=event_buffer_bytes(self.settings))

                def emit(kind, data):
                    try:
                        asyncio.get_running_loop()
                    except RuntimeError:
                        # Concurrent sync discovery already owns a worker. Its
                        # late facts keep the same observation after return.
                        observation.emit(kind, data)
                    else:
                        delivery.defer(observation.emit, kind, dict(data))

                # RequestFact invokes this at physical entry and after its
                # final fact, under local_model_wait. Even a late fact smaller
                # than the budget must commit before that producer finishes.
                emit.wait_capacity = delivery.flush_async
                token = _CURRENT.set(observation)
                try:
                    with request_fact_scope(emit):
                        try:
                            result = await method(self, model_id, override)
                        finally:
                            await delivery.flush_async()
                        # The existing serializer is captured by real late
                        # requests, with one bounded save task and producer
                        # capacity waits. No service registry retains it.
                        return await save_in_pool(observation.finish, result)
                finally:
                    _CURRENT.reset(token)
        else:
            @wraps(method)
            def wrapped(self, model_id, override):
                observation = TestObservation(self.db, kind, model_id)
                token = _CURRENT.set(observation)
                try:
                    with request_fact_scope(observation.emit):
                        return observation.finish(method(self, model_id, override))
                finally:
                    _CURRENT.reset(token)
        return wrapped
    return decorate


def get_facts(db, diagnosis_id):
    row = db.one("SELECT facts_json FROM admin_diagnoses WHERE id=?", (diagnosis_id,))
    if row is None:
        raise NotFound("测试诊断不存在")
    return loads(row["facts_json"])


def connection_endpoint(spec):
    connection = spec.connection
    # Local SQLite paths and connection strings are deliberately not persisted.
    host = str(connection.get("host") or "")
    if not host:
        return None
    parsed = urlsplit("//" + host)
    host = parsed.hostname or ""
    port = connection.get("port")
    return f"{host}:{int(port)}" if str(port).isdigit() else host
