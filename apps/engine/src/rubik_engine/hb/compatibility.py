"""Parameter ownership and one compatibility decision for both model transports."""
from __future__ import annotations

from typing import Any

from rubiksql_hb.openai_compat import decide_parameter_retry, parse_parameter_error


class RequestBody(dict):
    """Wire fields plus local-only provenance, never serialized into the request."""

    def __init__(self, body, *, engine_parameters=None):
        super().__init__(body)
        self.engine_parameters = dict(engine_parameters or {})


def parameter_sources(spec: Any, body: dict) -> tuple[dict, dict]:
    engine = dict(getattr(spec, "engine_parameters", {}) or {})
    engine.update(getattr(body, "engine_parameters", {}))
    admin = getattr(spec, "admin_extra_body", None)
    if admin is None:
        admin = {key: value for key, value in (getattr(spec, "extra_body", None) or {}).items() if key not in engine}
    for key, source in (("stream_options", "chat_protocol"), ("tool_choice", "feature_tool_choice")):
        if key in body and key not in admin:
            engine.setdefault(key, source)
    return dict(admin), {key: source for key, source in engine.items() if key in body and key not in admin}


def parameter_error(exc: BaseException):
    payload = getattr(exc, "body", None)
    response = getattr(exc, "response", None)
    if payload is None and response is not None:
        try:
            payload = response.json()
        except (ValueError, TypeError):
            pass
    return parse_parameter_error(getattr(exc, "status_code", None), payload, str(exc))


def parameter_retry(exc: BaseException, spec: Any, body: dict, *, retried=False):
    admin, engine = parameter_sources(spec, body)
    error = parameter_error(exc)
    if error is not None:
        # Only validated field names are retained; provider text and values are
        # never needed in a public explanation.
        exc.rejected_parameter_keys = error.parameters
        exc.admin_parameter_keys = tuple(key for key in error.parameters if key in admin)
    return decide_parameter_retry(body, error, program_fields=frozenset(engine), retried=retried)


def retry_body(body: dict, decision) -> RequestBody:
    sources = dict(getattr(body, "engine_parameters", {}))
    for old, new in decision.replaced.items():
        sources[new] = sources.pop(old, "output_budget")
    for name in decision.removed:
        sources.pop(name, None)
    return RequestBody(decision.payload, engine_parameters=sources)
