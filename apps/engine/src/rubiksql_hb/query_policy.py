"""Product query policy: five registered reducers, with Python execution disabled.

The vendored HB 0.1.2.3 reads configuration through ConfigManager.snapshot.
Its final overrides layer lets the engine enforce process-local settings without
changing the shared HB home or permitting dashboard config edits to re-enable them.
"""
from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from typing import Any

ALLOWED_AGGREGATIONS = frozenset({"count", "min", "max", "sum", "avg"})
ALLOW_CODE_REDUCE = "heavenbase.query.allow_code_reduce"
ALLOW_PYTHON = "heavenbase.dashboard.assistant.run_python"
_OFF = {"heavenbase": {"query": {"allow_code_reduce": False},
                       "dashboard": {"assistant": {"run_python": False}}}}
_LOCK = threading.Lock()


def validate_query_spec(spec: Any) -> None:
    """Reject executable keys at any depth and any reducer outside the product contract.

    Inspect JSON-encoded containers too, before shape/field validation, so malformed
    or double-encoded input gets the same understandable refusal. Actual query
    shape validation remains with the existing adapter and HB.
    """
    pending = [spec]
    # Keep references too: ids of decoded temporary JSON objects can otherwise
    # be reused during this walk and accidentally look like a visited object.
    visited: dict[int, Any] = {}
    while pending:
        node = pending.pop()
        if isinstance(node, str):
            body = node.strip()
            if body[:1] in ("{", "[", '"'):
                try:
                    pending.append(json.loads(body))
                except (ValueError, RecursionError):
                    pass  # Not a JSON spec; the existing shape check will report it.
        elif isinstance(node, Mapping):
            if id(node) in visited:
                continue
            visited[id(node)] = node
            for key, value in node.items():
                name = str(key).strip().lower().lstrip("$")
                if name == "code_reduce":
                    raise ValueError("code_reduce is disabled; allowed aggregation operations: count, min, max, sum, avg")
                if name == "aggregate" and isinstance(value, Mapping):
                    for metric in value.values():
                        if not isinstance(metric, Mapping):
                            raise ValueError("each aggregate metric must contain one allowed operation: count, min, max, sum, avg")
                        if len(metric) != 1:
                            raise ValueError("each aggregate metric must contain exactly one operation: count, min, max, sum, avg")
                        op = next(iter(metric))
                        if str(op).strip().lower().removeprefix("$") not in ALLOWED_AGGREGATIONS:
                            raise ValueError(f"aggregation operation {op!r} is not allowed; use count, min, max, sum, avg")
                pending.append(value)
        elif isinstance(node, (list, tuple, set, frozenset)):
            if id(node) not in visited:
                visited[id(node)] = node
                pending.extend(node)


def disable_python_queries(config: Any = None) -> None:
    """Install the non-persisting off layer once, before the engine accepts requests.

    Pin the final snapshot layer, not ConfigManager.set (which persists). Preserve
    earlier overrides and pin our values last, including dashboard config writes.
    Fail startup if the packaged HB does not expose the expected API or readback.
    """
    if config is None:
        from heavenbase import DEFAULT_CONTEXT
        config = DEFAULT_CONTEXT.config
    from heavenbase.utils.config import dmerge

    with _LOCK:
        if not getattr(config.snapshot, "_rubik_python_disabled", False):
            snapshot = config.snapshot

            def protected_snapshot(overrides=None, policy=None, refresh=False):
                return snapshot(dmerge([overrides or {}, _OFF]), policy=policy, refresh=refresh)

            protected_snapshot._rubik_python_disabled = True
            config.snapshot = protected_snapshot
        for key in (ALLOW_CODE_REDUCE, ALLOW_PYTHON):
            if config.get(key, default=None) is not False:
                raise RuntimeError(f"engine refuses to start: {key} must be false")
