"""Retain a rule read's cause for an in-process caller without changing tool rows.

The ordinary MCP failure payload remains stable. An optional caller-local
observer keeps the original failure only for the duration of that call; provider
text is never added to the model-facing result or to a log.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class RuleFailure:
    stage: str
    error: Exception


_OBSERVER: ContextVar[list[RuleFailure] | None] = ContextVar("rule_failure_observer", default=None)


@contextmanager
def capture_rule_failures():
    failures: list[RuleFailure] = []
    token = _OBSERVER.set(failures)
    try:
        yield failures
    finally:
        _OBSERVER.reset(token)


def record_rule_failure(stage: str, error: Exception) -> None:
    failures = _OBSERVER.get()
    # A wrapper must not replace the more specific failure from the native read.
    if failures is not None and not failures:
        failures.append(RuleFailure(stage, error))
