"""Bounded, classified stage retries for an idempotent knowledge update."""

from __future__ import annotations

from collections.abc import Callable
import math
import random
import time
from typing import TypeVar

from .publication_config import RetryConfig

T = TypeVar("T")


class UpdateBudgetExceeded(TimeoutError):
    """The update window or shared wall-clock/retry budget is exhausted."""


def retryable(error: BaseException) -> bool:
    """Classify documented transient transport/status codes without message parsing.

    Args:
        error (BaseException): Stage failure, possibly wrapping a driver exception.

    Returns:
        bool: True only for recognized temporary failures. Auth, permission,
            configuration, validation and unknown errors fail without retry.
    """
    seen: set[int] = set()
    while id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, BaseExceptionGroup):
            return bool(error.exceptions) and all(retryable(item) for item in error.exceptions)
        if isinstance(error, (UpdateBudgetExceeded, ValueError, TypeError, PermissionError, KeyError)):
            return False
        status = getattr(error, "status_code", None)
        if status is None:
            status = getattr(getattr(error, "response", None), "status_code", None)
        if status is not None:
            return status in {408, 425, 429, 500, 502, 503, 504}
        code = getattr(error, "pgcode", None) or getattr(error, "sqlstate", None)
        if isinstance(code, str):
            return code.startswith("08") or code in {"40001", "40P01", "53300", "57P01", "57P02", "57P03"}
        sqlite_code = getattr(error, "sqlite_errorcode", None)
        if sqlite_code is not None:
            return isinstance(sqlite_code, int) and sqlite_code & 0xff in {5, 6}
        driver_code = getattr(error.args[0], "code", None) if error.args else None
        if isinstance(driver_code, int):
            return driver_code in {3113, 3114, 3135, 12170, 12535}
        grpc_code = getattr(error, "code", None)
        if callable(grpc_code):
            status_name = getattr(grpc_code(), "name", None)
            if status_name is not None:
                return status_name in {"UNAVAILABLE", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED", "ABORTED"}
        if isinstance(error, (TimeoutError, ConnectionError)):
            return True
        # httpx has a distinct transport hierarchy; importing it does not open a client.
        import httpx

        if isinstance(error, (httpx.TimeoutException, httpx.NetworkError)):
            return True
        wrapped = getattr(error, "orig", None) or error.__cause__ or error.__context__
        if not isinstance(wrapped, BaseException):
            return False
        error = wrapped
    return False


def retry_source_read(action, check_cancelled):
    """Retry short-lived read failures. The action checks cancellation before each read."""
    def is_temporary(error):
        args = getattr(getattr(error, "orig", error), "args", ())
        return (getattr(error, "connection_invalidated", False)
                or bool(args and args[0] in (1205, 1213, 2006, 2013, 2055))
                or retryable(error))

    for delay in (0.25, 0.5, None):
        def retry(error):
            if delay is not None and is_temporary(error):
                raise error

        try:
            return action(retry)
        except Exception as error:
            if delay is None or not is_temporary(error):
                raise
            check_cancelled()
            time.sleep(delay)


class RetryBudget:
    """Own one update's cumulative retries and deadline across idempotent stages.

    Args:
        config (RetryConfig): Retry limit, delay, jitter and total duration.
        seconds_available (float): Remaining allowed business-window duration.
        event (Callable): Sanitized stage/attempt observer; must not receive secrets.
        clock (Callable): Monotonic clock, injectable for offline tests.
        sleep (Callable): Bounded delay, injectable for offline tests.
        uniform (Callable): Jitter generator, injectable for deterministic tests.
    """

    def __init__(self, config: RetryConfig, seconds_available: float, *,
                 event: Callable[[str, int, str], None] = lambda *_: None,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep,
                 uniform: Callable[[float, float], float] = random.uniform) -> None:
        if isinstance(seconds_available, bool) or not isinstance(seconds_available, (int, float)) or not math.isfinite(seconds_available) or seconds_available <= 0:
            raise ValueError("seconds_available must be finite and positive")
        self.config = config
        self.clock = clock
        self.sleep = sleep
        self.uniform = uniform
        self.event = event
        self.deadline = clock() + min(config.total_budget_seconds, seconds_available)
        self.retries = 0

    def check(self) -> None:
        """Reject starting another stage after the shared deadline."""
        if self.clock() >= self.deadline:
            raise UpdateBudgetExceeded("knowledge update window or total budget exhausted")

    def run(self, stage: str, action: Callable[[], T]) -> T:
        """Retry one idempotent action only for classified temporary failures.

        Args:
            stage (str): Nonsecret stage label persisted by the operation owner.
            action (Callable[[], T]): One stage; prepare stages must not write stores,
                and write stages must use the same already-validated input on retry.

        Returns:
            T: Completed stage output.

        Raises:
            UpdateBudgetExceeded: No remaining update time.
            Exception: Permanent failure or exhausted additional retry count.
        """
        while True:
            self.check()
            self.event(stage, self.retries, "running")
            try:
                result = action()
                self.check()
                self.event(stage, self.retries, "complete")
                return result
            except Exception as error:
                if not retryable(error) or self.retries >= self.config.max_retries:
                    self.event(stage, self.retries, "failed")
                    raise
                delay = min(self.config.max_delay_seconds, self.config.initial_delay_seconds * 2 ** self.retries)
                delay = min(self.config.max_delay_seconds, delay * self.uniform(
                    1 - self.config.jitter_fraction, 1 + self.config.jitter_fraction))
                if self.clock() + delay >= self.deadline:
                    self.event(stage, self.retries, "budget-exhausted")
                    raise UpdateBudgetExceeded("retry would exceed knowledge update window or budget") from error
                self.retries += 1
                self.event(stage, self.retries, "retrying")
                self.sleep(delay)
