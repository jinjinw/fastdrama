"""At most two retries per operation, shared by browser, CLI and services."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

MAX_RETRIES = 2
MAX_ATTEMPTS = 1 + MAX_RETRIES


def retry_limit(value: Any = None, *, default: int = MAX_RETRIES) -> int:
    """Read a retry count (not a total-attempt count) with a hard upper bound."""
    try:
        count = int(default if value is None else value)
    except (TypeError, ValueError):
        count = default
    return max(0, min(MAX_RETRIES, count))


def attempt_limit(value: Any = None, *, default: int = MAX_ATTEMPTS) -> int:
    """Read a total-attempt count; zero retries means one attempt."""
    try:
        count = int(default if value is None else value)
    except (TypeError, ValueError):
        count = default
    return max(1, min(MAX_ATTEMPTS, count))


class ExhaustedOperation:
    """Typed terminal boundary: callers must not grant a fresh retry budget."""

    retryable = False


class RetryExhaustedError(ExhaustedOperation, RuntimeError):
    """Do not let an outer repair loop restart an exhausted inner request."""

    def __init__(self, error: Exception, *, attempts: int):
        super().__init__(f"Request failed after {attempts} attempt(s): {error}")
        self.attempts = attempts


_REQUEST_BUDGET: ContextVar[RequestAttemptBudget | None] = ContextVar('shortdrama_request_budget', default=None)


class RequestAttemptBudget:
    """Share an HTTP-attempt ceiling across transport and JSON corrections."""

    def __init__(self, attempts: int = MAX_ATTEMPTS):
        self.limit = attempt_limit(attempts)
        self.used = 0

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)

    def consume(self) -> None:
        if not self.remaining:
            raise RetryExhaustedError(RuntimeError('LLM operation request budget exhausted'), attempts=self.used)
        self.used += 1

    @contextmanager
    def activate(self):
        token = _REQUEST_BUDGET.set(self)
        try:
            yield
        finally:
            _REQUEST_BUDGET.reset(token)


def active_request_budget() -> RequestAttemptBudget | None:
    return _REQUEST_BUDGET.get()


def retries_exhausted(error: Exception) -> bool:
    """Inspect typed causes, never error-message keywords."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, ExhaustedOperation):
            return True
        seen.add(id(current))
        current = current.__cause__
    return False


def request_attempts(response: dict[str, Any]) -> int:
    """HTTP attempts already spent, including a successful retry."""
    metrics = response.get('_shortdrama_request_metrics') or {}
    return attempt_limit(metrics.get('attempts'), default=1)
