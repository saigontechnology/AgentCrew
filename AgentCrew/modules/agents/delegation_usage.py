"""Task-local sink for rolling delegated agent usage into a turn total."""

from __future__ import annotations

import threading
from contextvars import ContextVar, Token

from AgentCrew.modules.llm.token_usage import TokenUsage


class _DelegatedUsageSink:
    """Lock-protected collector shared by parallel delegate tasks."""

    def __init__(self) -> None:
        self._records: list[tuple[TokenUsage, float]] = []
        self._lock = threading.Lock()

    def append(self, usage: TokenUsage, cost: float) -> None:
        with self._lock:
            self._records.append((usage, cost))

    def drain(self) -> list[tuple[TokenUsage, float]]:
        with self._lock:
            records = self._records
            self._records = []
            return records


_delegated_usage_sink: ContextVar[_DelegatedUsageSink | None] = ContextVar(
    "delegated_usage_sink", default=None
)


def bind_delegated_usage() -> Token[_DelegatedUsageSink | None] | None:
    """Bind a sink for this task if one is not already bound.

    Recursive stream and task frames share the outer sink. Only the frame that
    bound it should reset the returned token.
    """
    if _delegated_usage_sink.get() is not None:
        return None
    return _delegated_usage_sink.set(_DelegatedUsageSink())


def reset_delegated_usage(token: Token[_DelegatedUsageSink | None] | None) -> None:
    """Reset a binding created by :func:`bind_delegated_usage`."""
    if token is not None:
        _delegated_usage_sink.reset(token)


def record_delegated_usage(usage: TokenUsage, cost: float) -> None:
    """Append one completed delegate run. No-op when no sink is bound."""
    sink = _delegated_usage_sink.get()
    if sink is None:
        return
    sink.append(usage, cost)


def drain_delegated_usage(token_usage: TokenUsage) -> TokenUsage:
    """Fold recorded runs into ``token_usage`` and clear the sink.

    A second drain in the same turn adds nothing. Returns ``token_usage``
    unchanged when no sink is bound or the sink is empty.
    """
    sink = _delegated_usage_sink.get()
    if sink is None:
        return token_usage
    records = sink.drain()
    rolled = token_usage
    for usage, cost in records:
        rolled = rolled.add_delegated(usage, cost)
    return rolled
