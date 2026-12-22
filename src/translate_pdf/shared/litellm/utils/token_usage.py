from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from threading import Lock
from typing import Protocol, cast

from ..model.llm_usage import LlmPurpose, LlmUsage
from ..model.token_usage import TokenUsage, TokenUsageByPurpose


class CompletionUsage(Protocol):
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None


class CompletionResponse(Protocol):
    usage: CompletionUsage | None


_current_collector: ContextVar[TokenUsageCollector | None] = ContextVar(
    "current_token_usage_collector", default=None
)


def empty_token_usage() -> TokenUsage:
    return {
        "promptTokens": 0,
        "completionTokens": 0,
        "totalTokens": 0,
        "calls": 0,
        "reportedCalls": 0,
    }


def merge_token_usage(first: TokenUsage, second: TokenUsage) -> TokenUsage:
    return {
        "promptTokens": first["promptTokens"] + second["promptTokens"],
        "completionTokens": first["completionTokens"] + second["completionTokens"],
        "totalTokens": first["totalTokens"] + second["totalTokens"],
        "calls": first["calls"] + second["calls"],
        "reportedCalls": first["reportedCalls"] + second["reportedCalls"],
    }


def parse_token_usage(value: object | None) -> TokenUsage:
    if value is None:
        return empty_token_usage()
    if not isinstance(value, dict):
        raise TypeError("Stored token usage must be an object")
    usage = cast(dict[str, object], value)
    return {
        "promptTokens": _read_token_count(usage, "promptTokens"),
        "completionTokens": _read_token_count(usage, "completionTokens"),
        "totalTokens": _read_token_count(usage, "totalTokens"),
        "calls": _read_token_count(usage, "calls"),
        "reportedCalls": _read_token_count(usage, "reportedCalls"),
    }


def _read_token_count(usage: dict[str, object], name: str) -> int:
    count = usage.get(name, 0)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise TypeError(
            f"Stored token usage field {name} must be a non-negative integer"
        )
    return count


class TokenUsageCollector:
    def __init__(self) -> None:
        self._usage: TokenUsageByPurpose = {}
        self._lock = Lock()

    def record_response(
        self, usage: CompletionUsage | None, purpose: LlmPurpose | None = None
    ) -> None:
        if usage is None:
            self.add(
                {
                    "promptTokens": 0,
                    "completionTokens": 0,
                    "totalTokens": 0,
                    "calls": 1,
                    "reportedCalls": 0,
                },
                purpose,
            )
            return

        prompt_tokens = usage.prompt_tokens or 0
        completion_tokens = usage.completion_tokens or 0
        total_tokens = usage.total_tokens
        has_usage = any(
            value is not None
            for value in (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens,
            )
        )
        self.add(
            {
                "promptTokens": prompt_tokens,
                "completionTokens": completion_tokens,
                "totalTokens": (
                    total_tokens
                    if total_tokens is not None
                    else prompt_tokens + completion_tokens
                ),
                "calls": 1,
                "reportedCalls": int(has_usage),
            },
            purpose,
        )

    def add(self, usage: TokenUsage, purpose: LlmPurpose | None = None) -> None:
        with self._lock:
            self._usage[purpose] = merge_token_usage(
                self._usage.get(purpose, empty_token_usage()), usage
            )

    def add_all(self, usage: Mapping[LlmPurpose | None, TokenUsage]) -> None:
        """Add what another collector counted, such as that of a worker process."""
        for purpose, purpose_usage in usage.items():
            self.add(purpose_usage, purpose)

    def snapshot(self) -> TokenUsage:
        """Return the usage of all calls together."""
        total = empty_token_usage()
        for usage in self.by_purpose().values():
            total = merge_token_usage(total, usage)
        return total

    def by_purpose(self) -> TokenUsageByPurpose:
        """Return a copy of the usage of each purpose that called a model."""
        with self._lock:
            return dict(self._usage)

    def llm_usage(self) -> tuple[LlmUsage, ...]:
        """Return the usage of each purpose for progress events."""
        usage = self.by_purpose()
        return tuple(
            LlmUsage(
                purpose=purpose,
                prompt_tokens=usage[purpose]["promptTokens"],
                completion_tokens=usage[purpose]["completionTokens"],
                calls=usage[purpose]["calls"],
                reported_calls=usage[purpose]["reportedCalls"],
            )
            for purpose in LlmPurpose
            if purpose in usage
        )


def record_completion_usage(
    usage: CompletionUsage | None, purpose: LlmPurpose | None = None
) -> None:
    collector = _current_collector.get()
    if collector is not None:
        collector.record_response(usage, purpose)


@contextmanager
def track_token_usage(
    collector: TokenUsageCollector | None = None,
) -> Iterator[TokenUsageCollector]:
    active_collector = collector or TokenUsageCollector()
    context_token: Token[TokenUsageCollector | None] = _current_collector.set(
        active_collector
    )
    try:
        yield active_collector
    finally:
        _current_collector.reset(context_token)
