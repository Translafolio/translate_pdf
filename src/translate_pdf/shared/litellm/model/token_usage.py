from typing import TypedDict

from .llm_usage import LlmPurpose


class TokenUsage(TypedDict):
    promptTokens: int
    completionTokens: int
    totalTokens: int
    calls: int
    reportedCalls: int


# Calls outside of a processing step, such as those of a judge, have no purpose.
type TokenUsageByPurpose = dict[LlmPurpose | None, TokenUsage]
