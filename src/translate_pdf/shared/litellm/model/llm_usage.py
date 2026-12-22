"""Tokens that a processing step spent, by what the model was called for."""

from dataclasses import dataclass
from enum import StrEnum


class LlmPurpose(StrEnum):
    """What a model is called for, which tells the settings that choose the model."""

    OCR = "ocr"
    TRANSLATION = "translation"
    LAYOUT = "layout"
    FONT_SELECTION = "font_selection"


@dataclass(frozen=True)
class LlmUsage:
    """Tokens of all calls for one purpose, failed and repeated ones included.

    Attributes:
        purpose: What the model was called for.
        prompt_tokens: Input tokens that the provider reported.
        completion_tokens: Output tokens that the provider reported.
        calls: Requests that the provider answered.
        reported_calls: How many of these answers stated their tokens. With fewer
            than ``calls``, the token counts are too low.
    """

    purpose: LlmPurpose
    prompt_tokens: int
    completion_tokens: int
    calls: int
    reported_calls: int
