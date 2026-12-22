from types import SimpleNamespace

import pytest

from translate_pdf.shared.litellm.model.llm_config import LlmConfig
from translate_pdf.shared.litellm.model.llm_usage import LlmPurpose, LlmUsage
from translate_pdf.shared.litellm.utils import completion
from translate_pdf.shared.litellm.utils.token_usage import (
    TokenUsageCollector,
    empty_token_usage,
    record_completion_usage,
    track_token_usage,
)


def _usage(prompt: int, answer: int, total: int | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_tokens=prompt, completion_tokens=answer, total_tokens=total
    )


def test_usage_is_counted_by_purpose_and_in_total() -> None:
    collector = TokenUsageCollector()
    collector.record_response(_usage(5, 1, 7), LlmPurpose.FONT_SELECTION)
    collector.record_response(_usage(10, 2), LlmPurpose.LAYOUT)
    collector.record_response(None, LlmPurpose.LAYOUT)
    collector.record_response(_usage(100, 20))

    assert collector.llm_usage() == (
        LlmUsage(LlmPurpose.LAYOUT, 10, 2, calls=2, reported_calls=1),
        LlmUsage(LlmPurpose.FONT_SELECTION, 5, 1, calls=1, reported_calls=1),
    )
    assert collector.snapshot() == {
        "promptTokens": 115,
        "completionTokens": 23,
        "totalTokens": 139,
        "calls": 4,
        "reportedCalls": 3,
    }


def test_a_collector_takes_over_what_a_worker_counted() -> None:
    worker, collector = TokenUsageCollector(), TokenUsageCollector()
    worker.record_response(_usage(1, 2), LlmPurpose.OCR)
    counted = worker.by_purpose()
    worker.record_response(_usage(1, 2), LlmPurpose.OCR)

    collector.add_all(counted)
    collector.add_all(counted)

    assert collector.llm_usage() == (LlmUsage(LlmPurpose.OCR, 2, 4, 2, 2),)


def test_a_collector_without_calls_reports_nothing() -> None:
    assert TokenUsageCollector().llm_usage() == ()
    assert TokenUsageCollector().snapshot() == empty_token_usage()


def test_usage_outside_of_a_tracked_step_is_dropped() -> None:
    record_completion_usage(_usage(1, 1), LlmPurpose.OCR)
    with track_token_usage() as collector:
        record_completion_usage(_usage(1, 1), LlmPurpose.OCR)

    assert collector.snapshot()["calls"] == 1


def test_a_completion_is_counted_under_its_purpose(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeModelResponse:
        usage = _usage(3, 4)

    monkeypatch.setattr(completion.litellm, "ModelResponse", FakeModelResponse)
    monkeypatch.setattr(completion.litellm, "completion", lambda **_: FakeModelResponse())

    with track_token_usage() as collector:
        completion.complete(
            LlmConfig("custom/model"),
            [],
            {"type": "json_object"},
            purpose=LlmPurpose.TRANSLATION,
        )

    assert collector.llm_usage() == (LlmUsage(LlmPurpose.TRANSLATION, 3, 4, 1, 1),)
