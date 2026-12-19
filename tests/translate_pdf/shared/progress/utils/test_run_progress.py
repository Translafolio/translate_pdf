import pytest

from translate_pdf.shared.progress.model.run_event import (
    RunEvent,
    RunEventKind,
    RunStep,
)
from translate_pdf.shared.progress.utils.run_progress import (
    StepProgress,
    report_event,
    use_event_listener,
)


def _event(
    kind: RunEventKind,
    completed_pages: int,
    cached_pages: int,
    *,
    page: int | None = None,
    error_type: str | None = None,
) -> RunEvent:
    return RunEvent(
        kind=kind,
        run_id=7,
        step=RunStep.OCR,
        page=page,
        completed_pages=completed_pages,
        cached_pages=cached_pages,
        total_pages=3,
        error_type=error_type,
    )


def test_a_step_reports_its_page_counts_in_order() -> None:
    events: list[RunEvent] = []
    progress = StepProgress(7, RunStep.OCR)

    with use_event_listener(events.append):
        progress.start(3, cached_pages=1)
        progress.complete_page(2)
        progress.complete_page(3, cached=True)
        progress.complete()

    assert events == [
        _event(RunEventKind.STEP_STARTED, 1, 1),
        _event(RunEventKind.PAGE_COMPLETED, 2, 1, page=2),
        _event(RunEventKind.PAGE_COMPLETED, 3, 2, page=3),
        _event(RunEventKind.STEP_COMPLETED, 3, 2),
    ]


def test_a_failed_step_reports_the_error_type_without_its_message() -> None:
    events: list[RunEvent] = []
    progress = StepProgress(7, RunStep.OCR)

    with use_event_listener(events.append):
        progress.start(3)
        progress.fail(ValueError("text of the document"))

    assert events[-1] == _event(RunEventKind.STEP_FAILED, 0, 0, error_type="ValueError")
    assert "text of the document" not in repr(events)


def test_events_reach_only_the_listener_of_the_current_context() -> None:
    outer: list[RunEvent] = []
    inner: list[RunEvent] = []
    event = RunEvent(RunEventKind.CACHE_HIT)

    report_event(event)
    with use_event_listener(outer.append):
        with pytest.raises(RuntimeError), use_event_listener(inner.append):
            report_event(event)
            raise RuntimeError("stop")
        report_event(event)
        with use_event_listener(None):
            report_event(event)
    report_event(event)

    assert inner == [event]
    assert outer == [event]
