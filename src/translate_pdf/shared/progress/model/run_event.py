"""Progress events reported while one document is processed."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from ...litellm.model.llm_usage import LlmUsage


class RunEventKind(StrEnum):
    """What happened in a run."""

    CACHE_HIT = "cache_hit"
    RUN_STARTED = "run_started"
    STEP_STARTED = "step_started"
    PAGE_COMPLETED = "page_completed"
    STEP_COMPLETED = "step_completed"
    STEP_FAILED = "step_failed"


class RunStep(StrEnum):
    """Processing steps, in the order they run."""

    OCR = "ocr2pdf"
    TRANSLATION = "translate"
    RENDERING = "text2pdf"


@dataclass(frozen=True)
class RunEvent:
    """One progress event, which never holds document text.

    Attributes:
        kind: What happened.
        run_id: PostgreSQL processing run ID, or null for a final PDF cache hit.
        step: The step the event belongs to, or null for run-level events.
        page: The 1-based page of the source PDF that was completed, on page events.
        completed_pages: Pages the step has finished so far, cached ones included.
            On a final PDF cache hit, the three counts are the pages of that PDF.
        cached_pages: How many of the completed pages came from the cache.
        total_pages: Pages the step has to process.
        error_type: Exception class name, on a failed step.
        token_usage: Tokens the step has spent so far, with one entry for each purpose
            that called a model, on page events and at the end of a step. Pages read
            in parallel may count before their own event. Cached pages add nothing.
    """

    kind: RunEventKind
    run_id: int | None = None
    step: RunStep | None = None
    page: int | None = None
    completed_pages: int | None = None
    cached_pages: int | None = None
    total_pages: int | None = None
    error_type: str | None = None
    token_usage: tuple[LlmUsage, ...] = ()


type RunEventListener = Callable[[RunEvent], None]
