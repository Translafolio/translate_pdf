"""Context-local delivery of progress events to the SDK host."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token

from ...litellm.utils.token_usage import TokenUsageCollector
from ..model.run_event import RunEvent, RunEventKind, RunEventListener, RunStep

_active_listener: ContextVar[RunEventListener | None] = ContextVar(
    "translate_pdf_event_listener", default=None
)


@contextmanager
def use_event_listener(listener: RunEventListener | None) -> Iterator[None]:
    """Send the events of this context to a listener until the context exits."""
    token: Token[RunEventListener | None] = _active_listener.set(listener)
    try:
        yield
    finally:
        _active_listener.reset(token)


def report_event(event: RunEvent) -> None:
    """Deliver an event to the active listener, if there is one."""
    listener = _active_listener.get()
    if listener is not None:
        listener(event)


class StepProgress:
    """Count the pages of one step and report each change."""

    def __init__(
        self,
        run_id: int,
        step: RunStep,
        token_usage: TokenUsageCollector | None = None,
    ) -> None:
        """Describe the step; nothing is reported until it starts.

        ``token_usage`` counts the tokens of the step while it runs.
        """
        self._run_id = run_id
        self._step = step
        self._token_usage = token_usage or TokenUsageCollector()
        self._completed_pages = 0
        self._cached_pages = 0
        self._total_pages: int | None = None

    def start(self, total_pages: int, cached_pages: int = 0) -> None:
        """Report the step's page count and the pages already cached."""
        self._total_pages = total_pages
        self._completed_pages = cached_pages
        self._cached_pages = cached_pages
        self._report(RunEventKind.STEP_STARTED)

    def complete_page(self, page: int, *, cached: bool = False) -> None:
        """Report one finished page."""
        self._completed_pages += 1
        self._cached_pages += int(cached)
        self._report(RunEventKind.PAGE_COMPLETED, page=page)

    def complete(self) -> None:
        """Report that the step succeeded."""
        self._report(RunEventKind.STEP_COMPLETED)

    def fail(self, error: Exception, *, error_type: str | None = None) -> None:
        """Report that the step failed, naming only the error's type.

        Give the type of the original error when ``error`` wraps it.
        """
        self._report(
            RunEventKind.STEP_FAILED, error_type=error_type or type(error).__name__
        )

    def _report(
        self,
        kind: RunEventKind,
        *,
        page: int | None = None,
        error_type: str | None = None,
    ) -> None:
        report_event(
            RunEvent(
                kind=kind,
                run_id=self._run_id,
                step=self._step,
                page=page,
                completed_pages=self._completed_pages,
                cached_pages=self._cached_pages,
                total_pages=self._total_pages,
                error_type=error_type,
                token_usage=(
                    ()
                    if kind is RunEventKind.STEP_STARTED
                    else self._token_usage.llm_usage()
                ),
            )
        )
