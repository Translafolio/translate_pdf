"""Version 1 SDK models of the text read from a PDF."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PageText:
    """The text of one page.

    Attributes:
        page: The 1-based page of the source PDF.
        text: Plain text in reading order, with a blank line between blocks. Empty
            when the page has no text.
    """

    page: int
    text: str


@dataclass(frozen=True)
class TextExtraction:
    """The text of the selected pages of a PDF.

    Attributes:
        pages: Every selected page, in page order.
        run_id: PostgreSQL processing run ID.
        cached_pages: How many of the pages had been read before.
    """

    pages: tuple[PageText, ...]
    run_id: int
    cached_pages: int
