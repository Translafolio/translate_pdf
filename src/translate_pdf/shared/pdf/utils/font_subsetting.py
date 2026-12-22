from pathlib import Path

import pymupdf

from ..model.constant import FONT_CHECK_DPI, FONT_CHECK_PAGE_COUNT
from ..model.pdf_validation_error import PdfValidationError
from .pdf_file import open_pdf, safe_pdf_errors


def can_subset_fonts(source: Path) -> bool:
    """Try out whether ``source`` looks the same with only the used parts of its fonts."""
    try:
        with safe_pdf_errors(), open_pdf(source) as document:
            pages = _pages_with_whole_fonts(document)
            # People can still type characters into a form that its text doesn't use.
            if not pages or document.is_form_pdf:
                return False
            checked = _spread(pages, FONT_CHECK_PAGE_COUNT)
            before = [_page_digest(document, number) for number in checked]
            document.subset_fonts()
            return before == [_page_digest(document, number) for number in checked]
    except PdfValidationError:
        return False


def _pages_with_whole_fonts(document: pymupdf.Document) -> list[int]:
    """List the pages with an embedded font whose name lacks a subset tag (``ABCDEF+``)."""
    return [
        number
        for number in range(document.page_count)
        if any(
            extension != "n/a" and name[6:7] != "+"
            for _, extension, _, name, *_ in document.get_page_fonts(number)
        )
    ]


def _spread(pages: list[int], count: int) -> list[int]:
    """Return at most ``count`` pages at even distances, with the first and the last."""
    if len(pages) <= count:
        return pages
    return [pages[index * (len(pages) - 1) // (count - 1)] for index in range(count)]


def _page_digest(document: pymupdf.Document, number: int) -> bytes:
    digest: bytes = document[number].get_pixmap(dpi=FONT_CHECK_DPI).digest
    return digest
