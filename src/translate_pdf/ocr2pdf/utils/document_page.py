"""Read a document page as paragraphs, headings, cells and formulas."""

import pymupdf

from ..model.constant import (
    DOCUMENT_MINIMUM_NATIVE_CHARACTERS,
    DOCUMENT_SCAN_COVERAGE,
)
from ..model.layout_box import LayoutBox
from ..model.metadata import TextSpan
from ..model.ocr_result import OcrResult
from .document_blocks import build_document_blocks
from .text_fragments import ocr_fragments, read_native_fragments


def has_own_text(page: pymupdf.Page) -> bool:
    """Return whether a page can be read without OCR.

    A scan may hold a stamp or page number as text, so a page with little text of its
    own must not be covered by one picture.
    """
    text = page.get_text(flags=pymupdf.TEXTFLAGS_TEXT)
    count = sum(not character.isspace() for character in text)
    if not count or count >= DOCUMENT_MINIMUM_NATIVE_CHARACTERS:
        return count > 0
    covered = max(
        (
            (pymupdf.Rect(image["bbox"]) & page.rect).get_area()
            for image in page.get_image_info()
        ),
        default=0.0,
    )
    return covered < page.rect.get_area() * DOCUMENT_SCAN_COVERAGE


def read_document_page(
    page: pymupdf.Page,
    boxes: list[LayoutBox],
    recognized: list[list[TextSpan]] | None = None,
) -> OcrResult:
    """Return the text blocks of a page, from OCR lines when ``recognized`` is given."""
    if recognized is None:
        blocks = build_document_blocks(boxes, read_native_fragments(page), scripts=True)
    else:
        blocks = build_document_blocks(boxes, ocr_fragments(recognized), scripts=False)
    return OcrResult(
        page_number=page.number + 1,
        text="".join(f"{block.text}\n" for block in blocks),
        metadata=blocks,
        ocr_attempted=recognized is not None,
    )
