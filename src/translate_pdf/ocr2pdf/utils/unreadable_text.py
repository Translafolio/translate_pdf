"""Replace characters of a read page that PostgreSQL text cannot hold."""

from dataclasses import replace

from ..model.constant import UNREADABLE_CHARACTER
from ..model.ocr_result import OcrResult

_NUL = "\0"


def replace_nul_characters(result: OcrResult) -> OcrResult:
    """Return a page with a visible mark for each NUL, which TeX fonts use as a code."""
    if _NUL not in result.text and all(_NUL not in span.text for span in result.metadata):
        return result
    return replace(
        result,
        text=result.text.replace(_NUL, UNREADABLE_CHARACTER),
        metadata=[
            replace(span, text=span.text.replace(_NUL, UNREADABLE_CHARACTER))
            for span in result.metadata
        ],
    )
