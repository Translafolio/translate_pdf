"""Correct near-misses of series glossary terms in an OCR page result."""

import logging
from collections.abc import Sequence
from dataclasses import replace

from ...shared.glossary.utils.term_correction import correct_glossary_terms
from ..model.metadata import TextMetadata
from ..model.ocr_result import OcrResult
from ..model.text_region_kind import TextRegionKind

logger = logging.getLogger(__name__)

# Decorative lettering holds no series names, and fuzzy matching could alter it.
_SKIPPED_KINDS = frozenset(
    {TextRegionKind.SOUND_EFFECT, TextRegionKind.LOGO, TextRegionKind.WATERMARK}
)


def correct_page_glossary_terms(result: OcrResult, terms: Sequence[str]) -> OcrResult:
    """Return ``result`` with near-miss glossary terms corrected in each region.

    The page text receives the same replacements as its regions. Only text read
    by OCR is corrected: a page's own digital text is exact, so a word one edit
    away from a term is a different word, not a misread.
    """
    if (
        not terms
        or not result.metadata
        or not result.ocr_attempted
        or result.native_fallback
    ):
        return result
    page_text = result.text
    spans: list[TextMetadata] = []
    corrections = 0
    for span in result.metadata:
        if span.kind in _SKIPPED_KINDS:
            spans.append(span)
            continue
        corrected, count = correct_glossary_terms(span.text, terms)
        if count:
            corrections += count
            page_text = page_text.replace(span.text, corrected, 1)
            span = replace(span, text=corrected)
        spans.append(span)
    if not corrections:
        return result
    logger.info(
        "OCR glossary terms corrected page: %s corrections: %s",
        result.page_number,
        corrections,
    )
    return replace(result, text=page_text, metadata=spans)
