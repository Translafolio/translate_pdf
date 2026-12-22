"""Replace machine translations with the ones a person wrote."""

from collections.abc import Mapping
from dataclasses import replace

from ...ocr2pdf.model.metadata import Ocr2PdfMetadata
from ...shared.document.utils.text_markup import plain_text
from ...translate.model.metadata import TranslatedPageMetadata, TranslationMetadata

type SpanKey = tuple[int, int]


def apply_text_edits(
    translation: TranslationMetadata, edits: Mapping[SpanKey, str]
) -> TranslationMetadata:
    """Return the translation with each edited span's text replaced.

    ``edits`` maps the 1-based page the steps read and the 0-based span index on that
    page to the new text.

    Raises:
        ValueError: If an edit names a span the translation does not have.
    """
    known = {
        (page.page, index) for page in translation.data for index in range(len(page.text))
    }
    unknown = edits.keys() - known
    if unknown:
        raise ValueError(f"Edits name spans that do not exist: {len(unknown)}")
    return replace(
        translation,
        data=[
            TranslatedPageMetadata(
                page=page.page,
                text=[
                    span
                    if (page.page, index) not in edits
                    else replace(
                        span,
                        translation=replace(
                            span.translation,
                            translation=edits[(page.page, index)],
                            warning=None,
                        ),
                    )
                    for index, span in enumerate(page.text)
                ],
            )
            for page in translation.data
        ],
    )


def remove_marks(translation: TranslationMetadata) -> TranslationMetadata:
    """Return the translation with its texts as they read on the page."""
    return replace(
        translation,
        data=[
            TranslatedPageMetadata(
                page=page.page,
                text=[
                    replace(
                        span,
                        translation=replace(
                            span.translation,
                            source_text=plain_text(span.translation.source_text),
                            translation=plain_text(span.translation.translation),
                        ),
                    )
                    for span in page.text
                ],
            )
            for page in translation.data
        ],
    )


def keep_pages(
    ocr: Ocr2PdfMetadata, translation: TranslationMetadata, pages: set[int]
) -> tuple[Ocr2PdfMetadata, TranslationMetadata]:
    """Return both steps' results with only the given pages, so only they are drawn."""
    return (
        replace(ocr, data=[page for page in ocr.data if page.page in pages]),
        replace(
            translation, data=[page for page in translation.data if page.page in pages]
        ),
    )
