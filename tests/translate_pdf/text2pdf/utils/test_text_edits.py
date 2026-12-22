import pytest

from translate_pdf.ocr2pdf.model.metadata import (
    BoundingBox,
    Ocr2PdfMetadata,
    PageMetadata,
    TextMetadata,
)
from translate_pdf.shared.litellm.utils.token_usage import empty_token_usage
from translate_pdf.text2pdf.utils.text_edits import (
    apply_text_edits,
    keep_pages,
    remove_marks,
)
from translate_pdf.translate.model.metadata import (
    TextTranslationMetadata,
    TranslatedPageMetadata,
    TranslatedTextMetadata,
    TranslationMetadata,
)

_BOX = BoundingBox(1, 2, 3, 4)


def _span(source: str, translation: str, warning: str | None = None) -> TranslatedTextMetadata:
    return TranslatedTextMetadata(
        TextTranslationMetadata(source, translation, warning), None, "9px", _BOX
    )


def _translation(*pages: TranslatedPageMetadata) -> TranslationMetadata:
    return TranslationMetadata(
        "model", "eng", "spa", 0.0, True, "OK", [], [], empty_token_usage(), 0, 0, list(pages)
    )


def test_apply_text_edits_replaces_only_edited_spans_and_their_warning() -> None:
    translation = _translation(
        TranslatedPageMetadata(1, [_span("Hello", "Hola"), _span("Bye", "Adiós", "long")]),
        TranslatedPageMetadata(2, [_span("Yes", "Sí")]),
    )

    edited = apply_text_edits(translation, {(1, 1): "Chao"})

    assert edited.data[0].text[0] == translation.data[0].text[0]
    assert edited.data[0].text[1].translation == TextTranslationMetadata("Bye", "Chao", None)
    assert edited.data[1] == translation.data[1]
    assert translation.data[0].text[1].translation.translation == "Adiós"


def test_apply_text_edits_refuses_unknown_spans() -> None:
    translation = _translation(TranslatedPageMetadata(1, [_span("Hello", "Hola")]))

    with pytest.raises(ValueError, match="do not exist: 2"):
        apply_text_edits(translation, {(1, 1): "x", (2, 0): "y"})


def test_remove_marks_leaves_the_text_as_it_reads() -> None:
    translation = _translation(
        TranslatedPageMetadata(1, [_span("H<sub>2</sub>O", "<b>Agua</b>", "long")])
    )

    plain = remove_marks(translation)

    assert plain.data[0].text[0].translation == TextTranslationMetadata("H2O", "Agua", "long")


def test_keep_pages_keeps_both_steps_pages() -> None:
    ocr = Ocr2PdfMetadata(
        1, 2, "fake", 0.0, True, False, "OK", [], [], empty_token_usage(),
        [PageMetadata(page, [TextMetadata("t", None, "9px", _BOX)]) for page in (1, 2, 3)],
    )
    translation = _translation(
        *(TranslatedPageMetadata(page, [_span("t", "t")]) for page in (1, 2, 3))
    )

    kept_ocr, kept_translation = keep_pages(ocr, translation, {1, 3})

    assert [page.page for page in kept_ocr.data] == [1, 3]
    assert [page.page for page in kept_translation.data] == [1, 3]
