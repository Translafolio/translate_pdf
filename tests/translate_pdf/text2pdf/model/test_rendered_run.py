from translate_pdf.ocr2pdf.model.metadata import BoundingBox, Ocr2PdfMetadata
from translate_pdf.shared.litellm.utils.token_usage import empty_token_usage
from translate_pdf.text2pdf.model.rendered_run import RenderedRun
from translate_pdf.text2pdf.model.run_page_selection import RunPageSelection
from translate_pdf.translate.model.metadata import (
    TextTranslationMetadata,
    TranslatedPageMetadata,
    TranslatedTextMetadata,
    TranslationMetadata,
)


def _translation(*pages: int) -> TranslationMetadata:
    span = TranslatedTextMetadata(
        TextTranslationMetadata("hi", "hola"), None, "9px", BoundingBox(1, 2, 3, 4)
    )
    return TranslationMetadata(
        "model", "eng", "spa", 0.0, True, "OK", [], [], empty_token_usage(), 0, 0,
        [TranslatedPageMetadata(page, [span]) for page in pages],
    )


def test_step_page_only_of_translated_pages() -> None:
    ocr = Ocr2PdfMetadata(1, 2, "fake", 0.0, True, False, "OK", [], [], empty_token_usage(), [])
    run = RenderedRun(7, "ab", False, RunPageSelection((4, 6, 8)), ocr, _translation(1, 3))

    assert run.step_page(4) == 1
    assert run.step_page(8) == 3
    assert run.step_page(6) is None
    assert run.step_page(5) is None
