from translate_pdf.ocr2pdf.model.metadata import BoundingBox, TextMetadata
from translate_pdf.ocr2pdf.model.ocr_result import OcrResult
from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.ocr2pdf.utils.glossary_correction import correct_page_glossary_terms

TERMS = ["エルバフ"]


def _span(text: str, kind: TextRegionKind | None = TextRegionKind.DIALOGUE) -> TextMetadata:
    return TextMetadata(text, None, "12px", BoundingBox(0, 0, 10, 10), kind)


def test_corrects_regions_and_page_text() -> None:
    result = OcrResult(
        1,
        "工ルバフへ\nエルパフ!!\n",
        [_span("工ルバフへ"), _span("エルパフ!!", TextRegionKind.SOUND_EFFECT)],
        ocr_attempted=True,
    )

    corrected = correct_page_glossary_terms(result, TERMS)

    assert corrected.text == "エルバフへ\nエルパフ!!\n"
    assert [span.text for span in corrected.metadata] == ["エルバフへ", "エルパフ!!"]


def test_leaves_digital_and_fallback_text_unchanged() -> None:
    digital = OcrResult(1, "工ルバフ\n", [_span("工ルバフ")], ocr_attempted=False)
    fallback = OcrResult(
        1, "工ルバフ\n", [_span("工ルバフ")], ocr_attempted=True, native_fallback=True
    )

    assert correct_page_glossary_terms(digital, TERMS) is digital
    assert correct_page_glossary_terms(fallback, TERMS) is fallback


def test_returns_the_same_result_when_nothing_changes() -> None:
    result = OcrResult(1, "エルバフ\n", [_span("エルバフ")], ocr_attempted=True)
    empty = OcrResult(1, "", [], ocr_attempted=True)

    assert correct_page_glossary_terms(result, TERMS) is result
    assert correct_page_glossary_terms(result, []) is result
    assert correct_page_glossary_terms(empty, TERMS) is empty
