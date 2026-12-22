import pytest

from translate_pdf.ocr2pdf.model.metadata import BoundingBox, TextMetadata
from translate_pdf.ocr2pdf.model.ocr_result import OcrResult
from translate_pdf.ocr2pdf.utils.unreadable_text import replace_nul_characters


def _result(text: str, *spans: str) -> OcrResult:
    box = BoundingBox(0, 0, 1, 1)
    return OcrResult(2, text, [TextMetadata(span, None, "9px", box) for span in spans], True)


def test_a_page_without_nul_characters_is_returned_as_it_is() -> None:
    result = _result("a\nb", "a", "b")

    assert replace_nul_characters(result) is result


@pytest.mark.parametrize("text", ["a\0b\nc", "other"])
def test_nul_characters_become_a_mark_in_the_text_and_its_spans(text: str) -> None:
    assert replace_nul_characters(_result(text, "a\0b", "c")) == _result(
        text.replace("\0", "\ufffd"), "a\ufffdb", "c"
    )
