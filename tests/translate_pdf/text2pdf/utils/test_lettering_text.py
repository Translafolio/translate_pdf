import pytest

from translate_pdf.text2pdf.utils.lettering_text import (
    lettering_line_height,
    reflow_lines,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("one\ntwo\nthree", "one two three"),
        ("  one  \n\n\n  two ", "one\ntwo"),
        ("first\n\nsecond line\nthird", "first\nsecond line third"),
        ("What\n?!", "What?!"),
        ("Wait\n!!!\nreally", "Wait!!! really"),
        ("日本語の\n文章です", "日本語の文章です"),
        ("한국어\n문장", "한국어 문장"),
        ("English\n日本語", "English 日本語"),
        ("日本語\nEnglish", "日本語 English"),
        ("ｆｕｌｌ\nｗｉｄｔｈ", "ｆｕｌｌｗｉｄｔｈ"),
        ("", ""),
        ("  \n  ", ""),
    ],
)
def test_reflow_lines_joins_a_paragraph_the_way_its_script_is_written(
    text: str, expected: str
) -> None:
    assert reflow_lines(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello there", 1.2),
        ("Hello 日本", 1.2),
        ("12345", 1.2),
        ("こんにちは", None),
        ("日本 Hi", None),
    ],
)
def test_latin_text_keeps_the_requested_line_height_and_others_the_fonts(
    text: str, expected: float | None
) -> None:
    assert lettering_line_height(text, 1.2) == expected


def test_an_empty_line_made_by_mixed_line_endings_is_skipped() -> None:
    assert reflow_lines("one\n\rtwo") == "one two"
