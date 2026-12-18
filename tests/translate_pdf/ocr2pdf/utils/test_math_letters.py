import pytest

from translate_pdf.ocr2pdf.utils.math_letters import _styled_letter, read_math_letters


@pytest.mark.parametrize(
    ("font", "text", "expected"),
    [
        ("MSBM10", "R", "\u211d"),
        ("MSBM10", "A", "\U0001d538"),
        ("CMSY10", "B", "\u212c"),
        ("CMSY10", "A", "\U0001d49c"),
        ("EUFM10", "C", "\u212d"),
        ("EUFM10", "A", "\U0001d504"),
    ],
)
def test_read_math_letters_uses_the_alphabet_of_the_symbol_font(
    font: str, text: str, expected: str
) -> None:
    assert read_math_letters(text, font) == expected


def test_read_math_letters_keeps_other_characters_of_a_symbol_font() -> None:
    assert read_math_letters("a1R", "MSBM10") == "a1\u211d"


def test_read_math_letters_leaves_text_of_ordinary_fonts_alone() -> None:
    assert read_math_letters("ABC", "Times-Roman") == "ABC"


def test_styled_letter_keeps_the_letter_when_no_alphabet_has_it() -> None:
    assert _styled_letter("A", "NO-SUCH-ALPHABET") == "A"
