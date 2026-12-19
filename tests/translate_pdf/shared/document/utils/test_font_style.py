import pymupdf
import pytest

from translate_pdf.shared.document.utils.font_style import (
    is_bold_font,
    is_italic_font,
    is_variable_font,
)


@pytest.mark.parametrize(
    ("font", "flags", "expected"),
    [
        ("Times-Roman", 0, False),
        ("Times-Roman", pymupdf.TEXT_FONT_BOLD, True),
        ("Arial-BoldMT", 0, True),
        ("CMBX10", 0, True),
        ("CMSY10", pymupdf.TEXT_FONT_BOLD, False),
        ("Symbol", pymupdf.TEXT_FONT_BOLD, False),
    ],
)
def test_is_bold_font_reads_flags_and_names_but_not_symbol_fonts(
    font: str, flags: int, expected: bool
) -> None:
    assert is_bold_font(font, flags) is expected


@pytest.mark.parametrize(
    ("font", "flags", "expected"),
    [
        ("Times-Roman", 0, False),
        ("Times-Roman", pymupdf.TEXT_FONT_ITALIC, True),
        ("Arial-ItalicMT", 0, True),
        ("CMTI10", 0, True),
        ("CMMI10", pymupdf.TEXT_FONT_ITALIC, True),
        ("CMEX10", pymupdf.TEXT_FONT_ITALIC, False),
    ],
)
def test_is_italic_font_reads_flags_and_names_but_not_symbol_fonts(
    font: str, flags: int, expected: bool
) -> None:
    assert is_italic_font(font, flags) is expected


@pytest.mark.parametrize(
    ("font", "expected"),
    [("CMMI10", True), ("Cambria Math", True), ("Times-Roman", False)],
)
def test_is_variable_font_recognises_math_italic_fonts(
    font: str, expected: bool
) -> None:
    assert is_variable_font(font) is expected
