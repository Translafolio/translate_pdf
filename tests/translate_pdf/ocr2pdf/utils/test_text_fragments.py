import pymupdf

from translate_pdf.ocr2pdf.model.metadata import TextSpan
from translate_pdf.ocr2pdf.utils.text_fragments import (
    ocr_fragments,
    read_glyphs,
    read_native_fragments,
)


def _page() -> pymupdf.Page:
    return pymupdf.open().new_page(width=300, height=300)


def test_read_glyphs_returns_each_character_with_its_style_and_baseline() -> None:
    page = _page()
    page.insert_text((50, 100), "Hi", fontname="helv", fontsize=10)

    glyphs = read_glyphs(page)

    assert [glyph.text for glyph in glyphs] == ["H", "i"]
    assert all(glyph.horizontal for glyph in glyphs)
    assert all(glyph.size == 10 for glyph in glyphs)
    assert all(abs(glyph.baseline - 100) < 0.5 for glyph in glyphs)
    assert glyphs[0].run == glyphs[1].run
    assert glyphs[0].bbox[0] < glyphs[1].bbox[0]


def test_read_glyphs_numbers_style_runs_and_blocks_apart() -> None:
    page = _page()
    page.insert_text((50, 100), "Hi", fontname="helv", fontsize=10)
    page.insert_text((50, 200), "Yo", fontname="hebo", fontsize=10)

    glyphs = read_glyphs(page)

    assert [glyph.text for glyph in glyphs] == ["H", "i", "Y", "o"]
    assert glyphs[1].run != glyphs[2].run
    assert glyphs[1].font != glyphs[2].font


def test_read_glyphs_marks_rotated_text_as_not_horizontal() -> None:
    page = _page()
    page.insert_text((100, 200), "Up", fontname="helv", fontsize=10, rotate=90)

    glyphs = read_glyphs(page)

    assert [glyph.text for glyph in glyphs] == ["U", "p"]
    assert not any(glyph.horizontal for glyph in glyphs)


def test_read_glyphs_of_an_empty_page_is_empty() -> None:
    assert read_glyphs(_page()) == []


def test_read_native_fragments_joins_the_glyphs_of_a_run() -> None:
    page = _page()
    page.insert_text((50, 100), "Hello", fontname="helv", fontsize=10)
    page.insert_text((50, 130), "World", fontname="hebo", fontsize=10)

    fragments = read_native_fragments(page)

    assert [fragment.text for fragment in fragments] == ["Hello", "World"]
    first = fragments[0]
    assert first.horizontal and not first.formula
    assert abs(first.baseline - 100) < 0.5
    # The box hugs the letters: ascent above the baseline, descent below it.
    assert abs(first.bbox[1] - (first.baseline - 10 * 0.72)) < 1e-6
    assert abs(first.bbox[3] - (first.baseline + 10 * 0.22)) < 1e-6
    assert first.bbox[0] < 51 and first.bbox[2] > 70
    assert fragments[1].block != first.block


def test_read_native_fragments_keeps_the_box_of_rotated_text() -> None:
    page = _page()
    page.insert_text((100, 200), "Up", fontname="helv", fontsize=10, rotate=90)

    (fragment,) = read_native_fragments(page)

    assert fragment.text == "Up"
    assert not fragment.horizontal
    assert fragment.bbox[3] - fragment.bbox[1] > 8


def test_read_native_fragments_makes_one_fragment_of_each_fraction() -> None:
    page = _page()
    page.insert_text((40, 100), "so", fontname="helv", fontsize=10)
    page.insert_text((60, 97), "12", fontname="helv", fontsize=10)
    page.insert_text((60, 108), "34", fontname="helv", fontsize=10)
    page.draw_line((59, 100), (73, 100), width=0.5)
    page.insert_text((80, 100), "ok", fontname="helv", fontsize=10)

    fragments = read_native_fragments(page)

    formulas = [fragment for fragment in fragments if fragment.formula]
    assert len(formulas) == 1
    assert sorted(formulas[0].text) == ["1", "2", "3", "4"]
    assert formulas[0].bbox[0] <= 60 and formulas[0].bbox[2] >= 70
    assert "so" in [fragment.text for fragment in fragments]


def test_ocr_fragments_make_one_fragment_for_each_non_blank_line() -> None:
    blocks: list[list[TextSpan]] = [
        [
            {"text": "first", "font": "ocr", "size": 12.0, "bbox": (1, 2, 30, 14)},
            {"text": "   ", "font": "ocr", "size": 12.0, "bbox": (1, 20, 30, 32)},
        ],
        [{"text": "second", "font": "ocr", "size": 8.0, "bbox": (5, 40, 40, 48)}],
    ]

    fragments = ocr_fragments(blocks)

    assert [fragment.text for fragment in fragments] == ["first", "second"]
    assert [fragment.block for fragment in fragments] == [0, 1]
    # OCR boxes hug the letters, so the bottom of the box is the baseline.
    assert [fragment.baseline for fragment in fragments] == [14, 48]
    assert fragments[1].size == 8.0
    assert ocr_fragments([]) == []
