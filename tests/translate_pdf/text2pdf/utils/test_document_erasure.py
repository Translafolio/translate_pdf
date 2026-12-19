import pymupdf

from translate_pdf.ocr2pdf.model.text_fragment import TextFragment
from translate_pdf.ocr2pdf.utils.text_fragments import (
    read_glyphs,
    read_native_fragments,
)
from translate_pdf.text2pdf.utils.document_erasure import erase_native_blocks


def _page() -> pymupdf.Page:
    return pymupdf.open().new_page(width=300, height=300)


def _text(page: pymupdf.Page) -> str:
    return " ".join(page.get_text().split())


def test_the_text_of_the_blocks_is_removed_and_other_text_stays() -> None:
    page = _page()
    page.insert_text((50, 100), "Erase this line", fontname="helv", fontsize=10)
    page.insert_text((50, 150), "Keep this line", fontname="helv", fontsize=10)
    fragments = read_native_fragments(page)
    erased = [fragment for fragment in fragments if fragment.baseline < 120]

    lost = erase_native_blocks(page, [((45.0, 88.0, 200.0, 105.0), erased)])

    assert _text(page) == "Keep this line"
    assert lost == []


def test_the_text_of_several_blocks_is_removed_at_once() -> None:
    page = _page()
    page.insert_text((50, 100), "First", fontname="helv", fontsize=10)
    page.insert_text((50, 150), "Second", fontname="helv", fontsize=10)
    page.insert_text((50, 200), "Third", fontname="helv", fontsize=10)
    fragments = read_native_fragments(page)
    blocks = [
        ((45.0, 88.0, 200.0, 105.0), [fragments[0]]),
        ((45.0, 138.0, 200.0, 155.0), [fragments[1]]),
    ]

    erase_native_blocks(page, blocks)

    assert _text(page) == "Third"


def test_the_rule_under_a_block_goes_with_it_and_other_rules_stay() -> None:
    page = _page()
    page.insert_text((50, 100), "Underlined", fontname="helv", fontsize=10)
    page.draw_rect(pymupdf.Rect(50, 101.8, 120, 102.2), fill=(0, 0, 0), color=None)
    page.draw_line((50, 250), (250, 250), width=0.5)
    fragments = read_native_fragments(page)

    erase_native_blocks(page, [((45.0, 88.0, 130.0, 105.0), fragments)])

    assert _text(page) == ""
    remaining = page.get_drawings()
    assert len(remaining) == 1
    assert remaining[0]["rect"].y0 > 200


def test_a_tall_rule_or_one_outside_the_blocks_is_kept() -> None:
    page = _page()
    page.insert_text((50, 100), "Text", fontname="helv", fontsize=10)
    page.draw_rect(pymupdf.Rect(50, 90, 52, 110), color=None, fill=(0, 0, 0))
    page.draw_line((200, 102), (260, 102), width=0.5)
    fragments = read_native_fragments(page)

    erase_native_blocks(page, [((45.0, 88.0, 130.0, 112.0), fragments)])

    assert len(page.get_drawings()) == 2


def test_signs_that_a_redaction_takes_along_are_reported_where_they_stood() -> None:
    page = _page()
    page.insert_text((60, 110), "xy", fontname="helv", fontsize=10)
    glyphs = read_glyphs(page)
    x0, y0, x1, y1 = glyphs[0].bbox
    inline = TextFragment(
        "x", "Helvetica", 10, (x0, y0, x1 + 1.5, y1), 110, 0, formula=True
    )

    lost = erase_native_blocks(page, [((55.0, 98.0, 66.0, 114.0), [inline])])

    assert _text(page) == ""
    assert len(lost) == 1
    x0, y0, x1, y1 = lost[0]
    assert x0 >= glyphs[1].bbox[0] - 0.5
    assert x1 <= glyphs[1].bbox[2] + 0.5
    assert y1 > y0


def test_a_formula_made_of_several_baselines_covers_the_rows_it_spans() -> None:
    page = _page()
    page.insert_text((60, 100), "1", fontname="helv", fontsize=10)
    page.insert_text((60, 112), "2", fontname="helv", fontsize=10)
    glyphs = read_glyphs(page)
    box = (
        60.0,
        min(glyph.bbox[1] for glyph in glyphs),
        66.0,
        max(glyph.bbox[3] for glyph in glyphs),
    )
    inline = TextFragment("12", "Helvetica", 10, box, 112, 0, formula=True)

    lost = erase_native_blocks(page, [(box, [inline])])

    assert _text(page) == ""
    assert lost == []


def test_a_vertical_run_is_erased_over_its_whole_box() -> None:
    page = _page()
    page.insert_text((100, 200), "Up", fontname="helv", fontsize=10, rotate=90)
    fragments = read_native_fragments(page)
    assert not fragments[0].horizontal
    x0, y0, x1, y1 = fragments[0].bbox

    erase_native_blocks(page, [((x0 - 2, y0 - 2, x1 + 2, y1 + 2), fragments)])

    assert _text(page) == ""
