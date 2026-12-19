from pathlib import Path

import pymupdf
import pytest
from PIL import ImageFont

from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.shared.document.model.formula_mark import FormulaMark
from translate_pdf.shared.document.utils.text_markup import write_formula_mark
from translate_pdf.text2pdf.model.document_block import DocumentBlock
from translate_pdf.text2pdf.model.document_fit import DocumentFit
from translate_pdf.text2pdf.model.font_asset import FontAsset
from translate_pdf.text2pdf.utils import document_story
from translate_pdf.text2pdf.utils.document_formulas import copy_places
from translate_pdf.text2pdf.utils.document_story import (
    document_archive,
    draw_blocks,
    fit_block,
    fits_at,
    line_heights,
)

FONT_PATH = (
    Path(__file__).resolve().parents[4]
    / "src"
    / "translate_pdf"
    / "fonts"
    / "Noto Sans"
    / "NotoSans-Variable.ttf"
)
SIZE = 10.0
LONG_TEXT = "A sentence of ordinary words for the block to hold. " * 6


def _font() -> FontAsset:
    return FontAsset("Noto Sans", "Regular", FONT_PATH, ImageFont.truetype(FONT_PATH, 20))


def _block(
    text: str = "Hello world",
    *,
    bbox: tuple[float, float, float, float] = (50, 100, 250, 124),
    size: float = SIZE,
    line_height: float = 1.2,
    family: str = "serif",
    bold: bool = False,
    italic: bool = False,
    alignment: str = "left",
    indent: float = 0.0,
    hanging: float = 0.0,
) -> DocumentBlock:
    return DocumentBlock(
        0,
        TextRegionKind.PARAGRAPH,
        text,
        bbox,
        bbox[1] + size * 0.72,
        2,
        size,
        line_height,
        family,
        bold,
        italic,
        "#000000",
        alignment,
        indent,
        hanging,
    )


def _fit(block: DocumentBlock, scale: float = 1.0) -> DocumentFit:
    return DocumentFit(block.bbox, scale, block.line_height)


def _formula(width: float = 20.0, top: float = 100.0, bottom: float = 118.0) -> str:
    return write_formula_mark(FormulaMark((60.0, top, 60.0 + width, bottom), 110.0, "x"))


def test_the_archive_holds_a_blank_image_and_the_configured_fonts() -> None:
    plain = document_archive(())
    with_font = document_archive((_font(),))

    assert plain.has_entry("blank.png")
    assert not plain.has_entry("font-0/NotoSans-Variable.ttf")
    assert with_font.has_entry("font-0/NotoSans-Variable.ttf")


def test_a_short_text_fits_at_full_size() -> None:
    archive = document_archive(())
    block = _block()

    assert fits_at(block, _fit(block), archive, ())
    fit = fit_block(block, block.bbox, archive, ())

    assert fit is not None
    assert fit.scale == 1.0
    assert fit.room == block.bbox
    assert fit.line_height == 1.2


def test_a_long_text_is_shrunk_until_it_fits_its_room() -> None:
    archive = document_archive(())
    block = _block(LONG_TEXT, bbox=(50, 100, 250, 160))
    fit = fit_block(block, block.bbox, archive, ())

    assert not fits_at(block, _fit(block), archive, ())
    assert fit is not None
    assert 0.55 <= fit.scale < 1.0
    assert fits_at(block, fit, archive, ())
    # Rows are tightened before the text is shrunk any further.
    assert fit.line_height == 1.05


def test_a_text_that_cannot_fit_even_when_smallest_has_no_fit() -> None:
    archive = document_archive(())
    block = _block(LONG_TEXT, bbox=(50, 100, 150, 112))

    assert fit_block(block, block.bbox, archive, ()) is None


def test_the_configured_fonts_are_used_to_set_the_text() -> None:
    archive = document_archive((_font(),))
    block = _block()

    fit = fit_block(block, block.bbox, archive, (_font(),))

    assert fit is not None and fit.scale == 1.0


def test_row_pitches_go_from_the_source_to_the_tightest() -> None:
    assert line_heights(_block(line_height=1.5)) == [1.5, 1.05]
    assert line_heights(_block(line_height=1.05)) == [1.05]


def test_blocks_with_tall_formulas_try_wider_rows_first() -> None:
    tall = _block(f"before {_formula()} after", line_height=1.1)
    short = _block(f"before {_formula(bottom=104.0)} after", line_height=1.1)

    assert line_heights(tall) == [1.3, 1.2, 1.1, 1.05]
    assert line_heights(short) == [1.1, 1.05]
    assert line_heights(_block(f"{_formula()}", line_height=1.25)) == [1.3, 1.25, 1.05]


def test_rows_with_tall_formulas_are_tightened_last() -> None:
    archive = document_archive(())
    block = _block(
        f"{_formula()} " + LONG_TEXT, bbox=(50, 100, 250, 150), line_height=1.1
    )

    fit = fit_block(block, block.bbox, archive, ())

    assert fit is not None
    # Tightening below the source pitch would make the formulas touch their rows.
    assert fit.line_height >= 1.1


def test_style_tags_and_symbols_are_kept_and_text_is_escaped() -> None:
    html = document_story._styled_html("a <b>bold</b> & x<sub>i</sub> < 3")

    assert "<b>bold</b>" in html
    assert "&amp;" in html
    assert "&lt;" in html
    assert '<span style="white-space:nowrap">x<sub>i</sub></span>' in html


def test_style_tags_without_a_pair_are_dropped_or_closed() -> None:
    assert document_story._tagged_html("a</i> b") == "a b"
    assert document_story._tagged_html("<i>open") == "<i>open</i>"
    assert document_story._tagged_html("<i><i>twice</i>") == "<i>twice</i>"
    assert document_story._tagged_html("<b>x<i>y</b>z") == "<b>x<i>yz</i></b>"


def test_a_formula_is_given_a_blank_image_as_wide_as_the_formula() -> None:
    block = _block(f"see {_formula(width=30.0, bottom=111.0)} here")

    html = document_story._block_html(block, 1.0, 1.2)

    assert html.startswith("see ")
    assert '<img src="blank.png"' in html
    assert "width:30pt" in html
    assert html.endswith(" here")


def test_a_formula_that_is_too_deep_is_shrunk_and_lifted() -> None:
    block = _block()
    ordinary = document_story._formula_extent(
        FormulaMark((0.0, 100.0, 20.0, 112.0), 110.0, "x"), block, 1.0, 1.2
    )
    deep = document_story._formula_extent(
        FormulaMark((0.0, 100.0, 20.0, 130.0), 110.0, "x"), block, 1.0, 1.2
    )

    assert ordinary == pytest.approx((20.0, 10.0, 2.0))
    width, ascent, descent = deep
    assert width < 20.0
    assert width >= 20.0 * 0.85 - 1e-9
    assert ascent > 10.0 * 0.85 - 1e-9
    assert descent > ordinary[2]


def test_blocks_are_written_on_the_page_where_their_source_starts() -> None:
    page = pymupdf.open().new_page(width=400, height=300)
    block = _block("Translated words")

    draw_blocks(page, [(block, _fit(block))], None, document_archive(()), ())

    assert page.get_text().strip() == "Translated words"
    words = page.get_text("words")
    assert words[0][0] == pytest.approx(50, abs=1)
    # The first row stands on the baseline of the source.
    spans = [
        span
        for text in page.get_text("dict")["blocks"]
        for line in text["lines"]
        for span in line["spans"]
    ]
    assert spans[0]["origin"][1] == pytest.approx(block.baseline, abs=1)


def test_style_and_alignment_reach_the_written_text() -> None:
    page = pymupdf.open().new_page(width=400, height=300)
    block = _block(
        "Styled", family="sans-serif", bold=True, italic=True, alignment="right"
    )

    draw_blocks(page, [(block, _fit(block))], None, document_archive(()), ())

    span = page.get_text("dict")["blocks"][0]["lines"][0]["spans"][0]
    assert span["flags"] & pymupdf.TEXT_FONT_BOLD
    assert span["flags"] & pymupdf.TEXT_FONT_ITALIC
    assert page.get_text("words")[0][2] == pytest.approx(250, abs=2)


def test_a_block_without_text_leaves_the_page_as_it_is() -> None:
    page = pymupdf.open().new_page(width=400, height=300)
    block = _block("")

    draw_blocks(page, [(block, _fit(block))], None, document_archive(()), ())

    assert page.get_text().strip() == ""


def test_formulas_are_copied_into_the_room_left_for_them() -> None:
    source = pymupdf.open()
    source_page = source.new_page(width=400, height=300)
    source_page.draw_rect(pymupdf.Rect(60, 100, 80, 118), fill=(1, 0, 0), color=None)
    drawn = source_page.get_displaylist(annots=0)
    formulas = copy_places(drawn, [(60.0, 100.0, 80.0, 118.0)])
    assert formulas is not None
    page = pymupdf.open().new_page(width=400, height=300)
    block = _block(f"see {_formula()} here")

    draw_blocks(page, [(block, _fit(block))], formulas, document_archive(()), ())

    assert "see" in page.get_text()
    assert page.get_text().split()[-1] == "here"
    pixmap = page.get_pixmap(clip=pymupdf.Rect(40, 90, 260, 130), alpha=False)
    pixels = pixmap.samples_mv.cast("B")
    red = sum(
        1
        for index in range(0, len(pixels), 3)
        if pixels[index] > 200 and pixels[index + 1] < 60 and pixels[index + 2] < 60
    )
    assert red > 50
    formulas.close()
